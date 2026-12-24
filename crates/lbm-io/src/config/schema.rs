//! The TOML schema. Every struct is one table; field names are the keys.
//!
//! All physical quantities are in SI units. Step counts are steps of the coarsest level
//! (level 0) unless a key says otherwise.

use std::fmt;
use std::path::{Path, PathBuf};

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::colormap::Colormap;
use crate::field::{Axis, FieldView};
use crate::slice::{ColorRange, SliceOptions};
use crate::vtk::CellArray;

/// A complete run configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub case: CaseConfig,
    pub reference: ReferenceConfig,
    pub fluid: FluidConfig,
    pub domain: DomainConfig,
    #[serde(default)]
    pub boundary: BoundaryConfig,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometry: Vec<GeometryConfig>,
    #[serde(default)]
    pub frame: FrameConfig,
    #[serde(default)]
    pub amr: AmrConfig,
    #[serde(default)]
    pub collision: CollisionConfig,
    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    #[serde(default, skip_serializing_if = "TurbulenceConfig::is_default")]
    pub turbulence: TurbulenceConfig,
    // ==================== turbulence: end
    #[serde(default)]
    pub startup: StartupConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial: Option<InitialConfig>,
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rotating: Vec<RotatingConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rotating_wall: Vec<RotatingWallConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schedule: Vec<ScheduleConfig>,
    #[serde(default)]
    pub output: OutputConfig,
    #[serde(default)]
    pub checkpoint: CheckpointConfig,
    #[serde(default)]
    pub control: ControlConfig,
    #[serde(default)]
    pub run: RunConfig,
    #[serde(default)]
    pub devices: DeviceConfig,
    // ==================== compressible: begin (docs/spec/compressible.md 16)
    /// `[compressible]`: run the compressible model (`docs/spec/compressible.md` 16.3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compressible: Option<super::compressible::CompressibleConfig>,
    // ==================== compressible: end
}

/// `[case]`: what the run is called and where its files go.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseConfig {
    /// Name used in file names: letters, digits, `_`, `-` and `.` only.
    pub name: String,
    /// Directory for everything the run writes. Default `runs/<name>`. A relative path
    /// is relative to the working directory of the solver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<String>,
}

/// `[reference]`: reference values that turn the physical problem into lattice units.
///
/// Exactly one of `lattice_velocity` and `sound_speed` fixes the time step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceConfig {
    /// Reference length in m (used for the Reynolds number).
    pub length: f64,
    /// Reference velocity in m/s.
    pub velocity: f64,
    /// Lattice value of the reference velocity: `dt0 = lattice_velocity * dx0 / velocity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice_velocity: Option<f64>,
    /// Physical speed of sound in m/s: `dt0 = dx0 / (sqrt(3) * sound_speed)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound_speed: Option<f64>,
}

/// `[fluid]`: properties of the fluid. These are the physical values of the fluid being
/// simulated, not numerical parameters: they are not raised to stabilise a run (that is
/// the job of `collision.sigma`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FluidConfig {
    /// Density of the reference state in kg/m^3 (lattice density 1). Default 1.
    #[serde(default = "one")]
    pub density: f64,
    /// Kinematic shear viscosity in m^2/s.
    pub viscosity: f64,
    /// Bulk viscosity divided by shear viscosity, `r_zeta = zeta / nu`. Default 0.6,
    /// the value for air.
    #[serde(default = "air_bulk_viscosity_ratio")]
    pub bulk_viscosity_ratio: f64,
}

/// Bulk-to-shear viscosity ratio of air.
pub const AIR_BULK_VISCOSITY_RATIO: f64 = 0.6;

/// `[domain]`: the computational box and its coarsest grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainConfig {
    /// Corner with the smallest coordinates, in m.
    pub min: [f64; 3],
    /// Corner with the largest coordinates, in m.
    pub max: [f64; 3],
    /// Cell size of level 0 in m. The box must be a whole number of 4-cell patches wide
    /// along every axis.
    pub dx0: f64,
    /// Periodicity along x, y and z. Default: not periodic.
    #[serde(default)]
    pub periodic: [bool; 3],
}

/// One of the six faces of the domain box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Face {
    Xmin,
    Xmax,
    Ymin,
    Ymax,
    Zmin,
    Zmax,
}

impl Face {
    /// The six faces in the order xmin, xmax, ymin, ymax, zmin, zmax.
    pub const ALL: [Face; 6] = [
        Face::Xmin,
        Face::Xmax,
        Face::Ymin,
        Face::Ymax,
        Face::Zmin,
        Face::Zmax,
    ];

    /// Axis the face is normal to: 0, 1 or 2.
    pub const fn axis(self) -> usize {
        match self {
            Face::Xmin | Face::Xmax => 0,
            Face::Ymin | Face::Ymax => 1,
            Face::Zmin | Face::Zmax => 2,
        }
    }

    /// True for the face at the larger coordinate.
    pub const fn is_max(self) -> bool {
        matches!(self, Face::Xmax | Face::Ymax | Face::Zmax)
    }

    /// Key of the face under `[boundary]`.
    pub const fn key(self) -> &'static str {
        match self {
            Face::Xmin => "xmin",
            Face::Xmax => "xmax",
            Face::Ymin => "ymin",
            Face::Ymax => "ymax",
            Face::Zmin => "zmin",
            Face::Zmax => "zmax",
        }
    }
}

/// What an absorbing layer does to the flow inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    /// The distributions are pulled towards the target state with a strength that rises
    /// smoothly from zero at the inner edge of the layer
    /// (`docs/spec/boundary.md` section 8).
    Sponge,
    /// The matched layer: the sponge plus the terms that make the layer a stretching of
    /// the coordinate normal to the face, so that waves arriving at an angle are not
    /// reflected either (`docs/spec/boundary.md` section 8.1).
    Pml,
}

impl LayerKind {
    /// Default of `attenuation` for a layer of this kind (`docs/spec/boundary.md` 8, 8.1).
    pub fn default_attenuation(self) -> f64 {
        match self {
            LayerKind::Sponge => LayerConfig::DEFAULT_ATTENUATION,
            LayerKind::Pml => LayerConfig::PML_DEFAULT_ATTENUATION,
        }
    }
}

/// `[boundary.<face>.layer]`: an absorbing layer in front of an open face, so that
/// waves and vortices that reach the face are not reflected back into the domain.
///
/// The target of the layer is the state the face prescribes; a quantity the face does
/// not prescribe has the value of the undisturbed fluid (pressure 0, and at rest in the
/// inertial frame, which is the free stream in the frame of the domain).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "LayerFile")]
pub struct LayerConfig {
    /// The absorbing method. Required, so that a file says which one it was tuned for.
    pub kind: LayerKind,
    /// Thickness of the layer in m, measured from the face into the domain. There is no
    /// default: two wavelengths of the longest wave of interest is a good value.
    pub thickness: f64,
    /// Strength of the layer: the largest damping rate per step times the thickness in
    /// cells, which makes it independent of the grid. Default 1.25 for `sponge`, 8 for
    /// `pml` ([`LayerKind::default_attenuation`]).
    pub attenuation: f64,
    /// Thickness in m of the zone, measured from the face, in which the viscosity is
    /// raised. It may differ from `thickness`. Given together with `viscosity_added`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viscosity_thickness: Option<f64>,
    /// Viscosity added at the face, in lattice units of the level (`dx^2 / dt`); it
    /// falls smoothly to zero over `viscosity_thickness`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viscosity_added: Option<f64>,
}

impl LayerConfig {
    /// Default of `attenuation` for a sponge.
    pub const DEFAULT_ATTENUATION: f64 = 1.25;
    /// Default of `attenuation` for a matched layer (measured, not derived:
    /// `docs/spec/boundary.md` 8.1).
    pub const PML_DEFAULT_ATTENUATION: f64 = 8.0;
    // ==================== matched-layer strength limit: begin (docs/spec/boundary.md 8.1)
    /// Largest damping rate per step of a matched layer (`docs/spec/boundary.md` 8.1).
    /// Measured, not derived: in three dimensions a band of constant strength on two or
    /// three axes diverges from 0.25 (`docs/reports/boundary.md` 11.8).
    pub const PML_SIGMA_LIMIT: f64 = 0.2;
    // ==================== matched-layer strength limit: end

    /// Largest damping rate per step, at the face, on a level with cells of `dx` metres:
    /// `attenuation * dx / thickness`. The rate must not exceed 1, and neither may the
    /// sum of the rates of layers that overlap (in the corners of the domain).
    pub fn sigma_max(&self, dx: f64) -> f64 {
        self.attenuation * dx / self.thickness
    }
}

/// `[boundary.<face>.layer]` as written in a file: `attenuation` may be left out, and its
/// default depends on `kind`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerFile {
    kind: LayerKind,
    thickness: f64,
    #[serde(default)]
    attenuation: Option<f64>,
    #[serde(default)]
    viscosity_thickness: Option<f64>,
    #[serde(default)]
    viscosity_added: Option<f64>,
}

impl From<LayerFile> for LayerConfig {
    fn from(file: LayerFile) -> LayerConfig {
        LayerConfig {
            kind: file.kind,
            thickness: file.thickness,
            attenuation: file
                .attenuation
                .unwrap_or_else(|| file.kind.default_attenuation()),
            viscosity_thickness: file.viscosity_thickness,
            viscosity_added: file.viscosity_added,
        }
    }
}

/// `[boundary.<face>]`: condition on one face of the domain box, selected by `type`.
///
/// The four open kinds (`velocity_inlet`, `pressure_outlet`, `outflow`, `far_field`) are
/// one rule with different prescribed values (`docs/spec/boundary.md` section 2); flow
/// may enter or leave through any of them. Each prescribes a value (Dirichlet) or the
/// derivative along the outward normal (Neumann, default 0) of the velocity and of the
/// pressure. The values of open faces are those of the inertial frame: when `[frame]`
/// moves the domain, the solver subtracts the frame velocity. Wall velocities are
/// relative to the domain.
///
/// Velocities, pressures and gradients are commanded quantities: they are approached
/// smoothly (`[startup]`) and may have a `[[schedule]]`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BoundaryCondition {
    /// No-slip wall moving in its own plane with `velocity` (m/s). Default: at rest.
    Wall { velocity: [f64; 3] },
    /// Prescribed velocity (m/s); the pressure follows from the flow.
    VelocityInlet {
        velocity: [f64; 3],
        /// Derivative of the pressure along the outward normal in Pa/m. Default 0.
        pressure_gradient: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        layer: Option<LayerConfig>,
    },
    /// Prescribed static pressure (Pa), relative to the reference state (default 0);
    /// the velocity follows from the flow.
    PressureOutlet {
        pressure: f64,
        /// Derivative of each velocity component along the outward normal in 1/s.
        /// Default 0.
        velocity_gradient: [f64; 3],
        #[serde(skip_serializing_if = "Option::is_none")]
        layer: Option<LayerConfig>,
    },
    /// Free outflow: neither the velocity nor the pressure is prescribed, only their
    /// derivatives along the outward normal (default 0).
    Outflow {
        /// In Pa/m.
        pressure_gradient: f64,
        /// In 1/s.
        velocity_gradient: [f64; 3],
        #[serde(skip_serializing_if = "Option::is_none")]
        layer: Option<LayerConfig>,
    },
    /// Wraps around to the opposite face. Both faces of the axis must be periodic.
    Periodic {},
    /// Mirror plane: no flow through the face, no shear on it.
    Symmetry {},
    /// Undisturbed fluid far from the body: both `velocity` (m/s) and `pressure` (Pa,
    /// relative to the reference state) are prescribed. Both default to 0, the fluid at
    /// rest in the inertial frame, which with `frame.free_stream` is the free stream as
    /// the body sees it.
    FarField {
        velocity: [f64; 3],
        pressure: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        layer: Option<LayerConfig>,
    },
}

/// Values of the `type` key of a face.
const FACE_TYPES: &[&str] = &[
    "wall",
    "velocity_inlet",
    "pressure_outlet",
    "outflow",
    "periodic",
    "symmetry",
    "far_field",
];

// Written by hand instead of derived: the derived code for a table selected by `type`
// reads the whole table before it looks at any value, so an error in a value would
// name the table and its first line only. Here every value is read in place and its
// error carries the path and the line of the value.
impl<'de> Deserialize<'de> for BoundaryCondition {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FaceVisitor;

        impl<'de> Visitor<'de> for FaceVisitor {
            type Value = BoundaryCondition;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the table of a domain face with a `type` key")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<BoundaryCondition, A::Error> {
                let mut kind: Option<String> = None;
                let mut velocity: Option<[f64; 3]> = None;
                let mut pressure: Option<f64> = None;
                let mut pressure_gradient: Option<f64> = None;
                let mut velocity_gradient: Option<[f64; 3]> = None;
                let mut layer: Option<LayerConfig> = None;
                let mut given: Vec<String> = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "type" => kind = Some(map.next_value()?),
                        "velocity" => velocity = Some(map.next_value()?),
                        "pressure" => pressure = Some(map.next_value()?),
                        "pressure_gradient" => pressure_gradient = Some(map.next_value()?),
                        "velocity_gradient" => velocity_gradient = Some(map.next_value()?),
                        "layer" => layer = Some(map.next_value()?),
                        _ => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                    if key != "type" {
                        given.push(key);
                    }
                }
                let kind = kind.ok_or_else(|| de::Error::missing_field("type"))?;
                // The keys each kind takes, besides `type`.
                let allowed: &'static [&'static str] = match kind.as_str() {
                    "wall" => &["velocity"],
                    "velocity_inlet" => &["velocity", "pressure_gradient", "layer"],
                    "pressure_outlet" => &["pressure", "velocity_gradient", "layer"],
                    "outflow" => &["pressure_gradient", "velocity_gradient", "layer"],
                    "periodic" | "symmetry" => &[],
                    "far_field" => &["velocity", "pressure", "layer"],
                    other => return Err(de::Error::unknown_variant(other, FACE_TYPES)),
                };
                if let Some(key) = given.iter().find(|key| !allowed.contains(&key.as_str())) {
                    return Err(de::Error::unknown_field(key, allowed));
                }
                Ok(match kind.as_str() {
                    "wall" => BoundaryCondition::Wall {
                        velocity: velocity.unwrap_or_default(),
                    },
                    "velocity_inlet" => BoundaryCondition::VelocityInlet {
                        velocity: velocity.ok_or_else(|| de::Error::missing_field("velocity"))?,
                        pressure_gradient: pressure_gradient.unwrap_or_default(),
                        layer,
                    },
                    "pressure_outlet" => BoundaryCondition::PressureOutlet {
                        pressure: pressure.unwrap_or_default(),
                        velocity_gradient: velocity_gradient.unwrap_or_default(),
                        layer,
                    },
                    "outflow" => BoundaryCondition::Outflow {
                        pressure_gradient: pressure_gradient.unwrap_or_default(),
                        velocity_gradient: velocity_gradient.unwrap_or_default(),
                        layer,
                    },
                    "periodic" => BoundaryCondition::Periodic {},
                    "symmetry" => BoundaryCondition::Symmetry {},
                    _ => BoundaryCondition::FarField {
                        velocity: velocity.unwrap_or_default(),
                        pressure: pressure.unwrap_or_default(),
                        layer,
                    },
                })
            }
        }

        deserializer.deserialize_map(FaceVisitor)
    }
}

impl BoundaryCondition {
    /// Value of the `type` key.
    pub const fn type_name(&self) -> &'static str {
        match self {
            BoundaryCondition::Wall { .. } => "wall",
            BoundaryCondition::VelocityInlet { .. } => "velocity_inlet",
            BoundaryCondition::PressureOutlet { .. } => "pressure_outlet",
            BoundaryCondition::Outflow { .. } => "outflow",
            BoundaryCondition::Periodic {} => "periodic",
            BoundaryCondition::Symmetry {} => "symmetry",
            BoundaryCondition::FarField { .. } => "far_field",
        }
    }

    /// True for the four kinds through which fluid enters or leaves the domain.
    pub const fn is_open(&self) -> bool {
        matches!(
            self,
            BoundaryCondition::VelocityInlet { .. }
                | BoundaryCondition::PressureOutlet { .. }
                | BoundaryCondition::Outflow { .. }
                | BoundaryCondition::FarField { .. }
        )
    }

    /// The absorbing layer in front of the face, if it has one.
    pub const fn layer(&self) -> Option<&LayerConfig> {
        match self {
            BoundaryCondition::VelocityInlet { layer, .. }
            | BoundaryCondition::PressureOutlet { layer, .. }
            | BoundaryCondition::Outflow { layer, .. }
            | BoundaryCondition::FarField { layer, .. } => layer.as_ref(),
            _ => None,
        }
    }
}

/// `[boundary]`: the six outer faces. A face that is not given is periodic when its
/// axis is periodic and a wall at rest otherwise; after loading, all six are filled in.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xmin: Option<BoundaryCondition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xmax: Option<BoundaryCondition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ymin: Option<BoundaryCondition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ymax: Option<BoundaryCondition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zmin: Option<BoundaryCondition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zmax: Option<BoundaryCondition>,
}

impl BoundaryConfig {
    /// The entry of `face` as written in the file.
    pub fn get(&self, face: Face) -> Option<&BoundaryCondition> {
        match face {
            Face::Xmin => self.xmin.as_ref(),
            Face::Xmax => self.xmax.as_ref(),
            Face::Ymin => self.ymin.as_ref(),
            Face::Ymax => self.ymax.as_ref(),
            Face::Zmin => self.zmin.as_ref(),
            Face::Zmax => self.zmax.as_ref(),
        }
    }

    /// Mutable entry of `face`.
    pub fn get_mut(&mut self, face: Face) -> &mut Option<BoundaryCondition> {
        match face {
            Face::Xmin => &mut self.xmin,
            Face::Xmax => &mut self.xmax,
            Face::Ymin => &mut self.ymin,
            Face::Ymax => &mut self.ymax,
            Face::Zmin => &mut self.zmin,
            Face::Zmax => &mut self.zmax,
        }
    }
}

/// How the flow sees a surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceModel {
    /// The flow sticks to the surface; the boundary layer is resolved by the grid.
    #[default]
    NoSlip,
    /// The flow slides along the surface without friction.
    FreeSlip,
    /// The wall shear stress comes from a wall function.
    WallModel,
}

/// `[[geometry]]`: one surface file. A point `p` of the file ends up at
/// `R * (scale * p) + translate`, where `R` rotates about x, then y, then z.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryConfig {
    /// Name for logs and reports. Default: the file name without its extension.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// STL or OBJ file. A relative path is relative to the configuration file.
    pub file: String,
    /// Uniform scale factor, for example 0.001 for a file in millimetres. Default 1.
    #[serde(default = "one")]
    pub scale: f64,
    /// Rotation angles in degrees about the x, y and z axis, applied in that order.
    #[serde(default)]
    pub rotate: [f64; 3],
    /// Translation in m, applied last.
    #[serde(default)]
    pub translate: [f64; 3],
    /// Surface model. Default `no_slip`.
    #[serde(default)]
    pub surface: SurfaceModel,
}

/// `[amr]`: adaptive refinement.
///
/// At most one of `max_level` and `min_dx` is given; without either the grid has a
/// single level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AmrConfig {
    /// Finest level allowed (0 = no refinement).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_level: Option<u8>,
    /// Smallest cell size allowed, in m; the finest level is the last one whose cells
    /// are not smaller.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_dx: Option<f64>,
    /// Upper limit for the number of cells over all levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_cells: Option<u64>,
    /// Upper limit for the memory of the cell data, in GiB.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_gb: Option<f64>,
    /// 0 favours speed, 1 favours quality: how much of the cell budget is used, how wide
    /// the margin around refined regions is and how often the grid follows the flow.
    pub quality: f64,
    /// Margin added around flagged regions, in patches of the level being refined.
    pub buffer_width: u32,
    /// Steps between two regrids of each level, counted in steps of that level; entry
    /// `l` belongs to level `l`. Finer levels without an entry reuse the last one. An
    /// entry of 0 freezes the level; an empty list freezes the whole grid.
    pub regrid_interval: Vec<u64>,
    /// `[amr.sensors]`.
    pub sensors: SensorConfig,
}

impl Default for AmrConfig {
    fn default() -> Self {
        Self {
            max_level: None,
            min_dx: None,
            max_cells: None,
            memory_gb: None,
            quality: 0.5,
            buffer_width: 1,
            regrid_interval: Vec::new(),
            sensors: SensorConfig::default(),
        }
    }
}

/// `[amr.sensors]`: weight of each refinement sensor. Each sensor is made dimensionless
/// with the local cell size before it is weighted; 0 switches a sensor off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SensorConfig {
    pub vorticity: f64,
    pub pressure_gradient: f64,
    pub temperature_gradient: f64,
    pub wall_distance: f64,
}

impl Default for SensorConfig {
    fn default() -> Self {
        Self {
            vorticity: 1.0,
            pressure_gradient: 1.0,
            temperature_gradient: 0.0,
            wall_distance: 1.0,
        }
    }
}

/// `[collision]`: numerical parameters of the collision operator
/// (`docs/spec/collision.md`). The viscosities are fluid properties and live in `[fluid]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CollisionConfig {
    /// Blend factor: weight of the non-equilibrium stress from the distributions against
    /// the finite-difference stress, 0 to 1. Lower values add robustness. Default 0.98.
    pub sigma: f64,
    /// WALE constant of the subgrid model; 0 switches the model off. Default 0.325.
    pub wale_constant: f64,
}

impl Default for CollisionConfig {
    fn default() -> Self {
        Self {
            sigma: 0.98,
            wale_constant: 0.325,
        }
    }
}

// ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
/// The model of the turbulence the grid does not resolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurbulenceModel {
    /// The subgrid model of `[collision]` in every cell and the wall function at the walls.
    #[default]
    Subgrid,
    /// The Spalart-Allmaras model (`docs/spec/turbulence.md`): one transport equation for
    /// `nu~`, whose eddy viscosity takes the place of the subgrid model's. For compressible
    /// cases with refinement whose bodies have `surface = "wall_model"`.
    Sa,
    /// The same model as a DDES (`docs/spec/turbulence.md` 3.2): its length is the wall
    /// distance in attached boundary layers and the cell edge elsewhere, so that it is a
    /// subgrid model in wakes and separated flow.
    #[serde(rename = "sa-ddes")]
    SaDdes,
    /// Menter's k-omega SST model (`docs/spec/turbulence.md` 14): two transport equations, for
    /// the turbulent kinetic energy `k` and its specific dissipation rate `omega`, whose eddy
    /// viscosity takes the place of the subgrid model's. Without shielding. It needs what
    /// `"sa"` needs.
    Sst,
    /// The same model as a DDES (`docs/spec/turbulence.md` 14.7): the destruction of `k` has
    /// the model's own length in attached boundary layers and the cell edge elsewhere, so that
    /// it is a subgrid model in wakes and separated flow.
    #[serde(rename = "sst-ddes")]
    SstDdes,
}

impl TurbulenceModel {
    /// True for the models that carry `nu~` of Spalart and Allmaras.
    pub fn spalart_allmaras(self) -> bool {
        matches!(self, TurbulenceModel::Sa | TurbulenceModel::SaDdes)
    }

    /// True for the models with transport equations (every one but the subgrid model): they
    /// need the compressible run, refinement and wall elements on the bodies.
    pub fn transported(self) -> bool {
        self != TurbulenceModel::Subgrid
    }

    /// The value of `turbulence.model` in a case file.
    pub fn name(self) -> &'static str {
        match self {
            TurbulenceModel::Subgrid => "subgrid",
            TurbulenceModel::Sa => "sa",
            TurbulenceModel::SaDdes => "sa-ddes",
            TurbulenceModel::Sst => "sst",
            TurbulenceModel::SstDdes => "sst-ddes",
        }
    }
}

/// `[turbulence]`: the model of the turbulence the grid does not resolve
/// (`docs/spec/turbulence.md`). Without the table the subgrid model of `[collision]`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TurbulenceConfig {
    pub model: TurbulenceModel,
    // ==================== wall columns: begin (docs/spec/wall_column.md)
    /// Columns of fine rows on the walls solve the boundary layer between the wall and the
    /// height of a few cells, where the cells alone mix too much, and give the wall stress and
    /// the velocity of the cells there. Needs a model with transport equations (`"sa"`,
    /// `"sa-ddes"`, `"sst"` or `"sst-ddes"`), whose values the columns carry.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub wall_columns: bool,
    // ==================== wall columns: end
}

impl TurbulenceConfig {
    /// True for the table of a case file without `[turbulence]`.
    pub fn is_default(&self) -> bool {
        *self == TurbulenceConfig::default()
    }
}
// ==================== turbulence: end

/// Number format of the distribution buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StorageFormat {
    /// IEEE double precision.
    #[default]
    Fp64,
    /// 64-bit fixed point with `frac_bits` fractional bits.
    Fx64,
}

/// `[storage]`: how distributions are stored (`docs/spec/layout.md` section 4).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StorageConfig {
    pub format: StorageFormat,
    /// Fractional bits of the fixed-point format, 1 to 62. Required for `fx64`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frac_bits: Option<u8>,
}

impl StorageConfig {
    /// Storage code of the kernels: 0 for fp64, 1 for fx64.
    pub fn code(&self) -> u32 {
        match self.format {
            StorageFormat::Fp64 => 0,
            StorageFormat::Fx64 => 1,
        }
    }

    /// Fractional bits in effect: 0 for fp64.
    pub fn fractional_bits(&self) -> u32 {
        match self.format {
            StorageFormat::Fp64 => 0,
            StorageFormat::Fx64 => u32::from(self.frac_bits.unwrap_or(0)),
        }
    }
}

/// Shape of a rotating region, selected by `type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum RegionShape {
    /// Cylinder around the rotation axis, from `axial_min` to `axial_max` along the axis
    /// measured from the region's origin (m).
    Cylinder {
        radius: f64,
        axial_min: f64,
        axial_max: f64,
    },
    /// Sphere around the region's origin (m).
    Sphere { radius: f64 },
}

/// `[[rotating]]`: a region whose grid rotates with the given angular velocity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotatingConfig {
    pub name: String,
    /// Direction of the rotation axis; it does not have to be normalised.
    pub axis: [f64; 3],
    /// A point on the axis, in m.
    pub origin: [f64; 3],
    /// Angular velocity in rad/s, right-handed about `axis`.
    pub omega: f64,
    pub shape: RegionShape,
}

/// `[frame]`: motion of the frame of reference the whole domain is fixed to
/// (`docs/DESIGN.md` section 4.6). Without the table the domain is at rest.
///
/// Geometry and domain faces are fixed in this frame. The fluid feels the motion as
/// body forces (acceleration, Coriolis, centrifugal and Euler force), so a change of
/// `free_stream` or `omega` accelerates the whole fluid at once instead of sending a
/// pressure wave in from the boundaries.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FrameConfig {
    /// Velocity of the undisturbed fluid as the domain sees it, in m/s: the free stream
    /// of an external flow. `[30.0, 0.0, 0.0]` is a body in a 30 m/s stream along +x.
    /// It is the same as the domain moving at `-free_stream` through fluid at rest,
    /// which is how the solver treats it: the origin of the frame has the velocity
    /// `-free_stream`, along axes that are those of the domain at time 0.
    pub free_stream: [f64; 3],
    /// Direction of the fixed axis the frame turns about; it does not have to be
    /// normalised. Required when the frame turns.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub axis: Option<[f64; 3]>,
    /// A point on that axis, in m.
    pub origin: [f64; 3],
    /// Angular velocity of the frame in rad/s, right-handed about `axis`. Default 0.
    pub omega: f64,
}

impl FrameConfig {
    /// True when the frame neither moves nor turns at its commanded values.
    pub fn is_at_rest(&self) -> bool {
        self.free_stream == [0.0; 3] && self.omega == 0.0
    }

    /// Velocity `V` of the origin of the frame in m/s: `-free_stream`.
    pub fn origin_velocity(&self) -> [f64; 3] {
        self.free_stream.map(|v| -v)
    }

    /// Angular velocity vector of the frame in rad/s: `omega` along the normalised
    /// `axis`. Zero without an axis.
    pub fn angular_velocity(&self) -> [f64; 3] {
        match self.axis {
            Some(axis) => {
                let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
                if norm > 0.0 && norm.is_finite() {
                    axis.map(|a| self.omega * a / norm)
                } else {
                    [0.0; 3]
                }
            }
            None => [0.0; 3],
        }
    }
}

/// `[[rotating_wall]]`: a wall that turns in itself. Its shape and its grid stay where
/// they are; only the velocity of its surface is that of a body turning about the axis,
/// `omega x (r - origin)`. For axisymmetric bodies (a wheel, a shaft) and for domain
/// faces (a spinning lid). A body that is not axisymmetric needs a `[[rotating]]`
/// region instead.
///
/// Exactly one of `face` and `geometry` says which wall it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotatingWallConfig {
    /// A face of the domain whose type is `wall`. Its `velocity` is added to the
    /// rotation, and `axis` must be normal to the face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face: Option<Face>,
    /// Name of a `[[geometry]]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<String>,
    /// Direction of the rotation axis; it does not have to be normalised.
    pub axis: [f64; 3],
    /// A point on the axis, in m.
    pub origin: [f64; 3],
    /// Angular velocity in rad/s, right-handed about `axis`.
    pub omega: f64,
}

impl RotatingWallConfig {
    /// The wall for logs: `face zmax` or `geometry wheel`.
    pub fn label(&self) -> String {
        match (&self.face, &self.geometry) {
            (Some(face), _) => format!("face {}", face.key()),
            (None, Some(name)) => format!("geometry {name}"),
            (None, None) => "no wall".to_string(),
        }
    }
}

/// Value of a commanded quantity in a `[[schedule]]`: a number, or three numbers for a
/// velocity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScheduleValue {
    Scalar(f64),
    Vector([f64; 3]),
}

impl ScheduleValue {
    /// The components: one or three numbers.
    pub fn components(&self) -> &[f64] {
        match self {
            ScheduleValue::Scalar(value) => std::slice::from_ref(value),
            ScheduleValue::Vector(value) => value,
        }
    }
}

impl Serialize for ScheduleValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ScheduleValue::Scalar(value) => serializer.serialize_f64(*value),
            ScheduleValue::Vector(value) => value.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ScheduleValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ValueVisitor;

        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = ScheduleValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a number or a list of three numbers")
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<ScheduleValue, E> {
                Ok(ScheduleValue::Scalar(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<ScheduleValue, E> {
                Ok(ScheduleValue::Scalar(v as f64))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<ScheduleValue, E> {
                Ok(ScheduleValue::Scalar(v as f64))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ScheduleValue, A::Error> {
                let mut value = [0.0; 3];
                for (i, component) in value.iter_mut().enumerate() {
                    *component = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                }
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(4, &self));
                }
                Ok(ScheduleValue::Vector(value))
            }
        }

        deserializer.deserialize_any(ValueVisitor)
    }
}

/// `[[schedule]]`: one planned change of a commanded quantity (`docs/DESIGN.md`
/// section 4.9). At `start` the quantity leaves whatever value it has and reaches
/// `value` after `duration`, along the same smooth curve as the start-up ramp.
///
/// A quantity starts at rest (zero), goes to the value of its own key from time 0 over
/// `startup.ramp_time`, and then follows its schedule entries in the order of their
/// start times. An entry that starts before the previous transition has ended takes
/// over from the value, rate and acceleration reached, so nothing jumps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleConfig {
    /// Key of the commanded quantity, written as for `lbmctl set`:
    /// `frame.free_stream`, `frame.omega`, `rotating[0].omega`,
    /// `rotating_wall[0].omega`, `boundary.<face>.velocity`, `boundary.<face>.pressure`,
    /// `boundary.<face>.pressure_gradient` or `boundary.<face>.velocity_gradient`.
    pub key: String,
    /// Simulated time in s at which the transition starts.
    pub start: f64,
    /// Value reached at the end of the transition, in the form and unit of the key
    /// itself: a number, or three numbers for a velocity.
    pub value: ScheduleValue,
    /// Length of the transition in s. Default: `startup.ramp_time`. 0 jumps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
}

/// A quantity that can be written to VTK files or drawn in a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Field {
    Density,
    Pressure,
    Velocity,
    VelocityX,
    VelocityY,
    VelocityZ,
    VelocityMagnitude,
    Vorticity,
    VorticityX,
    VorticityY,
    VorticityZ,
    VorticityMagnitude,
    QCriterion,
    Temperature,
    EddyViscosity,
    Sensor,
    Level,
    Flags,
    /// Part of the cell volume that holds fluid, 0 to 1: below 1 in the cells the wall
    /// cuts.
    FluidFraction,
    /// Numerical schlieren `|grad rho| / rho` in 1/m: large across a shock and wherever the
    /// density changes over a few cells. The compressible run computes it.
    Schlieren,
    /// `nu~ / nu_inf`: the working variable of the Spalart-Allmaras model over the kinematic
    /// viscosity of the reference state. A run with `turbulence.model = "sa"` computes it;
    /// there `eddy_viscosity` is the eddy viscosity of the model.
    NuTilde,
    /// Turbulent kinetic energy `k` of the k-omega SST model in m^2/s^2. A run with
    /// `turbulence.model = "sst"` or `"sst-ddes"` computes it; there `eddy_viscosity` is the
    /// eddy viscosity of the model.
    TurbulentKineticEnergy,
    /// Specific dissipation rate `omega` of the k-omega SST model in 1/s. A run with
    /// `turbulence.model = "sst"` or `"sst-ddes"` computes it.
    SpecificDissipation,
}

impl Field {
    /// Every field, in declaration order.
    pub const ALL: [Field; 23] = [
        Field::Density,
        Field::Pressure,
        Field::Velocity,
        Field::VelocityX,
        Field::VelocityY,
        Field::VelocityZ,
        Field::VelocityMagnitude,
        Field::Vorticity,
        Field::VorticityX,
        Field::VorticityY,
        Field::VorticityZ,
        Field::VorticityMagnitude,
        Field::QCriterion,
        Field::Temperature,
        Field::EddyViscosity,
        Field::Sensor,
        Field::Level,
        Field::Flags,
        Field::FluidFraction,
        Field::Schlieren,
        Field::NuTilde,
        Field::TurbulentKineticEnergy,
        Field::SpecificDissipation,
    ];

    /// Name used in configuration files and as the array name in VTK files.
    pub const fn name(self) -> &'static str {
        match self {
            Field::Density => "density",
            Field::Pressure => "pressure",
            Field::Velocity => "velocity",
            Field::VelocityX => "velocity_x",
            Field::VelocityY => "velocity_y",
            Field::VelocityZ => "velocity_z",
            Field::VelocityMagnitude => "velocity_magnitude",
            Field::Vorticity => "vorticity",
            Field::VorticityX => "vorticity_x",
            Field::VorticityY => "vorticity_y",
            Field::VorticityZ => "vorticity_z",
            Field::VorticityMagnitude => "vorticity_magnitude",
            Field::QCriterion => "q_criterion",
            Field::Temperature => "temperature",
            Field::EddyViscosity => "eddy_viscosity",
            Field::Sensor => "sensor",
            Field::Level => "level",
            Field::Flags => "flags",
            Field::FluidFraction => "fluid_fraction",
            Field::Schlieren => "schlieren",
            Field::NuTilde => "nu_tilde",
            Field::TurbulentKineticEnergy => "turbulent_kinetic_energy",
            Field::SpecificDissipation => "specific_dissipation",
        }
    }

    /// True for the two 3-vector fields, which a slice cannot colour directly.
    pub const fn is_vector(self) -> bool {
        matches!(self, Field::Velocity | Field::Vorticity)
    }
}

/// A quantity on the wall that can be written to the surface files, one value per
/// triangle of the wall the grid reconstructs. The names are the array names in the
/// `.vtp` files; `pressure`, `temperature` and `level` are the quantities of the same
/// name in the volume files, in the same units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceField {
    /// Wall pressure in Pa.
    Pressure,
    /// (p - p_ref) / (rho U^2 / 2) with the reference values of the case.
    PressureCoefficient,
    /// Wall shear stress in Pa, a vector: the force per area the fluid exerts on the
    /// wall along the wall.
    WallShearStress,
    /// |wall shear stress| / (rho U^2 / 2) with the reference values of the case, negative
    /// where the flow along the wall runs against the free stream (`frame.free_stream`, or
    /// +x without one): reversed flow, as in a separation bubble.
    SkinFrictionCoefficient,
    /// Distance of the first cell centre from the wall in wall units.
    YPlus,
    /// Wall temperature in K.
    Temperature,
    /// Heat flux from the wall into the fluid in W/m^2.
    HeatFlux,
    /// Distance from the cell centre to the wall in m.
    WallDistance,
    /// Area times normal into the fluid in m^2, a vector; the pressure force on a body
    /// is the sum of pressure times this.
    AreaVector,
    /// Refinement level of the cell the triangle lies in.
    Level,
    /// Index of the wall element (the cell) the triangle belongs to.
    Element,
}

impl SurfaceField {
    /// Every surface field, in declaration order.
    pub const ALL: [SurfaceField; 11] = [
        SurfaceField::Pressure,
        SurfaceField::PressureCoefficient,
        SurfaceField::WallShearStress,
        SurfaceField::SkinFrictionCoefficient,
        SurfaceField::YPlus,
        SurfaceField::Temperature,
        SurfaceField::HeatFlux,
        SurfaceField::WallDistance,
        SurfaceField::AreaVector,
        SurfaceField::Level,
        SurfaceField::Element,
    ];

    /// Name used in configuration files and as the array name in `.vtp` files.
    pub const fn name(self) -> &'static str {
        match self {
            SurfaceField::Pressure => "pressure",
            SurfaceField::PressureCoefficient => "pressure_coefficient",
            SurfaceField::WallShearStress => "wall_shear_stress",
            SurfaceField::SkinFrictionCoefficient => "skin_friction_coefficient",
            SurfaceField::YPlus => "y_plus",
            SurfaceField::Temperature => "temperature",
            SurfaceField::HeatFlux => "heat_flux",
            SurfaceField::WallDistance => "wall_distance",
            SurfaceField::AreaVector => "area_vector",
            SurfaceField::Level => "level",
            SurfaceField::Element => "element",
        }
    }

    /// True for the two 3-vector fields.
    pub const fn is_vector(self) -> bool {
        matches!(
            self,
            SurfaceField::WallShearStress | SurfaceField::AreaVector
        )
    }
}

/// `[output.surface]`: ParaView files of the wall. The surface in them is the one the
/// grid reconstructs and the solver computes with, not the geometry file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SurfaceConfig {
    /// Steps between two files; 0 writes none.
    pub interval: u64,
    /// Arrays written, one value per triangle.
    pub fields: Vec<SurfaceField>,
    /// Compress the arrays with zlib.
    pub compress: bool,
}

impl Default for SurfaceConfig {
    fn default() -> Self {
        Self {
            interval: 0,
            fields: vec![SurfaceField::Pressure, SurfaceField::WallShearStress],
            compress: true,
        }
    }
}

/// `[output.vtk]`: ParaView files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VtkConfig {
    /// Steps between two files; 0 writes none.
    pub interval: u64,
    /// Fields written as cell data.
    pub fields: Vec<Field>,
    /// Compress the arrays with zlib.
    pub compress: bool,
    /// Write the solid cells too. By default a file holds the fluid cells only, so the
    /// body shows as a hole whose exact wall is in the surface files.
    pub solid_cells: bool,
    /// Number format of the floating-point arrays: `float32` (default) or `float64`.
    /// A file another run is to start from (`[initial]`) should either be written as
    /// `float64` or hold the field `pressure`: in single precision `density`, which
    /// lies near the reference density, gives the density deviation back with an error
    /// of 5.0e-8 of the reference density, while `pressure` is the deviation itself
    /// and gives it back with 3.8e-11 (measured in `docs/reports/init.md`).
    pub precision: FloatPrecision,
}

impl Default for VtkConfig {
    fn default() -> Self {
        Self {
            interval: 0,
            fields: vec![Field::Density, Field::Velocity],
            compress: true,
            solid_cells: false,
            precision: FloatPrecision::Float32,
        }
    }
}

/// Number format of floating-point arrays in output files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloatPrecision {
    /// IEEE single precision: half the file size, about seven digits.
    #[default]
    Float32,
    /// IEEE double precision: the values as the solver holds them.
    Float64,
}

impl VtkConfig {
    /// The array `name` of a volume file in the number format of `precision`: an `f64`
    /// buffer is written as `Float32` unless the precision is `float64`. Buffers of
    /// other types keep their type.
    pub fn array<'a>(&self, name: &'a str, view: FieldView<'a>) -> CellArray<'a> {
        let array = CellArray::new(name, view);
        match self.precision {
            FloatPrecision::Float32 => array.as_f32(),
            FloatPrecision::Float64 => array,
        }
    }

    /// The cells a volume file holds, from the flag bytes of the solver
    /// (`flags[patch * 64 + cell]`): fluid cells, and solid cells with `solid_cells`.
    /// Inactive cells are never written.
    pub fn mask<'a>(&self, flags: &'a [u8]) -> crate::field::CellMask<'a> {
        if self.solid_cells {
            crate::field::CellMask::skip_inactive(flags)
        } else {
            crate::field::CellMask::fluid_only(flags)
        }
    }
}

/// `[[output.slice]]`: a PNG cross-section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SliceConfig {
    /// Start of the file name: letters, digits, `_`, `-` and `.` only.
    pub name: String,
    /// Normal of the cutting plane: `x`, `y` or `z`.
    pub plane: Axis,
    /// Coordinate of the plane along its normal, in m.
    pub position: f64,
    /// Scalar field to colour.
    pub field: Field,
    /// `"auto"` or `[min, max]`. Default `"auto"`.
    #[serde(default)]
    pub range: ColorRange,
    /// `viridis`, `diverging` (blue, white, red), `grey` or `rainbow` (blue, green, red).
    /// Default `viridis`.
    #[serde(default)]
    pub colormap: Colormap,
    /// Steps between two images; 0 draws the slice only on request. Default 0.
    #[serde(default)]
    pub interval: u64,
    /// Draw patch outlines. Default false.
    #[serde(default)]
    pub outlines: bool,
    /// Draw every cell as its outline in the colour of its value, black inside, instead
    /// of filling it. The finest cell needs `pixel_size / scale` of at most half its edge
    /// for its inside to show. Default false.
    #[serde(default)]
    pub wireframe: bool,
    /// Fill every cell with the colour of its value and draw the grid over it in grey: the
    /// left and bottom edge of every cell that is at least two pixels across. Not with
    /// `wireframe`. Default false.
    #[serde(default)]
    pub grid: bool,
    /// Edge length of a pixel in m. Default: the finest cell the plane cuts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_size: Option<f64>,
    /// Integer magnification applied on top of `pixel_size`. Default 1.
    #[serde(default = "one_u32")]
    pub scale: u32,
    /// Upper limit for the longer side of the plot in pixels: the pixel size is doubled
    /// until the plot fits, which leaves out detail. Default 4096.
    #[serde(default = "default_slice_max_side")]
    pub max_side: u32,
    /// Part of the plane to draw, `[u_min, u_max, v_min, v_max]` in m. The image axes
    /// (u, v) are (y, z) for an x plane, (x, z) for a y plane and (x, y) for a z plane.
    /// Default: the whole cross-section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<[f64; 4]>,
}

impl SliceConfig {
    /// Drawing options of this slice, with `title` above the plot.
    pub fn options(&self, title: Option<String>) -> SliceOptions {
        SliceOptions {
            colormap: self.colormap,
            range: self.range,
            pixel_size: self.pixel_size,
            scale: self.scale,
            window: self.window,
            outlines: self.outlines,
            wireframe: self.wireframe,
            grid: self.grid,
            max_side: self.max_side,
            title,
            ..SliceOptions::default()
        }
    }

    /// The cutting plane of this slice.
    pub fn plane(&self) -> crate::slice::Plane {
        crate::slice::Plane {
            axis: self.plane,
            position: self.position,
        }
    }
}

/// `[[output.slice_data]]`: the values of a cross-section as a ParaView image file (`.vti`),
/// one file per output step with every field of `fields`, to draw later with any colour map
/// and range (`lbm-slice`). The raster is the one a `[[output.slice]]` of the same plane,
/// window and pixel size draws: one value per pixel, that of the cell under its centre.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SliceDataConfig {
    /// Start of the file name: letters, digits, `_`, `-` and `.` only.
    pub name: String,
    /// Normal of the cutting plane: `x`, `y` or `z`.
    pub plane: Axis,
    /// Coordinate of the plane along its normal, in m.
    pub position: f64,
    /// Fields to store. A vector is stored with its three components.
    pub fields: Vec<Field>,
    /// Steps between two files; 0 writes none. Default 0.
    #[serde(default)]
    pub interval: u64,
    /// Edge length of a pixel in m. Default: the finest cell the plane cuts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_size: Option<f64>,
    /// Upper limit for the longer side of the raster in pixels: the pixel size is doubled
    /// until it fits, which leaves out detail. Default 4096.
    #[serde(default = "default_slice_max_side")]
    pub max_side: u32,
    /// Part of the plane to store, `[u_min, u_max, v_min, v_max]` in m, in the image axes of
    /// `[[output.slice]]`. Default: the whole cross-section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<[f64; 4]>,
    /// Compress the arrays with zlib. Default true.
    #[serde(default = "yes")]
    pub compress: bool,
}

impl SliceDataConfig {
    /// The raster of the file as the options of a plot.
    pub fn options(&self) -> SliceOptions {
        SliceOptions {
            pixel_size: self.pixel_size,
            window: self.window,
            max_side: self.max_side,
            ..SliceOptions::default()
        }
    }

    /// The cutting plane.
    pub fn plane(&self) -> crate::slice::Plane {
        crate::slice::Plane {
            axis: self.plane,
            position: self.position,
        }
    }
}

/// `[output]`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    pub vtk: VtkConfig,
    pub surface: SurfaceConfig,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub slice: Vec<SliceConfig>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub slice_data: Vec<SliceDataConfig>,
    /// `[output.forces]`.
    pub forces: ForcesConfig,
}

/// `[output.forces]`: the force the fluid exerts on the bodies, the sum of the momentum
/// their walls take in one step of the finest level, written to `forces.csv` in the output
/// directory (beside `history.csv`) with its moment and coefficients. All bodies of
/// `[[geometry]]` together.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ForcesConfig {
    /// Steps between two rows; 0 writes none.
    pub interval: u64,
    /// The point the moment is taken about, m.
    pub moment_point: [f64; 3],
    /// Reference area of the coefficients, m^2. Not set: `reference.length` times the
    /// extent of the domain along z (the span of a wing across a periodic box).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_area: Option<f64>,
}

impl Default for ForcesConfig {
    fn default() -> Self {
        Self {
            interval: 0,
            moment_point: [0.0; 3],
            reference_area: None,
        }
    }
}

/// `[checkpoint]`: restart files. A checkpoint is always written when the run stops,
/// whatever these keys say.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CheckpointConfig {
    /// Steps between two checkpoints during the run; 0 writes one only when the run
    /// stops.
    pub interval: u64,
    /// Number of most recent checkpoints kept on disk, at least 1.
    pub keep: u32,
    /// Whether the multi-level compressible run compresses the rows of its checkpoints
    /// (`lbm-pack`, `amr_pool.md` 14.54); the other runs write them raw. Files of either kind
    /// are read whatever this says.
    pub compress: bool,
}

impl Default for CheckpointConfig {
    fn default() -> Self {
        Self {
            interval: 0,
            keep: 2,
            compress: true,
        }
    }
}

/// `[control]`: talking to the run while it is in progress.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlConfig {
    /// Listen for commands on 127.0.0.1.
    pub tcp: bool,
    /// TCP port. 0 lets the system choose; the port in use is written to
    /// `control.json` in the output directory either way.
    pub port: u16,
    /// Re-read the configuration file when it changes.
    pub poll_file: bool,
}

/// Default TCP port of the control server.
pub const DEFAULT_CONTROL_PORT: u16 = 47800;

impl Default for ControlConfig {
    fn default() -> Self {
        Self {
            tcp: true,
            port: DEFAULT_CONTROL_PORT,
            poll_file: true,
        }
    }
}

/// What to do about existing checkpoints when a run starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestartMode {
    /// Continue from the newest valid checkpoint in the output directory if there is
    /// one, otherwise start from the initial condition.
    #[default]
    Auto,
    /// Always start from the initial condition.
    Never,
    /// Continue from the newest valid checkpoint and fail if there is none.
    Always,
}

/// `[startup]`: how the flow is brought up from rest (`docs/DESIGN.md` section 4.9).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StartupConfig {
    /// Time in s over which the commanded velocities rise smoothly from zero to their
    /// targets. Absent: [`StartupConfig::DEFAULT_RAMP_CONVECTIVE_TIMES`] times
    /// `reference.length / reference.velocity`. 0: no ramp, the flow starts at the
    /// targets. [`Config::ramp_time`] gives the time in effect.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ramp_time: Option<f64>,
}

impl StartupConfig {
    /// Length of the ramp when `startup.ramp_time` is not given, in convective times
    /// (`reference.length / reference.velocity`).
    pub const DEFAULT_RAMP_CONVECTIVE_TIMES: f64 = 5.0;
}

impl Config {
    /// The ramp time in effect, in s: `startup.ramp_time` if it is given, else five
    /// times `reference.length / reference.velocity`. 0 means no ramp.
    pub fn ramp_time(&self) -> f64 {
        self.startup.ramp_time.unwrap_or(
            StartupConfig::DEFAULT_RAMP_CONVECTIVE_TIMES * self.reference.length
                / self.reference.velocity,
        )
    }
}

/// Which data of a VTK file the initial state is taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceData {
    /// The data that holds the velocity column: cell data if it is there, else point
    /// data.
    #[default]
    Auto,
    /// Cell data, taken as values at the cell centres.
    Cell,
    /// Point data.
    Point,
}

/// One column name, or several for the components of a vector. In configuration files:
/// `"velocity"` or `["Ux", "Uy", "Uz"]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnNames(pub Vec<String>);

impl ColumnNames {
    /// The names: one for a column with several components, else one per component.
    pub fn names(&self) -> &[String] {
        &self.0
    }
}

impl Serialize for ColumnNames {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0.as_slice() {
            [single] => serializer.serialize_str(single),
            names => names.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ColumnNames {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NamesVisitor;

        impl<'de> Visitor<'de> for NamesVisitor {
            type Value = ColumnNames;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a column name or a list of column names")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<ColumnNames, E> {
                Ok(ColumnNames(vec![v.to_string()]))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ColumnNames, A::Error> {
                let mut names = Vec::new();
                while let Some(name) = seq.next_element::<String>()? {
                    names.push(name);
                }
                Ok(ColumnNames(names))
            }
        }

        deserializer.deserialize_any(NamesVisitor)
    }
}

/// `[initial.columns]`: which column of the file is which quantity. The defaults are
/// the array names of this solver's own volume files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InitialColumns {
    /// Velocity: the name of a three-component column, or three names of scalar
    /// columns. Default `"velocity"`.
    pub velocity: ColumnNames,
    /// Pressure column. Default `"pressure"`. Not used when `density` is given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pressure: Option<String>,
    /// Density column; when given it is used instead of the pressure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub density: Option<String>,
    /// Temperature column.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<String>,
    /// Column of the kinematic eddy viscosity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eddy_viscosity: Option<String>,
    /// Column that marks the usable points: only points whose value in it equals
    /// `mask_value` are taken. With this solver's `flags` array and the default value 0
    /// these are the fluid cells.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    /// Value of the `mask` column that marks a usable point. Default 0.
    pub mask_value: f64,
    /// Coordinate columns of a table (`.csv`, `.txt`, `.dat`): three names, or two for
    /// a planar table, whose points get z = 0. Default `["x", "y", "z"]`; ParaView
    /// writes `["Points:0", "Points:1", "Points:2"]`. VTK files carry their coordinates
    /// and do not use the key.
    pub coordinates: ColumnNames,
}

impl Default for InitialColumns {
    fn default() -> Self {
        Self {
            velocity: ColumnNames(vec!["velocity".to_string()]),
            pressure: Some("pressure".to_string()),
            density: None,
            temperature: None,
            eddy_viscosity: None,
            mask: None,
            mask_value: 0.0,
            coordinates: ColumnNames(vec!["x".to_string(), "y".to_string(), "z".to_string()]),
        }
    }
}

/// `[initial.source]`: the units of the file and the reference state of the solution
/// in it. Velocities are scaled by `reference.velocity / velocity`, and the pressure
/// keeps its ratio to the dynamic pressure, so a solution at another speed arrives at
/// the conditions of this run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InitialSource {
    /// Metres per unit of the coordinates of the file (0.001 for millimetres).
    pub length_unit: f64,
    /// Metres per second per unit of the velocity columns.
    pub velocity_unit: f64,
    /// Pascal per unit of the pressure column.
    pub pressure_unit: f64,
    /// Reference velocity of the source in m/s. Default: `reference.velocity`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub velocity: Option<f64>,
    /// Reference pressure of the source, in the unit of its pressure column: the
    /// pressure of its undisturbed fluid. Default 0.
    pub pressure: f64,
    /// Reference density of the source: in the unit of its density column when that is
    /// used, in kg/m^3 when the pressure column is used. Default: `fluid.density`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub density: Option<f64>,
}

impl Default for InitialSource {
    fn default() -> Self {
        Self {
            length_unit: 1.0,
            velocity_unit: 1.0,
            pressure_unit: 1.0,
            velocity: None,
            pressure: 0.0,
            density: None,
        }
    }
}

/// `[initial.interpolation]`: how values get from the points of the file to the cell
/// centres.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InterpolationConfig {
    /// Source points used for the fit at one cell centre. Default 32.
    pub neighbors: u32,
    /// A cell that holds at least this many source points takes their average instead
    /// of a fit (a source finer than the grid). Default 8.
    pub average_min_points: u32,
    /// A cell counts as covered by the source when its nearest source point is no
    /// farther than this factor times the local spacing of the source points.
    /// Default 2.
    pub cover_factor: f64,
    /// Replaces the rule of `cover_factor`: covered means a source point within this
    /// distance in m.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cover_distance: Option<f64>,
    /// Width in m over which cells the source does not cover go over to the reference
    /// state (the free stream). Without it they take the values of the nearest source
    /// points.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend_width: Option<f64>,
}

impl Default for InterpolationConfig {
    fn default() -> Self {
        Self {
            neighbors: 32,
            average_min_points: 8,
            cover_factor: 2.0,
            cover_distance: None,
            blend_width: None,
        }
    }
}

/// `[initial]`: start from a solution in a file instead of from rest
/// (`docs/DESIGN.md` section 4.10). Only coordinates, velocity and pressure or density
/// are read; the distributions are rebuilt from them and their gradients.
///
/// The file is used when the run starts from its initial condition. A run that
/// continues from a checkpoint (`run.restart`) does not read it.
///
/// A point `p` of the file ends up at `R * (scale * length_unit * p) + translate`, the
/// placement rule of `[[geometry]]`; velocities are turned by the same `R`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialConfig {
    /// `.vtu` or legacy `.vtk` file, or a table with a header line (`.csv`, `.txt`,
    /// `.dat`). A relative path is relative to the configuration file.
    pub file: String,
    /// For VTK files: take cell data, point data, or whichever holds the velocity.
    /// Default `auto`.
    #[serde(default)]
    pub data: SourceData,
    /// Start from the equilibrium of the interpolated density and velocity and leave
    /// the stresses out. For comparisons; the start is rougher. Default false.
    #[serde(default)]
    pub equilibrium_only: bool,
    /// Size of this run over the size of the source, applied to coordinates in metres.
    /// Default 1.
    #[serde(default = "one")]
    pub scale: f64,
    /// Rotation angles in degrees about the x, y and z axis, applied in that order.
    #[serde(default)]
    pub rotate: [f64; 3],
    /// Translation in m, applied last.
    #[serde(default)]
    pub translate: [f64; 3],
    /// `[initial.columns]`.
    #[serde(default)]
    pub columns: InitialColumns,
    /// `[initial.source]`.
    #[serde(default)]
    pub source: InitialSource,
    /// `[initial.frame]`: motion of the frame of this run as seen from the frame the
    /// source velocities are given in, with the keys of `[frame]`. Not given: the
    /// source is in the frame of this run, as a solution of this solver or a
    /// body-fixed solution is. A source in the laboratory frame repeats the values of
    /// `[frame]` here; its velocities then lose the frame velocity on the way in.
    #[serde(default)]
    pub frame: FrameConfig,
    /// `[initial.interpolation]`.
    #[serde(default)]
    pub interpolation: InterpolationConfig,
}

impl InitialConfig {
    /// The file path, resolved against the directory of the configuration file.
    pub fn resolved_file(&self, config_dir: &Path) -> PathBuf {
        let file = Path::new(&self.file);
        if file.is_absolute() {
            file.to_path_buf()
        } else {
            config_dir.join(file)
        }
    }

    /// True for a table (`.csv`, `.txt`, `.dat`), false for a VTK file.
    pub fn is_table(&self) -> bool {
        matches!(
            file_extension(&self.file).as_deref(),
            Some("csv" | "txt" | "dat")
        )
    }

    /// The rotation `R` of `rotate` as a matrix: `x_run = R x_source`.
    pub fn rotation(&self) -> [[f64; 3]; 3] {
        rotation_xyz_degrees(self.rotate)
    }
}

/// Lower-case extension of a file name.
pub(crate) fn file_extension(file: &str) -> Option<String> {
    Path::new(file)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
}

/// The rotation matrix of the `rotate` keys: angles in degrees about x, y and z,
/// applied in that order (`R = Rz * Ry * Rx`).
pub fn rotation_xyz_degrees(rotate: [f64; 3]) -> [[f64; 3]; 3] {
    let [ax, ay, az] = rotate.map(f64::to_radians);
    let (sx, cx) = ax.sin_cos();
    let (sy, cy) = ay.sin_cos();
    let (sz, cz) = az.sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

/// `[run]`: when the run ends.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RunConfig {
    /// Stop after this many steps (counted from step 0 of the case, not from a restart).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u64>,
    /// Stop when the simulated time reaches this many seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_time: Option<f64>,
    /// Stop after this many hours of wall-clock time in the current process.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_wall_hours: Option<f64>,
    /// Stop, after a checkpoint, when the flow has become steady: when the largest
    /// change of the velocity over one convective time
    /// (`reference.length / reference.velocity`), divided by `reference.velocity`,
    /// stays below this value. Not set: the run does not look for a steady state.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_tolerance: Option<f64>,
    /// Set to true to stop the run at the next step boundary.
    pub stop: bool,
    pub restart: RestartMode,
}

/// `[devices]`: what computes. The CPU threads and the GPUs always work together; there
/// is no GPU-only mode. Patches move between the devices while the run is in progress
/// (`[devices.balance]`). With kernels built without CUDA the CPU threads compute alone,
/// whatever `gpus` lists. With kernels built with CUDA a run that finds no CUDA device ends
/// with an error at its start.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DeviceConfig {
    /// Threads of the CPU device. 0 uses `RAYON_NUM_THREADS` when it is set (the workspace's
    /// `.cargo/config.toml` sets 48 for the tests), else every logical core. With `cpu_nodes`
    /// the CPU devices share them evenly.
    pub cpu_threads: u32,
    /// NUMA nodes (Linux) of a compressible run with refinement levels (the AMR pool,
    /// `docs/spec/amr_pool.md` 14.53): the CPU is one device per listed node, whose step
    /// threads run on that node's CPUs and whose fields live in that node's memory. Empty (the
    /// default) is one CPU device on every core. A node may be listed more than once.
    pub cpu_nodes: Vec<u32>,
    /// CUDA device indices; at least one.
    pub gpus: Vec<u32>,
    /// How the patches of the levels above 0 are placed on the devices of a compressible run
    /// on the AMR pool (`docs/spec/amr_pool.md` 14.48, C-D77).
    pub fine_levels: FineLevels,
    /// `[devices.benchmark]`.
    pub benchmark: BenchmarkConfig,
    /// `[devices.balance]`.
    pub balance: BalanceConfig,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            cpu_threads: 0,
            cpu_nodes: Vec::new(),
            gpus: vec![0],
            fine_levels: FineLevels::Speed,
            benchmark: BenchmarkConfig::default(),
            balance: BalanceConfig::default(),
        }
    }
}

impl DeviceConfig {
    /// Number of CPU threads in effect: `cpu_threads`, or when it is 0 `RAYON_NUM_THREADS`
    /// (a positive number) or the number of logical cores.
    pub fn resolved_cpu_threads(&self) -> usize {
        if self.cpu_threads > 0 {
            self.cpu_threads as usize
        } else if let Some(n) = std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0) {
            n
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        }
    }
}

/// Where the patches of the levels above 0 go (`docs/spec/amr_pool.md` 14.48, C-D77).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FineLevels {
    /// By the speeds of the devices (Rule P, C-D51 and C-D56): each device takes the run of
    /// the curve whose work is its speed's share, and the cut between two devices goes
    /// through the levels above 0.
    #[default]
    Speed,
    /// By the pools alone: the faster end of the devices takes the curve first, each device
    /// as much as its pool holds. While the patches above level 0 fit one device no cut goes
    /// through them, and the devices exchange at level 0 only.
    Pools,
    /// Every level by itself (`docs/spec/amr_pool.md` 14.56, C-D88): the real patches of a
    /// level, in Morton order, are split by the speeds of the devices, the finest level first
    /// where a pool binds. Every substep of every level then takes the devices the same time.
    /// A patch and the patch that covers it may lie on different devices.
    Levels,
    /// By the pools as `Pools`, the levels above the flow's first (`docs/spec/amr_pool.md`
    /// 14.63, C-D95). With `compressible.amr.flow_max_level` below `amr.max_level` the levels
    /// above it hold the band at the walls and the steps down from it, whose patches are not
    /// computed away from their device. They take the pools first, with one cut among them;
    /// the levels of the flow take the slots that are left, with a cut of their own. Without
    /// such levels it is `Pools`.
    WallsFirst,
}

// ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
/// `[devices.benchmark]`: how fast the devices of a compressible run on the AMR pool compute
/// and how fast rows go between them (`docs/spec/load_queue.md`, Q-D10). The patches are
/// shared by these values from the start to the end of the run; no time of a step changes
/// them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BenchmarkConfig {
    /// Measure the values when the program starts (some seconds), before the first step. When
    /// false, those below are used as they are; the log of a run that measured them gives
    /// them in the form to copy here.
    pub enabled: bool,
    /// Million cell updates per second of every device: the GPUs of `devices.gpus` in their
    /// order, then the CPU (one value per node with `devices.cpu_nodes`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub speeds: Vec<f64>,
    /// GB/s of rows from host memory into the transit buffer of a GPU (packed on the host and
    /// sent) in the windows of the finest level, two steps long.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_buffer: Option<f64>,
    /// GB/s of rows from that buffer back into host memory in these windows: the passes waited
    /// for, the rows sent and put into their places.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_buffer: Option<f64>,
    /// The same in the windows of the other levels, one step long. Left out: the values above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_buffer_one_step: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_buffer_one_step: Option<f64>,
    /// Milliseconds a window takes before the patches come back at the pace of these values: the
    /// buffer starts empty. In the windows of the finest level, and in the others. Left out: 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub buffer_start: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub buffer_start_one_step: Option<f64>,
    /// Million cell updates per second of the CPU while the buffer works beside it, in the
    /// windows of the finest level and in the others. Left out: its value of `speeds`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beside_buffer: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beside_buffer_one_step: Option<f64>,
    /// What the CPU does in a window of load movement beside its passes, in million cells per
    /// second: ghost cells filled while the buffer works, and cells averaged for the level above.
    /// Both or none; without them the patches are shared as if this work took no time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fill_ghosts: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restrict: Option<f64>,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            speeds: Vec::new(),
            to_buffer: None,
            from_buffer: None,
            to_buffer_one_step: None,
            from_buffer_one_step: None,
            buffer_start: None,
            buffer_start_one_step: None,
            beside_buffer: None,
            beside_buffer_one_step: None,
            fill_ghosts: None,
            restrict: None,
        }
    }
}
// ==================== start benchmark: end

/// `[devices.balance]`: moving patches between the CPU and the GPUs from measured step
/// times. Every key may change while a run is in progress.
///
/// The compressible run on the AMR pool reads the two memory keys, and `enabled` with
/// `tolerance` at its start: with measured speeds and several devices it places the patches of
/// the next regrid by the time each device was busy in the steps, when the busiest was busier
/// than the least busy by more than `tolerance` (`docs/spec/amr_pool.md` 14.55, C-D87).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BalanceConfig {
    /// Move patches between devices when their step times drift apart. When false the
    /// initial split (fine levels on the GPU, coarse levels on the CPU) is kept.
    pub enabled: bool,
    /// Number of steps over which the step time of each device is measured before a
    /// rebalance is considered.
    pub window: u32,
    /// Imbalance tolerated before patches are moved, as a fraction of the step time
    /// (0.1 = devices may differ by 10 %).
    pub tolerance: f64,
    /// Largest number of patches moved in one rebalance.
    pub max_patches: u64,
    /// Memory the solver may use on each GPU, in GiB. Not set: the solver takes what is
    /// free on the device when the run starts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_memory_gb: Option<f64>,
    /// Memory the solver may use on the host, in GiB (`docs/spec/amr_pool.md` 14.39, C-D49).
    /// Not set: the physical memory free when the run starts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_memory_gb: Option<f64>,
}

impl Default for BalanceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window: 20,
            tolerance: 0.1,
            max_patches: 4096,
            gpu_memory_gb: None,
            host_memory_gb: None,
        }
    }
}

fn one() -> f64 {
    1.0
}

fn air_bulk_viscosity_ratio() -> f64 {
    AIR_BULK_VISCOSITY_RATIO
}

fn default_slice_max_side() -> u32 {
    SliceOptions::default().max_side
}

fn yes() -> bool {
    true
}

fn one_u32() -> u32 {
    1
}
