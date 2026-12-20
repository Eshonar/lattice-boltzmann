//! Checks on values that parse but cannot be used. Every problem names its key.

use std::collections::BTreeSet;
use std::path::Path;

use lbm_core::PATCH_N;

use super::schema::*;
use super::{ConfigError, KeyIssue};
use crate::slice::ColorRange;

/// Largest refinement level a configuration may ask for.
pub const MAX_LEVEL: u8 = 20;

/// Largest value accepted for step counts and cell counts, so they survive a round trip
/// through TOML's signed 64-bit integers.
const MAX_COUNT: u64 = i64::MAX as u64;

struct Issues(Vec<KeyIssue>);

impl Issues {
    fn add(&mut self, key: impl Into<String>, reason: impl Into<String>) {
        self.0.push(KeyIssue {
            key: key.into(),
            reason: reason.into(),
        });
    }

    /// Requires a finite number greater than zero.
    fn positive(&mut self, key: &str, value: f64) -> bool {
        if value.is_finite() && value > 0.0 {
            true
        } else {
            self.add(key, format!("must be a positive number (got {value})"));
            false
        }
    }

    /// Requires a finite number.
    fn finite(&mut self, key: &str, value: f64) -> bool {
        if value.is_finite() {
            true
        } else {
            self.add(key, format!("must be a finite number (got {value})"));
            false
        }
    }

    fn finite3(&mut self, key: &str, value: &[f64; 3]) -> bool {
        if value.iter().all(|v| v.is_finite()) {
            true
        } else {
            self.add(key, format!("must be three finite numbers (got {value:?})"));
            false
        }
    }

    fn count(&mut self, key: &str, value: u64) {
        if value > MAX_COUNT {
            self.add(key, format!("must be at most {MAX_COUNT} (got {value})"));
        }
    }
}

/// True for a non-empty name made of letters, digits, `_`, `-` and `.` that does not
/// start with a dot and is at most 64 characters long.
fn is_file_safe(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

const FILE_SAFE_RULE: &str =
    "must be 1 to 64 letters, digits, `_`, `-` or `.`, not starting with a dot";

impl Config {
    /// Checks every value. All problems are collected, so one run of the check lists
    /// everything that has to be fixed.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut issues = Issues(Vec::new());
        self.check_case(&mut issues);
        self.check_reference(&mut issues);
        self.check_fluid(&mut issues);
        let domain_ok = self.check_domain(&mut issues);
        self.check_boundary(&mut issues, domain_ok);
        self.check_geometry(&mut issues);
        let frame_turns =
            self.frame.omega != 0.0 || self.schedule.iter().any(|s| s.key == "frame.omega");
        Self::check_frame(&mut issues, "frame", &self.frame, frame_turns);
        self.check_amr(&mut issues);
        self.check_collision(&mut issues);
        self.check_startup(&mut issues);
        self.check_initial(&mut issues);
        self.check_storage(&mut issues);
        self.check_rotating(&mut issues);
        self.check_rotating_wall(&mut issues);
        self.check_schedule(&mut issues);
        self.check_output(&mut issues, domain_ok);
        self.check_run(&mut issues);
        self.check_devices(&mut issues);
        // ==================== compressible: begin (docs/spec/compressible.md 16)
        issues.0.extend(super::compressible::issues(self));
        // ==================== compressible: end
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        if self.turbulence.model.spalart_allmaras() && self.compressible.is_none() {
            issues.add(
                "turbulence.model",
                format!(
                    "\"{}\" is a model of the compressible run and needs [compressible] (docs/spec/turbulence.md 9.8)",
                    self.turbulence.model.name()
                ),
            );
        }
        if self.turbulence.wall_columns && self.compressible.is_none() {
            issues.add(
                "turbulence.wall_columns",
                "the wall columns are a model of the compressible run and need [compressible] (docs/spec/wall_column.md)".to_string(),
            );
        }
        // ==================== turbulence: end
        if issues.0.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Invalid(issues.0))
        }
    }

    /// Advice about values that are valid but unusual. Nothing here stops a run.
    pub fn lints(&self) -> Vec<String> {
        // ==================== compressible: begin (docs/spec/compressible.md 16)
        // the isothermal unit system and its advice do not apply
        if self.compressible.is_some() {
            return super::compressible::lints(self);
        }
        // ==================== compressible: end
        let mut lints = Vec::new();
        if !self.devices.cpu_nodes.is_empty() {
            lints.push(
                "devices.cpu_nodes is used by compressible runs with refinement levels only (the AMR pool); this run ignores it"
                    .to_string(),
            );
        }
        let units = self.units();
        if units.mach.is_finite() && units.mach > 0.3 {
            lints.push(format!(
                "the reference velocity is Mach {:.3} on the lattice (lattice velocity {:.4}); \
                 the low-Mach model loses accuracy above about 0.3",
                units.mach, units.lattice_velocity
            ));
        }
        let finest = units.lattice_viscosity(u32::from(self.max_level()));
        if units.lattice_viscosity0.is_finite() && units.lattice_viscosity0 < 1e-5 {
            lints.push(format!(
                "the lattice viscosity of level 0 is {:.3e}; the relaxation time is within \
                 3e-5 of its stability limit, so the run relies on the subgrid model",
                units.lattice_viscosity0
            ));
        }
        if finest.is_finite() && finest > 1.0 / 6.0 {
            lints.push(format!(
                "the lattice viscosity of the finest level is {finest:.4} (relaxation time above 1); \
                 a larger time step (higher reference.lattice_velocity) would be more accurate"
            ));
        }
        let levels = usize::from(self.max_level()) + 1;
        if self.amr.regrid_interval.len() > levels {
            lints.push(format!(
                "amr.regrid_interval has {} entries but there are only {levels} levels; \
                 the extra entries are not used",
                self.amr.regrid_interval.len()
            ));
        }
        if self.run.stop {
            lints
                .push("run.stop is true: the run will stop at the first step boundary".to_string());
        }
        if self.frame.free_stream != [0.0; 3] {
            for face in Face::ALL {
                let velocity = match self.face(face) {
                    BoundaryCondition::VelocityInlet { velocity, .. }
                    | BoundaryCondition::FarField { velocity, .. } => velocity,
                    _ => continue,
                };
                if velocity != [0.0; 3] {
                    lints.push(format!(
                        "boundary.{}.velocity is {:?} and frame.free_stream is {:?}: the values of open faces are those of the inertial frame, so the domain sees their sum at this face; with a free stream the velocity of such a face is usually left at 0",
                        face.key(),
                        velocity,
                        self.frame.free_stream
                    ));
                }
            }
        }
        if let Some(max_time) = self.run.max_time {
            for (i, entry) in self.schedule.iter().enumerate() {
                if entry.start >= max_time {
                    lints.push(format!(
                        "schedule[{i}] ({}) starts at {} s, when the run has already ended (run.max_time = {max_time} s)",
                        entry.key, entry.start
                    ));
                }
            }
        }
        lints
    }

    fn check_case(&self, issues: &mut Issues) {
        if !is_file_safe(&self.case.name) {
            issues.add("case.name", FILE_SAFE_RULE);
        }
        if let Some(dir) = &self.case.output_dir
            && dir.trim().is_empty()
        {
            issues.add("case.output_dir", "must not be empty");
        }
    }

    fn check_reference(&self, issues: &mut Issues) {
        let r = &self.reference;
        issues.positive("reference.length", r.length);
        let velocity_ok = issues.positive("reference.velocity", r.velocity);
        match (r.lattice_velocity, r.sound_speed) {
            (None, None) => issues.add(
                "reference.lattice_velocity",
                "the time step is not fixed: give either reference.lattice_velocity or reference.sound_speed",
            ),
            (Some(_), Some(_)) => issues.add(
                "reference.sound_speed",
                "the time step is fixed twice: give only one of reference.lattice_velocity and reference.sound_speed",
            ),
            (Some(u), None) => {
                if issues.positive("reference.lattice_velocity", u) && u * 3f64.sqrt() >= 1.0 {
                    issues.add(
                        "reference.lattice_velocity",
                        format!(
                            "must be below the lattice speed of sound 0.5774 (got {u}): the lattice cannot carry supersonic flow"
                        ),
                    );
                }
            }
            (None, Some(c)) => {
                if issues.positive("reference.sound_speed", c) && velocity_ok && r.velocity >= c {
                    issues.add(
                        "reference.sound_speed",
                        format!(
                            "must exceed reference.velocity ({} m/s): Mach {:.3} cannot be carried by the lattice",
                            r.velocity,
                            r.velocity / c
                        ),
                    );
                }
            }
        }
    }

    fn check_fluid(&self, issues: &mut Issues) {
        let f = &self.fluid;
        issues.positive("fluid.density", f.density);
        issues.positive("fluid.viscosity", f.viscosity);
        issues.positive("fluid.bulk_viscosity_ratio", f.bulk_viscosity_ratio);
    }

    /// Returns true when the domain box is usable for further checks.
    fn check_domain(&self, issues: &mut Issues) -> bool {
        let d = &self.domain;
        let mut ok = issues.finite3("domain.min", &d.min);
        ok &= issues.finite3("domain.max", &d.max);
        ok &= issues.positive("domain.dx0", d.dx0);
        if !ok {
            return false;
        }
        for (a, name) in ["x", "y", "z"].iter().enumerate() {
            let extent = d.max[a] - d.min[a];
            if extent <= 0.0 {
                issues.add(
                    "domain.max",
                    format!(
                        "must be larger than domain.min along {name} (min {}, max {})",
                        d.min[a], d.max[a]
                    ),
                );
                ok = false;
                continue;
            }
            let cells = extent / d.dx0;
            let whole = cells.round();
            if (cells - whole).abs() > 1e-6 || whole < 1.0 {
                issues.add(
                    "domain.dx0",
                    format!(
                        "the box is {cells:.6} cells wide along {name}; (max - min) / dx0 must be a whole number"
                    ),
                );
                ok = false;
            } else if !(whole as u64).is_multiple_of(PATCH_N as u64) {
                issues.add(
                    "domain.dx0",
                    format!(
                        "the box is {whole} cells wide along {name}, which is not a multiple of the patch size {PATCH_N}"
                    ),
                );
                ok = false;
            }
        }
        ok
    }

    fn check_boundary(&self, issues: &mut Issues, domain_ok: bool) {
        for face in Face::ALL {
            let key = format!("boundary.{}", face.key());
            let axis = face.axis();
            let axis_name = ["x", "y", "z"][axis];
            let bc = self.face(face);
            let axis_periodic = self.domain.periodic[axis];
            let is_periodic = matches!(bc, BoundaryCondition::Periodic {});
            if is_periodic && !axis_periodic {
                issues.add(
                    format!("{key}.type"),
                    format!("`periodic` needs domain.periodic to be true for the {axis_name} axis"),
                );
            }
            if !is_periodic && axis_periodic {
                issues.add(
                    format!("{key}.type"),
                    format!(
                        "the {axis_name} axis is periodic (domain.periodic), so this face must be `periodic`, not `{}`",
                        bc.type_name()
                    ),
                );
            }
            match &bc {
                BoundaryCondition::Wall { velocity } => {
                    if issues.finite3(&format!("{key}.velocity"), velocity) && velocity[axis] != 0.0
                    {
                        issues.add(
                            format!("{key}.velocity"),
                            format!(
                                "a wall moves in its own plane only: the {axis_name} component must be 0 (got {})",
                                velocity[axis]
                            ),
                        );
                    }
                }
                BoundaryCondition::VelocityInlet {
                    velocity,
                    pressure_gradient,
                    ..
                } => {
                    issues.finite3(&format!("{key}.velocity"), velocity);
                    issues.finite(&format!("{key}.pressure_gradient"), *pressure_gradient);
                }
                BoundaryCondition::PressureOutlet {
                    pressure,
                    velocity_gradient,
                    ..
                } => {
                    issues.finite(&format!("{key}.pressure"), *pressure);
                    issues.finite3(&format!("{key}.velocity_gradient"), velocity_gradient);
                }
                BoundaryCondition::Outflow {
                    pressure_gradient,
                    velocity_gradient,
                    ..
                } => {
                    issues.finite(&format!("{key}.pressure_gradient"), *pressure_gradient);
                    issues.finite3(&format!("{key}.velocity_gradient"), velocity_gradient);
                }
                BoundaryCondition::FarField {
                    velocity, pressure, ..
                } => {
                    issues.finite3(&format!("{key}.velocity"), velocity);
                    issues.finite(&format!("{key}.pressure"), *pressure);
                }
                BoundaryCondition::Periodic {} | BoundaryCondition::Symmetry {} => {}
            }
            if let Some(layer) = bc.layer() {
                self.check_layer(issues, &format!("{key}.layer"), face, layer, domain_ok);
            }
        }
        if domain_ok {
            self.check_layer_overlap(issues);
        }
    }

    /// Where layers overlap their damping rates add up (`docs/spec/boundary.md`,
    /// section 8), and the sum must not exceed 1 either. Layers of different axes
    /// overlap along the edges and in the corners of the domain; the two layers of one
    /// axis overlap when together they are thicker than the domain.
    fn check_layer_overlap(&self, issues: &mut Issues) {
        let dx0 = self.domain.dx0;
        // The layers that meet in the worst cell: (face, largest rate on level 0).
        let mut meeting: Vec<(Face, f64)> = Vec::new();
        for axis in 0..3 {
            let extent = self.domain.max[axis] - self.domain.min[axis];
            let mut of_axis: Vec<(Face, f64, f64)> = Vec::new();
            for face in Face::ALL.into_iter().filter(|face| face.axis() == axis) {
                let bc = self.face(face);
                let Some(layer) = bc.layer() else { continue };
                let sigma = layer.sigma_max(dx0);
                if !(layer.thickness > 0.0 && sigma > 0.0 && sigma <= 1.0) {
                    // Reported with the layer itself.
                    return;
                }
                of_axis.push((face, sigma, layer.thickness));
            }
            let both = of_axis.len() == 2 && of_axis[0].2 + of_axis[1].2 > extent;
            let matched = of_axis.iter().find(|(face, _, _)| {
                self.face(*face)
                    .layer()
                    .is_some_and(|layer| layer.kind == LayerKind::Pml)
            });
            if let (true, Some((face, _, _))) = (both, matched) {
                // The integrals of a matched layer belong to the face of their axis.
                issues.add(
                    format!("boundary.{}.layer.thickness", face.key()),
                    format!(
                        "the matched layer of {} overlaps the layer of the opposite face, which a matched layer must not (docs/spec/boundary.md 8.1); make the layers thinner than the domain together",
                        face.key()
                    ),
                );
                return;
            }
            if both {
                meeting.extend(of_axis.iter().map(|(face, sigma, _)| (*face, *sigma)));
            } else if let Some((face, sigma, _)) =
                of_axis.into_iter().rev().max_by(|a, b| a.1.total_cmp(&b.1))
            {
                meeting.push((face, sigma));
            }
        }
        let sum: f64 = meeting.iter().map(|(_, sigma)| sigma).sum();
        if meeting.len() < 2 || sum <= 1.0 {
            return;
        }
        // The first of the strongest layers: `max_by` returns the last of equal elements.
        let strongest = meeting
            .iter()
            .rev()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(meeting[0].0, |(face, _)| *face);
        let faces: Vec<&str> = meeting.iter().map(|(face, _)| face.key()).collect();
        let rates: Vec<String> = meeting
            .iter()
            .map(|(_, sigma)| format!("{sigma:.4}"))
            .collect();
        issues.add(
            format!("boundary.{}.layer.thickness", strongest.key()),
            format!(
                "the layers of {} overlap, and where they do their damping rates per step add up: {} = {sum:.4}, which must not exceed 1; make the layers thicker or lower their attenuation",
                faces.join(", "),
                rates.join(" + ")
            ),
        );
    }

    /// The checks on the absorbing layer of `face`; `key` is the path of its table.
    fn check_layer(
        &self,
        issues: &mut Issues,
        key: &str,
        face: Face,
        layer: &LayerConfig,
        domain_ok: bool,
    ) {
        let axis = face.axis();
        let axis_name = ["x", "y", "z"][axis];
        let extent = self.domain.max[axis] - self.domain.min[axis];
        let fits = |issues: &mut Issues, key: String, thickness: f64| {
            if domain_ok && thickness > extent {
                issues.add(
                    key,
                    format!(
                        "must not exceed the size of the domain along {axis_name}, {extent} m (got {thickness})"
                    ),
                );
            }
        };
        let thickness_ok = issues.positive(&format!("{key}.thickness"), layer.thickness);
        if thickness_ok {
            fits(issues, format!("{key}.thickness"), layer.thickness);
        }
        let attenuation_ok = issues.positive(&format!("{key}.attenuation"), layer.attenuation);
        if thickness_ok && attenuation_ok && domain_ok && layer.kind == LayerKind::Pml {
            // Level 0 has the largest cells and so the largest rate.
            let sigma = layer.sigma_max(self.domain.dx0);
            let limit = LayerConfig::PML_SIGMA_LIMIT;
            if sigma > limit {
                issues.add(
                    format!("{key}.thickness"),
                    format!(
                        "the matched layer is too thin for its attenuation: the damping rate per step at the face, attenuation * domain.dx0 / thickness = {sigma:.4}, must not exceed {limit}; make the layer at least {} m thick",
                        layer.attenuation * self.domain.dx0 / limit
                    ),
                );
            }
        } else if thickness_ok && attenuation_ok && domain_ok {
            // Level 0 has the largest cells and so the largest rate.
            let sigma = layer.sigma_max(self.domain.dx0);
            if sigma > 1.0 {
                issues.add(
                    format!("{key}.thickness"),
                    format!(
                        "the layer is too thin for its attenuation: the damping rate per step at the face, attenuation * domain.dx0 / thickness = {sigma:.4}, must not exceed 1; make the layer at least {} m thick",
                        layer.attenuation * self.domain.dx0
                    ),
                );
            }
        }
        match (layer.viscosity_thickness, layer.viscosity_added) {
            (Some(thickness), Some(added)) => {
                if issues.positive(&format!("{key}.viscosity_thickness"), thickness) {
                    fits(issues, format!("{key}.viscosity_thickness"), thickness);
                }
                if !(added.is_finite() && added >= 0.0) {
                    issues.add(
                        format!("{key}.viscosity_added"),
                        format!("must be zero or a positive number (got {added})"),
                    );
                }
            }
            (Some(_), None) => issues.add(
                format!("{key}.viscosity_added"),
                "required together with viscosity_thickness: the viscosity added at the face, in lattice units",
            ),
            (None, Some(_)) => issues.add(
                format!("{key}.viscosity_thickness"),
                "required together with viscosity_added: the thickness in m of the zone with raised viscosity",
            ),
            (None, None) => {}
        }
    }

    /// The checks on `[frame]` or `[initial.frame]`; `key` is the path of the table and
    /// `turns` says that the angular velocity is not zero at some time.
    fn check_frame(issues: &mut Issues, key: &str, frame: &FrameConfig, turns: bool) {
        issues.finite3(&format!("{key}.free_stream"), &frame.free_stream);
        issues.finite3(&format!("{key}.origin"), &frame.origin);
        issues.finite(&format!("{key}.omega"), frame.omega);
        match &frame.axis {
            Some(axis) => {
                if issues.finite3(&format!("{key}.axis"), axis) && axis.iter().all(|v| *v == 0.0) {
                    issues.add(format!("{key}.axis"), "must not be the zero vector");
                }
            }
            None if turns => issues.add(
                format!("{key}.axis"),
                format!(
                    "required because the frame turns ({key}.omega is not zero or has a schedule): the direction of the rotation axis"
                ),
            ),
            None => {}
        }
    }

    fn check_rotating_wall(&self, issues: &mut Issues) {
        let mut walls = BTreeSet::new();
        for (i, w) in self.rotating_wall.iter().enumerate() {
            let key = format!("rotating_wall[{i}]");
            let axis_ok = issues.finite3(&format!("{key}.axis"), &w.axis);
            if axis_ok && w.axis.iter().all(|v| *v == 0.0) {
                issues.add(format!("{key}.axis"), "must not be the zero vector");
            }
            issues.finite3(&format!("{key}.origin"), &w.origin);
            issues.finite(&format!("{key}.omega"), w.omega);
            match (&w.face, &w.geometry) {
                (Some(_), Some(_)) => issues.add(
                    format!("{key}.geometry"),
                    "give only one of face and geometry: one entry turns one wall",
                ),
                (None, None) => issues.add(
                    format!("{key}.face"),
                    "say which wall turns: give either face (a domain face of type `wall`) or geometry (the name of a [[geometry]])",
                ),
                (Some(face), None) => {
                    let bc = self.face(*face);
                    if !matches!(bc, BoundaryCondition::Wall { .. }) {
                        issues.add(
                            format!("{key}.face"),
                            format!(
                                "boundary.{} is `{}`, not a wall",
                                face.key(),
                                bc.type_name()
                            ),
                        );
                    }
                    let normal = face.axis();
                    let length = w.axis.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let in_plane = (0..3)
                        .filter(|a| *a != normal)
                        .any(|a| w.axis[a].abs() > 1e-9 * length);
                    if axis_ok && length > 0.0 && in_plane {
                        issues.add(
                            format!("{key}.axis"),
                            format!(
                                "must be normal to the face (along {}): a wall moves in its own plane only (got {:?})",
                                ["x", "y", "z"][normal],
                                w.axis
                            ),
                        );
                    }
                }
                (None, Some(name)) => {
                    if !self.geometry.iter().any(|g| g.label() == *name) {
                        let names: Vec<String> = self
                            .geometry
                            .iter()
                            .map(|g| format!("`{}`", g.label()))
                            .collect();
                        let known = if names.is_empty() {
                            "the configuration has no [[geometry]]".to_string()
                        } else {
                            format!("the geometries are {}", names.join(", "))
                        };
                        issues.add(
                            format!("{key}.geometry"),
                            format!("there is no [[geometry]] named `{name}`; {known}"),
                        );
                    }
                }
            }
            let one_wall = w.face.is_some() != w.geometry.is_some();
            if one_wall && !walls.insert(w.label()) {
                let target = if w.face.is_some() { "face" } else { "geometry" };
                issues.add(
                    format!("{key}.{target}"),
                    format!("{} has more than one [[rotating_wall]]", w.label()),
                );
            }
        }
    }

    fn check_schedule(&self, issues: &mut Issues) {
        if self.schedule.is_empty() {
            return;
        }
        let tree = self.to_value().ok();
        let mut seen = BTreeSet::new();
        for (i, entry) in self.schedule.iter().enumerate() {
            let key = format!("schedule[{i}]");
            if !(entry.start.is_finite() && entry.start >= 0.0) {
                issues.add(
                    format!("{key}.start"),
                    format!("must be zero or a positive time in s (got {})", entry.start),
                );
            }
            if let Some(duration) = entry.duration
                && !(duration.is_finite() && duration >= 0.0)
            {
                issues.add(
                    format!("{key}.duration"),
                    format!("must be zero (a jump) or a positive time in s (got {duration})"),
                );
            }
            let value_ok = entry.value.components().iter().all(|v| v.is_finite());
            if !value_ok {
                issues.add(
                    format!("{key}.value"),
                    format!("must be finite (got {:?})", entry.value.components()),
                );
            }
            let current = match &tree {
                Some(tree) => super::runtime::commanded_value_in(tree, &entry.key),
                None => continue,
            };
            match current {
                Err(reason) => issues.add(format!("{key}.key"), reason),
                Ok(current) => {
                    let (want, got) = (current.components().len(), entry.value.components().len());
                    if want != got {
                        let form = |n: usize| {
                            if n == 3 {
                                "three numbers"
                            } else {
                                "one number"
                            }
                        };
                        issues.add(
                            format!("{key}.value"),
                            format!(
                                "`{}` takes {}, like the key itself (got {})",
                                entry.key,
                                form(want),
                                form(got)
                            ),
                        );
                    } else if value_ok && let Some(reason) = self.wall_normal_motion(entry) {
                        issues.add(format!("{key}.value"), reason);
                    }
                    if !seen.insert((entry.key.clone(), entry.start.to_bits())) {
                        issues.add(
                            format!("{key}.start"),
                            format!(
                                "`{}` already has a schedule entry that starts at {} s",
                                entry.key, entry.start
                            ),
                        );
                    }
                }
            }
        }
    }

    /// The reason a scheduled wall velocity is refused: a wall moves in its own plane.
    fn wall_normal_motion(&self, entry: &ScheduleConfig) -> Option<String> {
        let ScheduleValue::Vector(velocity) = entry.value else {
            return None;
        };
        let face = Face::ALL
            .into_iter()
            .find(|f| entry.key == format!("boundary.{}.velocity", f.key()))?;
        if !matches!(self.face(face), BoundaryCondition::Wall { .. }) {
            return None;
        }
        let axis = face.axis();
        (velocity[axis] != 0.0).then(|| {
            format!(
                "a wall moves in its own plane only: the {} component must be 0 (got {})",
                ["x", "y", "z"][axis],
                velocity[axis]
            )
        })
    }

    fn check_initial(&self, issues: &mut Issues) {
        let Some(initial) = &self.initial else {
            return;
        };
        if initial.file.trim().is_empty() {
            issues.add("initial.file", "must not be empty");
        } else if !matches!(
            file_extension(&initial.file).as_deref(),
            Some("vtu" | "vtk" | "csv" | "txt" | "dat")
        ) {
            issues.add(
                "initial.file",
                format!(
                    "must be a .vtu or .vtk file or a table (.csv, .txt, .dat) (got `{}`)",
                    initial.file
                ),
            );
        }
        issues.positive("initial.scale", initial.scale);
        issues.finite3("initial.rotate", &initial.rotate);
        issues.finite3("initial.translate", &initial.translate);

        let columns = &initial.columns;
        let names_ok = |names: &ColumnNames| names.names().iter().all(|n| !n.trim().is_empty());
        if !matches!(columns.velocity.names().len(), 1 | 3) || !names_ok(&columns.velocity) {
            issues.add(
                "initial.columns.velocity",
                format!(
                    "must be the name of one three-component column or three names of scalar columns (got {:?})",
                    columns.velocity.names()
                ),
            );
        }
        if !matches!(columns.coordinates.names().len(), 2 | 3) || !names_ok(&columns.coordinates) {
            issues.add(
                "initial.columns.coordinates",
                format!(
                    "must be three column names, or two for a planar table (got {:?})",
                    columns.coordinates.names()
                ),
            );
        }
        for (name, column) in [
            ("pressure", &columns.pressure),
            ("density", &columns.density),
            ("temperature", &columns.temperature),
            ("eddy_viscosity", &columns.eddy_viscosity),
            ("mask", &columns.mask),
        ] {
            if let Some(column) = column
                && column.trim().is_empty()
            {
                issues.add(
                    format!("initial.columns.{name}"),
                    "must not be empty: leave the key out if the file has no such column",
                );
            }
        }
        issues.finite("initial.columns.mask_value", columns.mask_value);

        let source = &initial.source;
        issues.positive("initial.source.length_unit", source.length_unit);
        issues.positive("initial.source.velocity_unit", source.velocity_unit);
        issues.positive("initial.source.pressure_unit", source.pressure_unit);
        if let Some(velocity) = source.velocity {
            issues.positive("initial.source.velocity", velocity);
        }
        issues.finite("initial.source.pressure", source.pressure);
        if let Some(density) = source.density {
            issues.positive("initial.source.density", density);
        }

        Self::check_frame(
            issues,
            "initial.frame",
            &initial.frame,
            initial.frame.omega != 0.0,
        );

        let interpolation = &initial.interpolation;
        if interpolation.neighbors == 0 {
            issues.add(
                "initial.interpolation.neighbors",
                "must be at least 1: the number of source points used at one cell centre",
            );
        }
        if interpolation.average_min_points == 0 {
            issues.add(
                "initial.interpolation.average_min_points",
                "must be at least 1",
            );
        }
        issues.positive(
            "initial.interpolation.cover_factor",
            interpolation.cover_factor,
        );
        if let Some(distance) = interpolation.cover_distance {
            issues.positive("initial.interpolation.cover_distance", distance);
        }
        if let Some(width) = interpolation.blend_width {
            issues.positive("initial.interpolation.blend_width", width);
        }
    }

    fn check_geometry(&self, issues: &mut Issues) {
        let mut names = BTreeSet::new();
        for (i, g) in self.geometry.iter().enumerate() {
            let key = format!("geometry[{i}]");
            if g.file.trim().is_empty() {
                issues.add(format!("{key}.file"), "must not be empty");
            } else {
                let extension = Path::new(&g.file)
                    .extension()
                    .map(|e| e.to_string_lossy().to_ascii_lowercase());
                if !matches!(extension.as_deref(), Some("stl") | Some("obj")) {
                    issues.add(
                        format!("{key}.file"),
                        format!("must be an .stl or .obj file (got `{}`)", g.file),
                    );
                }
            }
            if let Some(name) = &g.name
                && name.trim().is_empty()
            {
                issues.add(format!("{key}.name"), "must not be empty");
            }
            if !names.insert(g.label()) {
                issues.add(
                    format!("{key}.name"),
                    format!("the name `{}` is used by more than one geometry", g.label()),
                );
            }
            issues.positive(&format!("{key}.scale"), g.scale);
            issues.finite3(&format!("{key}.rotate"), &g.rotate);
            issues.finite3(&format!("{key}.translate"), &g.translate);
        }
    }

    fn check_amr(&self, issues: &mut Issues) {
        let amr = &self.amr;
        if amr.max_level.is_some() && amr.min_dx.is_some() {
            issues.add(
                "amr.min_dx",
                "give only one of amr.max_level and amr.min_dx",
            );
        }
        if let Some(level) = amr.max_level
            && level > MAX_LEVEL
        {
            issues.add(
                "amr.max_level",
                format!("must be at most {MAX_LEVEL} (got {level})"),
            );
        }
        if let Some(min_dx) = amr.min_dx
            && issues.positive("amr.min_dx", min_dx)
            && self.domain.dx0.is_finite()
            && self.domain.dx0 > 0.0
        {
            if min_dx > self.domain.dx0 * (1.0 + 1e-9) {
                issues.add(
                    "amr.min_dx",
                    format!(
                        "must not exceed domain.dx0 = {} (got {min_dx})",
                        self.domain.dx0
                    ),
                );
            } else if (self.domain.dx0 / min_dx).log2() > f64::from(MAX_LEVEL) + 1e-9 {
                issues.add(
                    "amr.min_dx",
                    format!(
                        "asks for more than {MAX_LEVEL} levels below domain.dx0 = {} (got {min_dx})",
                        self.domain.dx0
                    ),
                );
            }
        }
        if let Some(cells) = amr.max_cells {
            if cells < lbm_core::PATCH_CELLS as u64 {
                issues.add(
                    "amr.max_cells",
                    format!("must allow at least one patch of 64 cells (got {cells})"),
                );
            }
            issues.count("amr.max_cells", cells);
        }
        if let Some(gb) = amr.memory_gb {
            issues.positive("amr.memory_gb", gb);
        }
        if !(amr.quality.is_finite() && (0.0..=1.0).contains(&amr.quality)) {
            issues.add(
                "amr.quality",
                format!(
                    "must be between 0 (speed) and 1 (quality) (got {})",
                    amr.quality
                ),
            );
        }
        if amr.buffer_width > 64 {
            issues.add(
                "amr.buffer_width",
                format!("must be at most 64 patches (got {})", amr.buffer_width),
            );
        }
        for (level, interval) in amr.regrid_interval.iter().enumerate() {
            issues.count(&format!("amr.regrid_interval[{level}]"), *interval);
        }
        for (name, weight) in [
            ("vorticity", amr.sensors.vorticity),
            ("pressure_gradient", amr.sensors.pressure_gradient),
            ("temperature_gradient", amr.sensors.temperature_gradient),
            ("wall_distance", amr.sensors.wall_distance),
        ] {
            if !(weight.is_finite() && weight >= 0.0) {
                issues.add(
                    format!("amr.sensors.{name}"),
                    format!("must be zero or a positive number (got {weight})"),
                );
            }
        }
    }

    fn check_collision(&self, issues: &mut Issues) {
        let c = &self.collision;
        if !(c.sigma.is_finite() && (0.0..=1.0).contains(&c.sigma)) {
            issues.add(
                "collision.sigma",
                format!("must be between 0 and 1 (got {})", c.sigma),
            );
        }
        if !(c.wale_constant.is_finite() && c.wale_constant >= 0.0) {
            issues.add(
                "collision.wale_constant",
                format!(
                    "must be zero (model off) or a positive number (got {})",
                    c.wale_constant
                ),
            );
        }
    }

    fn check_storage(&self, issues: &mut Issues) {
        let s = &self.storage;
        match (s.format, s.frac_bits) {
            (StorageFormat::Fx64, None) => issues.add(
                "storage.frac_bits",
                "required when storage.format is \"fx64\": the number of fractional bits, 1 to 62",
            ),
            (_, Some(bits)) if !(1..=62).contains(&bits) => issues.add(
                "storage.frac_bits",
                format!("must be between 1 and 62 (got {bits})"),
            ),
            _ => {}
        }
    }

    fn check_rotating(&self, issues: &mut Issues) {
        let mut names = BTreeSet::new();
        for (i, r) in self.rotating.iter().enumerate() {
            let key = format!("rotating[{i}]");
            if r.name.trim().is_empty() {
                issues.add(format!("{key}.name"), "must not be empty");
            } else if !names.insert(r.name.as_str()) {
                issues.add(
                    format!("{key}.name"),
                    format!(
                        "the name `{}` is used by more than one rotating region",
                        r.name
                    ),
                );
            }
            if issues.finite3(&format!("{key}.axis"), &r.axis) && r.axis.iter().all(|v| *v == 0.0) {
                issues.add(format!("{key}.axis"), "must not be the zero vector");
            }
            issues.finite3(&format!("{key}.origin"), &r.origin);
            issues.finite(&format!("{key}.omega"), r.omega);
            match &r.shape {
                RegionShape::Cylinder {
                    radius,
                    axial_min,
                    axial_max,
                } => {
                    issues.positive(&format!("{key}.shape.radius"), *radius);
                    let ends_ok = issues.finite(&format!("{key}.shape.axial_min"), *axial_min)
                        & issues.finite(&format!("{key}.shape.axial_max"), *axial_max);
                    if ends_ok && axial_min >= axial_max {
                        issues.add(
                            format!("{key}.shape.axial_max"),
                            format!(
                                "must be larger than axial_min (min {axial_min}, max {axial_max})"
                            ),
                        );
                    }
                }
                RegionShape::Sphere { radius } => {
                    issues.positive(&format!("{key}.shape.radius"), *radius);
                }
            }
        }
    }

    fn check_output(&self, issues: &mut Issues, domain_ok: bool) {
        let vtk = &self.output.vtk;
        issues.count("output.vtk.interval", vtk.interval);
        let mut seen = BTreeSet::new();
        for field in &vtk.fields {
            if !seen.insert(*field) {
                issues.add(
                    "output.vtk.fields",
                    format!("`{}` is listed more than once", field.name()),
                );
            }
        }

        let forces = &self.output.forces;
        issues.count("output.forces.interval", forces.interval);
        if forces.moment_point.iter().any(|v| !v.is_finite()) {
            issues.add("output.forces.moment_point", "must be finite");
        }
        if let Some(a) = forces.reference_area {
            issues.positive("output.forces.reference_area", a);
        }

        let surface = &self.output.surface;
        issues.count("output.surface.interval", surface.interval);
        let mut seen = BTreeSet::new();
        for field in &surface.fields {
            if !seen.insert(*field) {
                issues.add(
                    "output.surface.fields",
                    format!("`{}` is listed more than once", field.name()),
                );
            }
        }

        let mut names = BTreeSet::new();
        for (i, s) in self.output.slice.iter().enumerate() {
            let key = format!("output.slice[{i}]");
            self.check_one_slice(issues, &key, s, domain_ok);
            if is_file_safe(&s.name) && !names.insert(s.name.as_str()) {
                issues.add(
                    format!("{key}.name"),
                    format!("the name `{}` is used by more than one slice", s.name),
                );
            }
        }

        let mut names = BTreeSet::new();
        for (i, d) in self.output.slice_data.iter().enumerate() {
            let key = format!("output.slice_data[{i}]");
            self.check_one_slice_data(issues, &key, d, domain_ok);
            if is_file_safe(&d.name) && !names.insert(d.name.as_str()) {
                issues.add(
                    format!("{key}.name"),
                    format!("the name `{}` is used by more than one slice data file", d.name),
                );
            }
        }

        issues.count("checkpoint.interval", self.checkpoint.interval);
        if self.checkpoint.keep == 0 {
            issues.add(
                "checkpoint.keep",
                "must be at least 1: the newest checkpoint is always kept",
            );
        }
    }

    /// The checks on one slice; `key` is the path of its table.
    fn check_one_slice(&self, issues: &mut Issues, key: &str, s: &SliceConfig, domain_ok: bool) {
        if !is_file_safe(&s.name) {
            issues.add(format!("{key}.name"), FILE_SAFE_RULE);
        }
        if s.field.is_vector() {
            let n = s.field.name();
            issues.add(
                format!("{key}.field"),
                format!(
                    "`{n}` is a vector; a slice needs a scalar such as {n}_x, {n}_y, {n}_z or {n}_magnitude"
                ),
            );
        }
        let axis = s.plane.index();
        if issues.finite(&format!("{key}.position"), s.position)
            && domain_ok
            && !(self.domain.min[axis]..=self.domain.max[axis]).contains(&s.position)
        {
            issues.add(
                format!("{key}.position"),
                format!(
                    "{} is outside the domain, which spans {} to {} along {}",
                    s.position,
                    self.domain.min[axis],
                    self.domain.max[axis],
                    s.plane.name()
                ),
            );
        }
        if let ColorRange::Fixed { min, max } = s.range
            && !(min.is_finite() && max.is_finite() && min < max)
        {
            issues.add(
                format!("{key}.range"),
                format!("must be \"auto\" or [min, max] with min < max (got [{min}, {max}])"),
            );
        }
        issues.count(&format!("{key}.interval"), s.interval);
        if let Some(size) = s.pixel_size {
            issues.positive(&format!("{key}.pixel_size"), size);
        }
        if !(1..=64).contains(&s.scale) {
            issues.add(
                format!("{key}.scale"),
                format!("must be between 1 and 64 (got {})", s.scale),
            );
        }
        if let Some(w) = s.window
            && !(w.iter().all(|v| v.is_finite()) && w[0] < w[1] && w[2] < w[3])
        {
            issues.add(
                format!("{key}.window"),
                format!(
                    "must be [u_min, u_max, v_min, v_max] with u_min < u_max and v_min < v_max (got {w:?})"
                ),
            );
        }
        if s.wireframe && s.grid {
            issues.add(
                format!("{key}.grid"),
                "wireframe and grid are two ways to draw the cells: choose one",
            );
        }
    }

    /// The checks on one slice data file; `key` is the path of its table.
    fn check_one_slice_data(&self, issues: &mut Issues, key: &str, d: &SliceDataConfig, domain_ok: bool) {
        if !is_file_safe(&d.name) {
            issues.add(format!("{key}.name"), FILE_SAFE_RULE);
        }
        if d.fields.is_empty() {
            issues.add(format!("{key}.fields"), "needs at least one field");
        }
        let mut seen = BTreeSet::new();
        for field in &d.fields {
            if !seen.insert(*field) {
                issues.add(
                    format!("{key}.fields"),
                    format!("`{}` is listed more than once", field.name()),
                );
            }
        }
        let axis = d.plane.index();
        if issues.finite(&format!("{key}.position"), d.position)
            && domain_ok
            && !(self.domain.min[axis]..=self.domain.max[axis]).contains(&d.position)
        {
            issues.add(
                format!("{key}.position"),
                format!(
                    "{} is outside the domain, which spans {} to {} along {}",
                    d.position,
                    self.domain.min[axis],
                    self.domain.max[axis],
                    d.plane.name()
                ),
            );
        }
        issues.count(&format!("{key}.interval"), d.interval);
        if let Some(size) = d.pixel_size {
            issues.positive(&format!("{key}.pixel_size"), size);
        }
        if let Some(w) = d.window
            && !(w.iter().all(|v| v.is_finite()) && w[0] < w[1] && w[2] < w[3])
        {
            issues.add(
                format!("{key}.window"),
                format!(
                    "must be [u_min, u_max, v_min, v_max] with u_min < u_max and v_min < v_max (got {w:?})"
                ),
            );
        }
    }

    /// Checks a slice that is not part of the configuration, such as one requested
    /// over the control connection, against the same rules as `[[output.slice]]`.
    /// Keys in the error start with `slice.`.
    pub fn check_slice(&self, slice: &SliceConfig) -> Result<(), ConfigError> {
        let mut issues = Issues(Vec::new());
        self.check_one_slice(&mut issues, "slice", slice, true);
        if issues.0.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Invalid(issues.0))
        }
    }

    fn check_startup(&self, issues: &mut Issues) {
        // Zero is allowed: it means no ramp.
        if let Some(time) = self.startup.ramp_time
            && !(time.is_finite() && time >= 0.0)
        {
            issues.add(
                "startup.ramp_time",
                format!("must be zero or a positive number (got {time})"),
            );
        }
    }

    fn check_run(&self, issues: &mut Issues) {
        if let Some(steps) = self.run.max_steps {
            issues.count("run.max_steps", steps);
        }
        if let Some(time) = self.run.max_time {
            issues.positive("run.max_time", time);
        }
        if let Some(hours) = self.run.max_wall_hours {
            issues.positive("run.max_wall_hours", hours);
        }
        if let Some(tolerance) = self.run.steady_tolerance {
            issues.positive("run.steady_tolerance", tolerance);
        }
    }

    fn check_devices(&self, issues: &mut Issues) {
        let d = &self.devices;
        if d.gpus.is_empty() {
            issues.add(
                "devices.gpus",
                "list at least one GPU: a run always uses the CPU threads and a GPU together",
            );
        }
        let mut seen = BTreeSet::new();
        for gpu in &d.gpus {
            if !seen.insert(*gpu) {
                issues.add(
                    "devices.gpus",
                    format!("GPU {gpu} is listed more than once"),
                );
            }
        }
        if d.cpu_nodes.len() > 64 {
            issues.add(
                "devices.cpu_nodes",
                format!("at most 64 nodes (got {})", d.cpu_nodes.len()),
            );
        }
        if let Some(n) = d.cpu_nodes.iter().find(|&&n| n >= 4096) {
            issues.add(
                "devices.cpu_nodes",
                format!("node {n} is beyond the NUMA nodes Linux numbers (below 4096)"),
            );
        }
        if d.cpu_threads > 1024 {
            issues.add(
                "devices.cpu_threads",
                format!(
                    "must be at most 1024, or 0 for every logical core (got {})",
                    d.cpu_threads
                ),
            );
        }
        // ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
        let m = &d.benchmark;
        for &v in &m.speeds {
            issues.positive("devices.benchmark.speeds", v);
        }
        for (key, v) in [
            ("devices.benchmark.to_buffer", m.to_buffer),
            ("devices.benchmark.from_buffer", m.from_buffer),
            ("devices.benchmark.to_buffer_one_step", m.to_buffer_one_step),
            ("devices.benchmark.from_buffer_one_step", m.from_buffer_one_step),
            ("devices.benchmark.beside_buffer", m.beside_buffer),
            ("devices.benchmark.beside_buffer_one_step", m.beside_buffer_one_step),
            ("devices.benchmark.fill_ghosts", m.fill_ghosts),
            ("devices.benchmark.restrict", m.restrict),
        ] {
            if let Some(v) = v {
                issues.positive(key, v);
            }
        }
        for (key, v) in [
            ("devices.benchmark.buffer_start", m.buffer_start),
            ("devices.benchmark.buffer_start_one_step", m.buffer_start_one_step),
        ] {
            if let Some(v) = v
                && !(v.is_finite() && v >= 0.0)
            {
                issues.add(key, format!("must be at least 0 milliseconds (got {v})"));
            }
        }
        if !m.enabled && m.speeds.is_empty() {
            issues.add(
                "devices.benchmark.speeds",
                "give the speed of every device (million cell updates per second: the GPUs of devices.gpus, then the CPU), or set devices.benchmark.enabled = true to measure them when the run starts",
            );
        }
        // ==================== start benchmark: end
        let b = &d.balance;
        if b.window == 0 {
            issues.add(
                "devices.balance.window",
                "must be at least 1 step: step times are measured over this many steps",
            );
        }
        if !(b.tolerance.is_finite() && b.tolerance >= 0.0) {
            issues.add(
                "devices.balance.tolerance",
                format!(
                    "must be zero or a positive fraction such as 0.1 (got {})",
                    b.tolerance
                ),
            );
        }
        if b.max_patches == 0 {
            issues.add(
                "devices.balance.max_patches",
                "must be at least 1; set devices.balance.enabled = false to stop patches from moving",
            );
        }
        issues.count("devices.balance.max_patches", b.max_patches);
        if let Some(gb) = b.gpu_memory_gb {
            issues.positive("devices.balance.gpu_memory_gb", gb);
        }
        if let Some(gb) = b.host_memory_gb {
            issues.positive("devices.balance.host_memory_gb", gb);
        }
    }
}
