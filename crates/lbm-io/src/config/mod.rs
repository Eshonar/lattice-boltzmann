//! Run configuration: a typed TOML schema with defaults and validation.
//!
//! [`Config::load`] reads a file, fills in defaults and validates it; every error names
//! the offending key. Keys that may change while a run is in progress are listed in
//! [`RUNTIME_KEYS`]; [`Config::apply_file_changes`] sorts the differences between two
//! versions of a file into changes that were applied and changes to fixed keys that were
//! ignored, so the solver can log both.

mod runtime;
mod schema;
mod units;
mod validate;
// ==================== compressible: begin (docs/spec/compressible.md 16)
mod compressible;
pub use compressible::{
    CompAmrConfig, CompArithmetic, CompUnits, CompressibleConfig, EnergyVariable, POOL_BYTES_PER_CELL, POOL_SA_BYTES_PER_CELL,
    POOL_SST_BYTES_PER_CELL, ViscosityLaw,
};
// ==================== compressible: end

use std::fmt;
use std::path::{Path, PathBuf};

use thiserror::Error;

pub use runtime::{
    COMMANDED_KEYS, Change, IgnoreReason, Ignored, KeyEntry, RUNTIME_KEYS, RuntimeDiff, RuntimeKey,
    SetError, is_commanded_key, is_runtime_key, json_to_toml, toml_to_json,
};
pub use schema::*;
pub use units::Units;

/// One problem with one key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyIssue {
    /// Dotted path of the key, for example `output.slice[0].position`.
    pub key: String,
    /// Why the value is not acceptable.
    pub reason: String,
}

impl fmt::Display for KeyIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}`: {}", self.key, self.reason)
    }
}

/// Why a configuration could not be used.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("cannot read {}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The text is not valid TOML.
    #[error("TOML syntax error at line {line}, column {column}: {message}")]
    Syntax {
        line: usize,
        column: usize,
        message: String,
    },
    /// A key is unknown, missing or has a value of the wrong type.
    #[error("{}", key_message(.key, *.line, .message))]
    Key {
        key: String,
        line: Option<usize>,
        message: String,
    },
    /// Values that parse but cannot be used; all problems of the file are listed.
    #[error("{}", issues_message(.0))]
    Invalid(Vec<KeyIssue>),
    #[error("cannot write the configuration as TOML: {0}")]
    Serialize(String),
}

fn key_message(key: &str, line: Option<usize>, message: &str) -> String {
    match line {
        Some(line) => format!("`{key}` (line {line}): {message}"),
        None => format!("`{key}`: {message}"),
    }
}

fn issues_message(issues: &[KeyIssue]) -> String {
    let list: Vec<String> = issues.iter().map(|i| i.to_string()).collect();
    list.join("; ")
}

impl ConfigError {
    /// The keys this error is about, with the reason for each. Empty for I/O and
    /// syntax errors.
    pub fn issues(&self) -> Vec<KeyIssue> {
        match self {
            ConfigError::Key { key, message, .. } => vec![KeyIssue {
                key: key.clone(),
                reason: message.clone(),
            }],
            ConfigError::Invalid(issues) => issues.clone(),
            _ => Vec::new(),
        }
    }
}

/// 1-based line and column of byte offset `index` in `text`.
fn line_column(text: &str, index: usize) -> (usize, usize) {
    let index = index.min(text.len());
    let before = &text.as_bytes()[..index];
    let line = before.iter().filter(|b| **b == b'\n').count() + 1;
    let line_start = before
        .iter()
        .rposition(|b| *b == b'\n')
        .map_or(0, |p| p + 1);
    let column = String::from_utf8_lossy(&before[line_start..])
        .chars()
        .count()
        + 1;
    (line, column)
}

/// Text between the first pair of backticks.
fn first_quoted(message: &str) -> Option<&str> {
    let start = message.find('`')? + 1;
    let len = message[start..].find('`')?;
    Some(&message[start..start + len])
}

/// `path.key`, unless `path` already ends in `key`: for an unknown key the path of the
/// error includes the key itself, for a missing one it stops at the table.
fn join_key(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else if path == key || path.ends_with(&format!(".{key}")) {
        path.to_string()
    } else {
        format!("{path}.{key}")
    }
}

/// Turns a serde error and the path where it happened into the offending key and a
/// message in configuration terms.
fn describe_key_error(path: &str, message: &str) -> (String, String) {
    let message = message.trim();
    if message.starts_with("unknown field")
        && let Some(field) = first_quoted(message)
    {
        let expected = message
            .split_once(", expected ")
            .map(|(_, list)| format!(" (expected {list})"))
            .unwrap_or_default();
        return (join_key(path, field), format!("unknown key{expected}"));
    }
    if message.starts_with("missing field")
        && let Some(field) = first_quoted(message)
    {
        return (join_key(path, field), "required key is missing".to_string());
    }
    if message.starts_with("unknown variant") {
        // The selector of a table chosen by `type` is the key `type` inside it.
        let key = if runtime::is_tagged_table(path) {
            join_key(path, "type")
        } else {
            path.to_string()
        };
        return (key, message.replacen("unknown variant", "unknown value", 1));
    }
    (path.to_string(), message.to_string())
}

impl Config {
    /// Parses, fills in defaults and validates a configuration.
    pub fn from_toml_str(text: &str) -> Result<Config, ConfigError> {
        // Some Windows editors put a byte-order mark in front of UTF-8 text.
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let deserializer = toml::Deserializer::parse(text).map_err(|e| {
            let (line, column) = line_column(text, e.span().map_or(0, |s| s.start));
            ConfigError::Syntax {
                line,
                column,
                message: e.message().to_string(),
            }
        })?;
        let mut config: Config = serde_path_to_error::deserialize(deserializer).map_err(|e| {
            let path = e.path().to_string();
            let path = if path == "." { String::new() } else { path };
            let inner = e.inner();
            let (key, message) = describe_key_error(&path, inner.message());
            ConfigError::Key {
                key,
                line: inner.span().map(|s| line_column(text, s.start).0),
                message,
            }
        })?;
        // ==================== compressible: begin (docs/spec/compressible.md 17.10)
        let written = toml::from_str::<toml::Table>(text).map(|doc| compressible::Written::of(&doc)).unwrap_or_default();
        compressible::resolve_defaults(&mut config, written);
        // ==================== compressible: end
        config.normalise();
        config.validate()?;
        Ok(config)
    }

    /// Reads and checks the configuration file at `path`.
    pub fn load(path: &Path) -> Result<Config, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text)
    }

    /// The configuration as TOML text with every default written out. Parsing the text
    /// gives back an equal configuration.
    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        toml::to_string(self).map_err(|e| ConfigError::Serialize(e.to_string()))
    }

    /// Builds a configuration from a TOML value tree (used after editing single keys).
    pub(crate) fn from_value(value: toml::Value) -> Result<Config, ConfigError> {
        // ==================== compressible: begin (docs/spec/compressible.md 17.10)
        let written = value.as_table().map(compressible::Written::of).unwrap_or_default();
        // ==================== compressible: end
        let mut config: Config = serde_path_to_error::deserialize(value).map_err(|e| {
            let path = e.path().to_string();
            let path = if path == "." { String::new() } else { path };
            let (key, message) = describe_key_error(&path, e.inner().message());
            ConfigError::Key {
                key,
                line: None,
                message,
            }
        })?;
        // ==================== compressible: begin (docs/spec/compressible.md 17.10)
        compressible::resolve_defaults(&mut config, written);
        // ==================== compressible: end
        config.normalise();
        config.validate()?;
        Ok(config)
    }

    /// The configuration as a TOML value tree.
    pub(crate) fn to_value(&self) -> Result<toml::Value, ConfigError> {
        toml::Value::try_from(self).map_err(|e| ConfigError::Serialize(e.to_string()))
    }

    /// Fills in the defaults that depend on other keys: the output directory and the
    /// faces of the domain that were not given.
    fn normalise(&mut self) {
        if self.case.output_dir.is_none() {
            self.case.output_dir = Some(format!("runs/{}", self.case.name));
        }
        for face in Face::ALL {
            if self.boundary.get(face).is_none() {
                let default = if self.domain.periodic[face.axis()] {
                    BoundaryCondition::Periodic {}
                } else {
                    BoundaryCondition::Wall { velocity: [0.0; 3] }
                };
                *self.boundary.get_mut(face) = Some(default);
            }
        }
    }

    /// Directory for everything the run writes.
    pub fn output_dir(&self) -> PathBuf {
        match &self.case.output_dir {
            Some(dir) => PathBuf::from(dir),
            None => Path::new("runs").join(&self.case.name),
        }
    }

    /// Boundary condition on `face`, with the default for faces that were not given.
    pub fn face(&self, face: Face) -> BoundaryCondition {
        match self.boundary.get(face) {
            Some(bc) => bc.clone(),
            None if self.domain.periodic[face.axis()] => BoundaryCondition::Periodic {},
            None => BoundaryCondition::Wall { velocity: [0.0; 3] },
        }
    }

    /// Number of level-0 cells along each axis.
    pub fn level0_cells(&self) -> [u64; 3] {
        let d = &self.domain;
        std::array::from_fn(|a| ((d.max[a] - d.min[a]) / d.dx0).round().max(0.0) as u64)
    }

    /// Finest level allowed, from `amr.max_level` or `amr.min_dx`.
    pub fn max_level(&self) -> u8 {
        if let Some(level) = self.amr.max_level {
            return level;
        }
        match self.amr.min_dx {
            Some(min_dx) if min_dx > 0.0 && min_dx.is_finite() => {
                // Largest l with dx0 / 2^l >= min_dx, allowing for rounding in the ratio.
                let levels = (self.domain.dx0 / min_dx).log2() + 1e-9;
                levels.floor().clamp(0.0, f64::from(validate::MAX_LEVEL)) as u8
            }
            _ => 0,
        }
    }

    /// Cell budget from `amr.max_cells` and `amr.memory_gb`, given what one cell costs
    /// in memory. `None` when neither key is set.
    pub fn cell_limit(&self, bytes_per_cell: u64) -> Option<u64> {
        let by_memory = self.amr.memory_gb.map(|gb| {
            let bytes = gb * (1u64 << 30) as f64;
            (bytes / bytes_per_cell.max(1) as f64).floor().max(0.0) as u64
        });
        match (self.amr.max_cells, by_memory) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Steps of level `level` between two regrids of that level; 0 means the level is
    /// never regridded.
    pub fn regrid_interval(&self, level: u8) -> u64 {
        let list = &self.amr.regrid_interval;
        match list.get(usize::from(level)) {
            Some(interval) => *interval,
            None => list.last().copied().unwrap_or(0),
        }
    }

    /// Conversion between physical and lattice units.
    pub fn units(&self) -> Units {
        Units::new(&self.reference, &self.fluid, self.domain.dx0)
    }
}

impl GeometryConfig {
    /// Name of the geometry: the `name` key, or the file name without its extension.
    pub fn label(&self) -> String {
        match &self.name {
            Some(name) => name.clone(),
            None => Path::new(&self.file)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| self.file.clone()),
        }
    }

    /// The file path, resolved against the directory of the configuration file.
    pub fn resolved_file(&self, config_dir: &Path) -> PathBuf {
        let file = Path::new(&self.file);
        if file.is_absolute() {
            file.to_path_buf()
        } else {
            config_dir.join(file)
        }
    }

    /// The transform as a 3x4 matrix `[A | t]`: a point `p` of the file is placed at
    /// `A p + t`.
    pub fn matrix(&self) -> [[f64; 4]; 3] {
        // R = Rz * Ry * Rx: the rotation about x is applied first.
        let r = rotation_xyz_degrees(self.rotate);
        std::array::from_fn(|i| {
            [
                r[i][0] * self.scale,
                r[i][1] * self.scale,
                r[i][2] * self.scale,
                self.translate[i],
            ]
        })
    }

    /// Position of the file's point `p` in the domain.
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let m = self.matrix();
        std::array::from_fn(|i| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_and_column_are_one_based() {
        let text = "a = 1\nbb = 2\n";
        assert_eq!(line_column(text, 0), (1, 1));
        assert_eq!(line_column(text, 4), (1, 5));
        assert_eq!(line_column(text, 6), (2, 1));
        assert_eq!(line_column(text, 9), (2, 4));
        assert_eq!(line_column(text, 999), (3, 1));
    }

    #[test]
    fn serde_messages_become_key_messages() {
        assert_eq!(
            describe_key_error(
                "amr.sensors",
                "unknown field `vorticty`, expected one of `a`, `b`"
            ),
            (
                "amr.sensors.vorticty".to_string(),
                "unknown key (expected one of `a`, `b`)".to_string()
            )
        );
        // The deserializer reports an unknown key with the key already in the path.
        assert_eq!(
            describe_key_error(
                "collision.sigmma",
                "unknown field `sigmma`, expected `sigma`"
            )
            .0,
            "collision.sigmma"
        );
        assert_eq!(
            describe_key_error("domain", "missing field `dx0`"),
            (
                "domain.dx0".to_string(),
                "required key is missing".to_string()
            )
        );
        assert_eq!(
            describe_key_error("boundary.xmin", "unknown variant `walll`, expected `wall`").0,
            "boundary.xmin.type"
        );
        assert_eq!(
            describe_key_error("storage.format", "unknown variant `fp32`, expected `fp64`").0,
            "storage.format"
        );
        assert_eq!(
            describe_key_error("", "missing field `case`").0,
            "case".to_string()
        );
    }

    #[test]
    fn geometry_transform_scales_then_rotates_then_translates() {
        let g = GeometryConfig {
            name: None,
            file: "parts/wing.stl".into(),
            scale: 2.0,
            rotate: [0.0, 0.0, 90.0],
            translate: [10.0, 0.0, 0.0],
            surface: SurfaceModel::NoSlip,
        };
        let p = g.apply([1.0, 0.0, 0.0]);
        let expect = [10.0, 2.0, 0.0];
        for a in 0..3 {
            assert!((p[a] - expect[a]).abs() < 1e-12, "{p:?}");
        }
        // x first, then z: the x axis rotation turns +y into +z, which z leaves alone.
        let g2 = GeometryConfig {
            rotate: [90.0, 0.0, 90.0],
            scale: 1.0,
            translate: [0.0; 3],
            ..g.clone()
        };
        let p = g2.apply([0.0, 1.0, 0.0]);
        let expect = [0.0, 0.0, 1.0];
        for a in 0..3 {
            assert!((p[a] - expect[a]).abs() < 1e-12, "{p:?}");
        }
        assert_eq!(g.label(), "wing");
        assert_eq!(
            g.resolved_file(Path::new("cases")),
            Path::new("cases").join("parts/wing.stl")
        );
    }
}
