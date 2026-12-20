//! Which keys may change while a run is in progress, and what becomes of an edited
//! configuration: the differences are sorted into runtime changes that are applied and
//! changes to fixed keys that are ignored.
//!
//! Keys are dotted paths into the TOML document; entries of an array of tables carry an
//! index: `output.vtk.interval`, `boundary.xmin.velocity`, `output.slice[0].position`.

use std::fmt;

use thiserror::Error;
use toml::Value;

use super::schema::{ScheduleConfig, ScheduleValue};
use super::{Config, ConfigError};

/// A key, or a family of keys, that may change during a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeKey {
    /// Dotted path. `*` stands for any one name and `[]` for any index.
    pub pattern: &'static str,
    /// What changing it does.
    pub help: &'static str,
}

const fn key(pattern: &'static str, help: &'static str) -> RuntimeKey {
    RuntimeKey { pattern, help }
}

/// Every key that may change while a run is in progress. All other keys are fixed: a
/// change to them is reported and takes effect only when the run is started again.
pub const RUNTIME_KEYS: &[RuntimeKey] = &[
    key(
        "run.stop",
        "true stops the run at the next step boundary, after a checkpoint",
    ),
    key("run.max_steps", "step count at which the run stops"),
    key("run.max_time", "simulated time in s at which the run stops"),
    key(
        "run.max_wall_hours",
        "wall-clock hours after which the run stops",
    ),
    key(
        "run.steady_tolerance",
        "change per convective time below which the flow counts as steady and the run stops",
    ),
    key(
        "startup.ramp_time",
        "time in s over which commanded velocities rise smoothly; applies to ramps that start afterwards",
    ),
    key("output.vtk.interval", "steps between VTK files, 0 for none"),
    key("output.vtk.fields", "fields written to VTK files"),
    key("output.vtk.compress", "zlib compression of VTK files"),
    key(
        "output.vtk.solid_cells",
        "write solid cells to VTK files too",
    ),
    key(
        "output.vtk.precision",
        "float32 or float64 arrays in VTK files, from the next file on",
    ),
    key(
        "output.surface.interval",
        "steps between wall surface files, 0 for none",
    ),
    key(
        "output.surface.fields",
        "fields written to wall surface files",
    ),
    key(
        "output.surface.compress",
        "zlib compression of wall surface files",
    ),
    key(
        "output.forces.interval",
        "steps between rows of the forces file, 0 for none",
    ),
    key(
        "output.forces.moment_point",
        "point the moment in the forces file is taken about",
    ),
    key(
        "output.forces.reference_area",
        "reference area of the force coefficients",
    ),
    key("output.slice", "the whole list of PNG slices"),
    key("output.slice[]", "one PNG slice"),
    key("output.slice[].*", "any key of one PNG slice"),
    key("output.slice_data", "the whole list of slice data files"),
    key("output.slice_data[]", "one slice data file"),
    key("output.slice_data[].*", "any key of one slice data file"),
    key(
        "checkpoint.interval",
        "steps between checkpoints, 0 for only at the end",
    ),
    key("checkpoint.keep", "number of checkpoints kept on disk"),
    key(
        "checkpoint.compress",
        "whether checkpoints of the multi-level compressible run are compressed",
    ),
    key("amr.max_cells", "cell budget, used from the next regrid"),
    key(
        "amr.memory_gb",
        "memory budget in GiB, used from the next regrid",
    ),
    key("amr.quality", "0 favours speed, 1 favours quality"),
    key(
        "amr.buffer_width",
        "margin around refined regions in patches",
    ),
    key(
        "amr.regrid_interval",
        "steps between regrids, one entry per level",
    ),
    key("amr.sensors.*", "weight of a refinement sensor"),
    key(
        "compressible.amr.flow_threshold",
        "velocity change between cells that refines, over the free stream's speed",
    ),
    key(
        "compressible.amr.density_threshold",
        "relative density change between cells that refines, 0 leaves it out",
    ),
    key(
        "compressible.amr.temperature_threshold",
        "relative temperature change between cells that refines, 0 leaves it out",
    ),
    key(
        "compressible.amr.acoustic_threshold",
        "amplitude of the pressure waves the grid follows, over the dynamic pressure, 0 for none",
    ),
    key(
        "compressible.amr.cells_per_wave",
        "cells per wavelength the grid keeps for those waves",
    ),
    key(
        "compressible.amr.merge_ratio",
        "merge threshold over refine threshold, below 0.5",
    ),
    key(
        "compressible.amr.flow_max_level",
        "finest level the thresholds refine to; finer ones are for the walls",
    ),
    key(
        "compressible.amr.threshold_distance",
        "distance from the walls (m) beyond which the flow's thresholds grow with it",
    ),
    key("collision.sigma", "blend factor of the stress, 0 to 1"),
    key(
        "collision.wale_constant",
        "WALE constant, 0 switches the subgrid model off",
    ),
    key(
        "fluid.viscosity",
        "kinematic shear viscosity of the fluid in m^2/s",
    ),
    key(
        "fluid.bulk_viscosity_ratio",
        "bulk over shear viscosity of the fluid",
    ),
    key(
        "boundary.*.velocity",
        "velocity of a wall, an inlet or the far field in m/s",
    ),
    key(
        "boundary.*.pressure",
        "pressure of an outlet or the far field in Pa",
    ),
    key(
        "boundary.*.pressure_gradient",
        "normal derivative of the pressure on an inlet or a free outflow in Pa/m",
    ),
    key(
        "boundary.*.velocity_gradient",
        "normal derivative of the velocity on an outlet or a free outflow in 1/s",
    ),
    key(
        "frame.free_stream",
        "free-stream velocity in m/s: the domain moves the other way through the fluid",
    ),
    key(
        "frame.omega",
        "angular velocity of the frame of the domain in rad/s",
    ),
    key(
        "rotating[].omega",
        "angular velocity of a rotating region in rad/s",
    ),
    key(
        "rotating_wall[].omega",
        "angular velocity of a wall that turns in itself in rad/s",
    ),
    key(
        "devices.balance.*",
        "load balancing between the CPU and the GPUs",
    ),
    key(
        "control.poll_file",
        "re-read the configuration file when it changes",
    ),
];

/// The commanded quantities (`docs/DESIGN.md` section 4.9): values the solver moves
/// towards smoothly instead of jumping to them, and for which a `[[schedule]]` may be
/// given. Every one of them is a runtime key; a change during a run starts a new
/// transition from the value reached.
pub const COMMANDED_KEYS: &[&str] = &[
    "frame.free_stream",
    "frame.omega",
    "rotating[].omega",
    "rotating_wall[].omega",
    "boundary.*.velocity",
    "boundary.*.pressure",
    "boundary.*.pressure_gradient",
    "boundary.*.velocity_gradient",
];

/// Tables whose runtime keys only make sense together with their fixed keys: when a
/// fixed key of such a table changes, runtime changes in the same table are not applied.
const ATOMIC_TABLES: &[&str] = &["boundary.*", "rotating[]", "rotating_wall[]", "frame"];

/// Fixed keys inside an atomic table that do not change what its runtime keys mean, so
/// a change to them locks nothing.
const LOCK_EXEMPT: &[&str] = &["boundary.*.layer", "boundary.*.layer.*"];

/// Tables whose variant is selected by a `type` key.
const TAGGED_TABLES: &[&str] = &["boundary.*", "rotating[].shape"];

/// Arrays of tables that are replaced as a whole when any part of them changes.
const WHOLE_LISTS: &[&str] = &["output.slice", "output.slice_data"];

/// The list of [`WHOLE_LISTS`] that the key `stripped` (a key without its indices) lies in.
fn whole_list_of(stripped: &str) -> Option<&'static str> {
    WHOLE_LISTS.iter().copied().find(|list| {
        stripped
            .strip_prefix(list)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('['))
    })
}

/// `output.slice[3].name` becomes `output.slice[].name`.
fn strip_indices(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    let mut in_index = false;
    for ch in key.chars() {
        match ch {
            '[' => {
                in_index = true;
                out.push('[');
            }
            ']' => {
                in_index = false;
                out.push(']');
            }
            _ if in_index => {}
            _ => out.push(ch),
        }
    }
    out
}

fn pattern_matches(pattern: &str, stripped: &str) -> bool {
    let mut p = pattern.split('.');
    let mut k = stripped.split('.');
    loop {
        match (p.next(), k.next()) {
            (None, None) => return true,
            (Some("*"), Some(segment)) if !segment.is_empty() => {}
            (Some(a), Some(b)) if a == b => {}
            _ => return false,
        }
    }
}

/// True when `key` may change while a run is in progress.
pub fn is_runtime_key(key: &str) -> bool {
    let stripped = strip_indices(key);
    RUNTIME_KEYS
        .iter()
        .any(|r| pattern_matches(r.pattern, &stripped))
}

/// True when `key` is a commanded quantity, one of [`COMMANDED_KEYS`].
pub fn is_commanded_key(key: &str) -> bool {
    let stripped = strip_indices(key);
    COMMANDED_KEYS
        .iter()
        .any(|pattern| pattern_matches(pattern, &stripped))
}

/// Value of the commanded quantity `key` in the configuration tree `root`, or why
/// there is none.
pub(super) fn commanded_value_in(root: &Value, key: &str) -> Result<ScheduleValue, String> {
    parse_key(key)?;
    if !is_commanded_key(key) {
        return Err(format!(
            "`{key}` is not a commanded quantity; a schedule can be given for {}",
            COMMANDED_KEYS.join(", ")
        ));
    }
    let number = |value: &Value| match value {
        Value::Float(f) => Some(*f),
        Value::Integer(i) => Some(*i as f64),
        _ => None,
    };
    match get_path(root, key) {
        Some(Value::Array(list)) if list.len() == 3 => {
            let mut vector = [0.0; 3];
            for (component, value) in vector.iter_mut().zip(list) {
                *component = number(value)
                    .ok_or_else(|| format!("`{key}` is not a list of three numbers"))?;
            }
            Ok(ScheduleValue::Vector(vector))
        }
        Some(value) => number(value)
            .map(ScheduleValue::Scalar)
            .ok_or_else(|| format!("`{key}` is not a number")),
        None => {
            // Say what the table is when it is a face of another type.
            let table = key.rsplit_once('.').map_or("", |(table, _)| table);
            let kind = get_path(root, &format!("{table}.type"))
                .and_then(Value::as_str)
                .map(|kind| format!(" ({table}.type is \"{kind}\")"))
                .unwrap_or_default();
            Err(format!(
                "`{key}` does not exist in this configuration{kind}"
            ))
        }
    }
}

/// True when a change to the fixed key `key` leaves the runtime keys of its table valid.
fn is_lock_exempt(key: &str) -> bool {
    let stripped = strip_indices(key);
    LOCK_EXEMPT.iter().any(|p| pattern_matches(p, &stripped))
}

/// True when `path` names a table whose variant is selected by its `type` key.
pub(super) fn is_tagged_table(path: &str) -> bool {
    let stripped = strip_indices(path);
    TAGGED_TABLES.iter().any(|p| pattern_matches(p, &stripped))
}

/// The atomic table `key` lies in, if any: `boundary.xmin` for `boundary.xmin.velocity`.
fn atomic_root(key: &str) -> Option<String> {
    let segments: Vec<&str> = key.split('.').collect();
    for pattern in ATOMIC_TABLES {
        let n = pattern.split('.').count();
        if segments.len() >= n {
            let head = segments[..n].join(".");
            if pattern_matches(pattern, &strip_indices(&head)) {
                return Some(head);
            }
        }
    }
    None
}

/// One step of a key path: a table key, optionally followed by an array index.
#[derive(Debug, PartialEq, Eq)]
struct Segment<'a> {
    name: &'a str,
    index: Option<usize>,
}

fn parse_key(key: &str) -> Result<Vec<Segment<'_>>, String> {
    let malformed = || format!("`{key}` is not a key path like `output.slice[0].position`");
    if key.is_empty() {
        return Err(malformed());
    }
    let mut segments = Vec::new();
    for part in key.split('.') {
        let (name, index) = match part.split_once('[') {
            None => (part, None),
            Some((name, rest)) => {
                let digits = rest.strip_suffix(']').ok_or_else(malformed)?;
                (
                    name,
                    Some(digits.parse::<usize>().map_err(|_| malformed())?),
                )
            }
        };
        let name_ok = !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        if !name_ok {
            return Err(malformed());
        }
        segments.push(Segment { name, index });
    }
    Ok(segments)
}

pub(super) fn get_path<'a>(root: &'a Value, key: &str) -> Option<&'a Value> {
    let mut node = root;
    for segment in parse_key(key).ok()? {
        node = node.as_table()?.get(segment.name)?;
        if let Some(index) = segment.index {
            node = node.as_array()?.get(index)?;
        }
    }
    Some(node)
}

/// Sets (or with `None` removes) the value at `key`. Every table and array entry on the
/// way must exist; only the last step may create or remove a key.
fn set_path(root: &mut Value, key: &str, value: Option<Value>) -> Result<(), String> {
    let segments = parse_key(key)?;
    let missing = || format!("`{key}` does not exist in the configuration");
    let (last, parents) = segments.split_last().ok_or_else(missing)?;
    let mut node = root;
    for segment in parents {
        node = node
            .as_table_mut()
            .and_then(|t| t.get_mut(segment.name))
            .ok_or_else(missing)?;
        if let Some(index) = segment.index {
            node = node
                .as_array_mut()
                .and_then(|a| a.get_mut(index))
                .ok_or_else(missing)?;
        }
    }
    let table = node.as_table_mut().ok_or_else(missing)?;
    match (last.index, value) {
        (None, Some(value)) => {
            table.insert(last.name.to_string(), value);
        }
        (None, None) => {
            table.remove(last.name);
        }
        (Some(index), value) => {
            let array = table
                .get_mut(last.name)
                .and_then(|v| v.as_array_mut())
                .ok_or_else(missing)?;
            match value {
                Some(value) if index < array.len() => array[index] = value,
                Some(value) if index == array.len() => array.push(value),
                None if index < array.len() => {
                    array.remove(index);
                }
                _ => return Err(missing()),
            }
        }
    }
    Ok(())
}

fn is_table_array(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_table))
}

/// A difference between two configurations at one key.
#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    pub key: String,
    /// Value before; `None` when the key was not set.
    pub old: Option<Value>,
    /// Value after; `None` when the key is no longer set.
    pub new: Option<Value>,
}

fn show(value: &Option<Value>) -> String {
    match value {
        Some(v) => v.to_string(),
        None => "(not set)".to_string(),
    }
}

impl fmt::Display for Change {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {} -> {}",
            self.key,
            show(&self.old),
            show(&self.new)
        )
    }
}

/// Why a change was not applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IgnoreReason {
    /// The key cannot change while a run is in progress.
    Fixed,
    /// The key may change during a run, but the fixed key `by` of the same table
    /// changed with it, so the new value belongs to a different setup.
    Locked { by: String },
}

/// A change that was not applied.
#[derive(Debug, Clone, PartialEq)]
pub struct Ignored {
    pub change: Change,
    pub reason: IgnoreReason,
}

impl fmt::Display for Ignored {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.reason {
            IgnoreReason::Fixed => write!(
                f,
                "{} (fixed while the run is in progress; used on the next start)",
                self.change
            ),
            IgnoreReason::Locked { by } => write!(
                f,
                "{} (not applied because the fixed key {by} changed with it)",
                self.change
            ),
        }
    }
}

/// What happened to every difference between two configurations.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RuntimeDiff {
    /// Changes to runtime keys; they are in effect in the returned configuration.
    pub applied: Vec<Change>,
    /// Changes that were left out; the returned configuration has the old values.
    pub ignored: Vec<Ignored>,
}

impl RuntimeDiff {
    /// True when the two configurations did not differ.
    pub fn is_empty(&self) -> bool {
        self.applied.is_empty() && self.ignored.is_empty()
    }

    /// One line per change, ready for a log: applied changes first.
    pub fn log_lines(&self) -> Vec<String> {
        let applied = self.applied.iter().map(|c| format!("applied: {c}"));
        let ignored = self.ignored.iter().map(|i| format!("ignored: {i}"));
        applied.chain(ignored).collect()
    }

    /// The diff as JSON: `{"applied": [{key, old, new}], "ignored": [{key, old, new, reason}]}`.
    pub fn to_json(&self) -> serde_json::Value {
        let change = |c: &Change| {
            let mut object = serde_json::Map::new();
            object.insert("key".into(), c.key.clone().into());
            object.insert(
                "old".into(),
                c.old.as_ref().map_or(serde_json::Value::Null, toml_to_json),
            );
            object.insert(
                "new".into(),
                c.new.as_ref().map_or(serde_json::Value::Null, toml_to_json),
            );
            object
        };
        let applied: Vec<serde_json::Value> = self
            .applied
            .iter()
            .map(|c| serde_json::Value::Object(change(c)))
            .collect();
        let ignored: Vec<serde_json::Value> = self
            .ignored
            .iter()
            .map(|i| {
                let mut object = change(&i.change);
                let reason = match &i.reason {
                    IgnoreReason::Fixed => "fixed".to_string(),
                    IgnoreReason::Locked { by } => format!("locked by {by}"),
                };
                object.insert("reason".into(), reason.into());
                serde_json::Value::Object(object)
            })
            .collect();
        serde_json::json!({ "applied": applied, "ignored": ignored })
    }
}

fn diff_values(path: &str, old: Option<&Value>, new: Option<&Value>, out: &mut Vec<Change>) {
    match (old, new) {
        (Some(Value::Table(a)), Some(Value::Table(b))) => {
            let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
            keys.sort();
            keys.dedup();
            for k in keys {
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                diff_values(&child, a.get(k), b.get(k), out);
            }
        }
        (Some(a), Some(b)) if is_table_array(a) && is_table_array(b) => {
            let (a, b) = (
                a.as_array().map_or(&[][..], Vec::as_slice),
                b.as_array().map_or(&[][..], Vec::as_slice),
            );
            for i in 0..a.len().max(b.len()) {
                diff_values(&format!("{path}[{i}]"), a.get(i), b.get(i), out);
            }
        }
        (a, b) => {
            if a != b {
                out.push(Change {
                    key: path.to_string(),
                    old: a.cloned(),
                    new: b.cloned(),
                });
            }
        }
    }
}

/// Sorts raw differences into applied and ignored ones.
fn classify(changes: Vec<Change>) -> RuntimeDiff {
    // The first fixed change of each atomic table locks the runtime changes of that table.
    let mut locks: Vec<(String, String)> = Vec::new();
    for change in &changes {
        if !is_runtime_key(&change.key)
            && !is_lock_exempt(&change.key)
            && let Some(root) = atomic_root(&change.key)
            && !locks.iter().any(|(r, _)| *r == root)
        {
            locks.push((root, change.key.clone()));
        }
    }
    let mut diff = RuntimeDiff::default();
    for change in changes {
        if !is_runtime_key(&change.key) {
            diff.ignored.push(Ignored {
                change,
                reason: IgnoreReason::Fixed,
            });
            continue;
        }
        let lock = atomic_root(&change.key)
            .and_then(|root| locks.iter().find(|(r, _)| *r == root))
            .map(|(_, by)| by.clone());
        match lock {
            Some(by) => diff.ignored.push(Ignored {
                change,
                reason: IgnoreReason::Locked { by },
            }),
            None => diff.applied.push(change),
        }
    }
    diff
}

fn flatten(path: &str, value: &Value, out: &mut Vec<KeyEntry>) {
    match value {
        Value::Table(table) => {
            for (k, v) in table {
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                flatten(&child, v, out);
            }
        }
        Value::Array(array) if is_table_array(value) => {
            for (i, v) in array.iter().enumerate() {
                flatten(&format!("{path}[{i}]"), v, out);
            }
        }
        leaf => out.push(KeyEntry {
            runtime: is_runtime_key(path),
            key: path.to_string(),
            value: leaf.clone(),
        }),
    }
}

/// One key of a configuration with its current value.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyEntry {
    pub key: String,
    pub value: Value,
    /// True when the key may change while a run is in progress.
    pub runtime: bool,
}

/// Why [`Config::set`] refused a change.
#[derive(Debug, Error)]
pub enum SetError {
    #[error("{0}")]
    BadKey(String),
    /// The value has no TOML form (a null inside a list, an integer beyond 64 bits).
    #[error("{0}")]
    BadValue(String),
    /// The key is not one of [`RUNTIME_KEYS`].
    #[error("`{key}` cannot be changed while the run is in progress; it is read when a run starts")]
    NotRuntime { key: String },
    #[error("{0}")]
    Invalid(#[from] ConfigError),
}

impl Config {
    /// Applies the edits made to the configuration file to the configuration in effect.
    ///
    /// `old_file` and `new_file` are two versions of the file; `self` is the
    /// configuration the run is using, which differs from `old_file` when keys were
    /// changed through the control connection. Every runtime key that differs between
    /// the two file versions takes its new value; keys the file edit did not touch keep
    /// the value in effect. Differences in fixed keys are reported and left out.
    pub fn apply_file_changes(
        &self,
        old_file: &Config,
        new_file: &Config,
    ) -> Result<(Config, RuntimeDiff), ConfigError> {
        let old_tree = old_file.to_value()?;
        let new_tree = new_file.to_value()?;
        let mut changes = Vec::new();
        diff_values("", Some(&old_tree), Some(&new_tree), &mut changes);
        let diff = classify(changes);
        if diff.applied.is_empty() {
            return Ok((self.clone(), diff));
        }

        let mut tree = self.to_value()?;
        let mut lists_changed: Vec<&str> = Vec::new();
        let apply_error = |message: String| ConfigError::Key {
            key: String::new(),
            line: None,
            message,
        };
        for change in &diff.applied {
            match whole_list_of(&strip_indices(&change.key)) {
                Some(list) => {
                    if !lists_changed.contains(&list) {
                        lists_changed.push(list);
                    }
                }
                None => set_path(&mut tree, &change.key, change.new.clone()).map_err(apply_error)?,
            }
        }
        for list in lists_changed {
            let tables = get_path(&new_tree, list).cloned();
            set_path(&mut tree, list, tables).map_err(apply_error)?;
        }
        Ok((Config::from_value(tree)?, diff))
    }

    /// Compares the configuration in effect with a freshly read one: runtime changes
    /// are applied, changes to fixed keys ignored, and both are reported.
    pub fn apply_runtime_changes(
        &self,
        new: &Config,
    ) -> Result<(Config, RuntimeDiff), ConfigError> {
        self.apply_file_changes(self, new)
    }

    /// The value the commanded quantity `key` (one of [`COMMANDED_KEYS`]) is set to:
    /// the target of its first transition. The error says why `key` cannot have a
    /// schedule.
    pub fn commanded_value(&self, key: &str) -> Result<ScheduleValue, String> {
        let tree = self.to_value().map_err(|e| e.to_string())?;
        commanded_value_in(&tree, key)
    }

    /// The `[[schedule]]` entries of the commanded quantity `key`, in the order of
    /// their start times.
    pub fn schedule_of(&self, key: &str) -> Vec<&ScheduleConfig> {
        let mut entries: Vec<&ScheduleConfig> =
            self.schedule.iter().filter(|s| s.key == key).collect();
        entries.sort_by(|a, b| a.start.total_cmp(&b.start));
        entries
    }

    /// Length in s of the transition of a schedule entry: its `duration`, or
    /// `startup.ramp_time` in effect when it has none.
    pub fn transition_time(&self, entry: &ScheduleConfig) -> f64 {
        entry.duration.unwrap_or_else(|| self.ramp_time())
    }

    /// Value at `key`, which may also name a whole table or list. `None` when the key
    /// is not set.
    pub fn get(&self, key: &str) -> Option<Value> {
        let tree = self.to_value().ok()?;
        get_path(&tree, key).cloned()
    }

    /// Changes one runtime key and validates the result. `None` removes the key, which
    /// puts an optional key back to "not set".
    pub fn set(&self, key: &str, value: Option<Value>) -> Result<(Config, RuntimeDiff), SetError> {
        parse_key(key).map_err(SetError::BadKey)?;
        if !is_runtime_key(key) {
            return Err(if self.knows_key(key, value.as_ref()) {
                SetError::NotRuntime {
                    key: key.to_string(),
                }
            } else {
                SetError::BadKey(format!("there is no configuration key `{key}`"))
            });
        }
        let old_tree = self.to_value()?;
        let mut tree = old_tree.clone();
        set_path(&mut tree, key, value).map_err(SetError::BadKey)?;
        let candidate = Config::from_value(tree)?;
        let mut changes = Vec::new();
        diff_values(
            "",
            Some(&old_tree),
            Some(&candidate.to_value()?),
            &mut changes,
        );
        Ok((candidate, classify(changes)))
    }

    /// True when the schema has `key`, whether it is set or not. A key that is not set
    /// is tried out with `value`: the schema does not have it when that is refused as
    /// an unknown key.
    fn knows_key(&self, key: &str, value: Option<&Value>) -> bool {
        let Ok(mut tree) = self.to_value() else {
            return false;
        };
        if get_path(&tree, key).is_some() {
            return true;
        }
        let probe = value.cloned().unwrap_or(Value::Boolean(true));
        if set_path(&mut tree, key, Some(probe)).is_err() {
            return false;
        }
        match Config::from_value(tree) {
            Err(ConfigError::Key { message, .. }) => !message.starts_with("unknown key"),
            _ => true,
        }
    }

    /// The whole configuration as JSON, with every default written out.
    pub fn to_json(&self) -> serde_json::Value {
        self.to_value()
            .map_or(serde_json::Value::Null, |tree| toml_to_json(&tree))
    }

    /// [`Config::get`] with the value as JSON.
    pub fn get_json(&self, key: &str) -> Option<serde_json::Value> {
        self.get(key).map(|value| toml_to_json(&value))
    }

    /// [`Config::set`] with the value as JSON; null removes the key.
    pub fn set_json(
        &self,
        key: &str,
        value: &serde_json::Value,
    ) -> Result<(Config, RuntimeDiff), SetError> {
        let value = json_to_toml(value).map_err(SetError::BadValue)?;
        self.set(key, value)
    }

    /// [`Config::entries`] as a JSON list of `{key, value, runtime}`.
    pub fn entries_json(&self) -> serde_json::Value {
        let entries: Vec<serde_json::Value> = self
            .entries()
            .iter()
            .map(|e| {
                serde_json::json!({
                    "key": e.key,
                    "value": toml_to_json(&e.value),
                    "runtime": e.runtime,
                })
            })
            .collect();
        serde_json::Value::Array(entries)
    }

    /// Every key that is set, with its value and whether it may change during a run.
    pub fn entries(&self) -> Vec<KeyEntry> {
        let mut out = Vec::new();
        if let Ok(tree) = self.to_value() {
            flatten("", &tree, &mut out);
        }
        out
    }
}

/// A TOML value as JSON. Dates become strings; NaN and infinities become null.
pub fn toml_to_json(value: &Value) -> serde_json::Value {
    match value {
        Value::String(s) => serde_json::Value::String(s.clone()),
        Value::Integer(i) => serde_json::Value::from(*i),
        Value::Float(f) => serde_json::Number::from_f64(*f)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        Value::Boolean(b) => serde_json::Value::Bool(*b),
        Value::Datetime(d) => serde_json::Value::String(d.to_string()),
        Value::Array(a) => serde_json::Value::Array(a.iter().map(toml_to_json).collect()),
        Value::Table(t) => serde_json::Value::Object(
            t.iter()
                .map(|(k, v)| (k.clone(), toml_to_json(v)))
                .collect(),
        ),
    }
}

/// A JSON value as TOML. A top-level null is `None` ("remove the key"); a null anywhere
/// else has no TOML form and is an error.
pub fn json_to_toml(value: &serde_json::Value) -> Result<Option<Value>, String> {
    fn convert(value: &serde_json::Value) -> Result<Value, String> {
        Ok(match value {
            serde_json::Value::Null => {
                return Err("null is only allowed as the whole value (to unset a key)".to_string());
            }
            serde_json::Value::Bool(b) => Value::Boolean(*b),
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::Integer(i)
                } else if n.is_u64() {
                    return Err(format!("{n} is too large for a 64-bit signed integer"));
                } else {
                    Value::Float(n.as_f64().ok_or_else(|| format!("{n} is not a number"))?)
                }
            }
            serde_json::Value::String(s) => Value::String(s.clone()),
            serde_json::Value::Array(a) => {
                Value::Array(a.iter().map(convert).collect::<Result<_, _>>()?)
            }
            serde_json::Value::Object(o) => {
                let mut table = toml::Table::new();
                for (k, v) in o {
                    table.insert(k.clone(), convert(v)?);
                }
                Value::Table(table)
            }
        })
    }
    match value {
        serde_json::Value::Null => Ok(None),
        other => convert(other).map(Some),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_cover_indices_and_wildcards() {
        assert!(is_runtime_key("run.stop"));
        assert!(is_runtime_key("output.slice"));
        assert!(is_runtime_key("output.slice[2]"));
        assert!(is_runtime_key("output.slice[2].position"));
        assert!(is_runtime_key("output.slice_data"));
        assert!(is_runtime_key("output.slice_data[0]"));
        assert!(is_runtime_key("output.slice_data[0].fields"));
        assert_eq!(whole_list_of("output.slice[].name"), Some("output.slice"));
        assert_eq!(whole_list_of("output.slice_data[].interval"), Some("output.slice_data"));
        assert_eq!(whole_list_of("output.slice_data"), Some("output.slice_data"));
        assert_eq!(whole_list_of("output.surface.interval"), None);
        assert!(is_runtime_key("boundary.zmax.velocity"));
        assert!(is_runtime_key("rotating[0].omega"));
        assert!(is_runtime_key("amr.sensors.vorticity"));
        assert!(!is_runtime_key("boundary.zmax.type"));
        assert!(!is_runtime_key("rotating[0].axis"));
        assert!(!is_runtime_key("rotating"));
        assert!(!is_runtime_key("domain.dx0"));
        assert!(!is_runtime_key("amr.sensors"));
        assert!(!is_runtime_key("run.stop.now"));
        assert!(!is_runtime_key("run"));
        assert!(!is_runtime_key(""));
    }

    #[test]
    fn key_paths_are_parsed_strictly() {
        assert_eq!(
            parse_key("output.slice[10].name").unwrap(),
            vec![
                Segment {
                    name: "output",
                    index: None
                },
                Segment {
                    name: "slice",
                    index: Some(10)
                },
                Segment {
                    name: "name",
                    index: None
                },
            ]
        );
        for bad in [
            "", ".", "a..b", "a[", "a[x]", "a[1]b", "a b", "a.[0]", "a[-1]",
        ] {
            assert!(parse_key(bad).is_err(), "`{bad}` should be rejected");
        }
    }

    #[test]
    fn atomic_roots() {
        assert_eq!(
            atomic_root("boundary.xmin.velocity").as_deref(),
            Some("boundary.xmin")
        );
        assert_eq!(
            atomic_root("rotating[1].omega").as_deref(),
            Some("rotating[1]")
        );
        assert_eq!(atomic_root("rotating[1]").as_deref(), Some("rotating[1]"));
        assert_eq!(atomic_root("run.stop"), None);
        assert_eq!(atomic_root("boundary"), None);
    }

    #[test]
    fn json_and_toml_values_convert_both_ways() {
        let json = serde_json::json!({"a": [1, 2.5, "x", true], "b": {"c": -3}});
        let toml_value = json_to_toml(&json).unwrap().unwrap();
        assert_eq!(toml_value["a"][0], Value::Integer(1));
        assert_eq!(toml_value["a"][1], Value::Float(2.5));
        assert_eq!(toml_value["b"]["c"], Value::Integer(-3));
        assert_eq!(toml_to_json(&toml_value), json);
        assert_eq!(json_to_toml(&serde_json::Value::Null).unwrap(), None);
        assert!(json_to_toml(&serde_json::json!([1, null])).is_err());
        assert!(json_to_toml(&serde_json::json!(18446744073709551615u64)).is_err());
    }

    #[test]
    fn set_path_edits_tables_and_arrays() {
        let table: toml::Table = "a = 1\n[t]\nx = 2\n[[list]]\nv = 1\n[[list]]\nv = 2\n"
            .parse()
            .unwrap();
        let mut tree = Value::Table(table);
        set_path(&mut tree, "t.x", Some(Value::Integer(5))).unwrap();
        set_path(&mut tree, "t.y", Some(Value::Boolean(true))).unwrap();
        set_path(&mut tree, "list[1].v", Some(Value::Integer(9))).unwrap();
        set_path(&mut tree, "a", None).unwrap();
        assert_eq!(get_path(&tree, "t.x"), Some(&Value::Integer(5)));
        assert_eq!(get_path(&tree, "t.y"), Some(&Value::Boolean(true)));
        assert_eq!(get_path(&tree, "list[1].v"), Some(&Value::Integer(9)));
        assert_eq!(get_path(&tree, "a"), None);
        assert!(set_path(&mut tree, "missing.x", Some(Value::Integer(1))).is_err());
        assert!(set_path(&mut tree, "list[5].v", Some(Value::Integer(1))).is_err());
        set_path(&mut tree, "list[0]", None).unwrap();
        assert_eq!(get_path(&tree, "list[0].v"), Some(&Value::Integer(9)));
    }
}
