//! Error type of the crate.

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum MeshError {
    /// The level-0 box is empty or too large for the index types.
    InvalidDomain(String),
    /// A leaf set is not a complete, non-overlapping octree cover of the box.
    InvalidLeaves(String),
    /// Two leaves that touch (face, edge or corner) differ by more than one level.
    Unbalanced { level: u8, coords: [u32; 3] },
    /// An argument has the wrong length or an illegal value.
    InvalidInput(String),
    /// An invariant of the topology or of a transfer map does not hold.
    Invariant(String),
    /// Serialised bytes are truncated, corrupt or inconsistent.
    Format(String),
    /// Serialised bytes were written by a format version this build cannot read.
    Version { found: u32, supported: u32 },
    /// The cell budget cannot hold the wall bands. `needed_cells` is the size of the smallest
    /// mesh that holds them, ghost and covered patches included.
    BandBudget {
        needed_cells: u64,
        budget_cells: u64,
    },
    /// The wall band patch at `level`, `coords` cannot keep its level because of a band of
    /// another level. `other_level` is the level required at that place: the level of the
    /// other band when the two touch or overlap, the level the 2:1 balance forces when they
    /// are apart but too close for the levels between them.
    BandConflict {
        level: u8,
        coords: [u32; 3],
        other_level: u8,
    },
    /// A rule the caller gave for a wall breaks its contract.
    BandRule(String),
    /// The topology does not hold the wall bands or the absent positions it is used with.
    BandMismatch(String),
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeshError::InvalidDomain(s) => write!(f, "invalid domain: {s}"),
            MeshError::InvalidLeaves(s) => write!(f, "invalid leaf set: {s}"),
            MeshError::Unbalanced { level, coords } => write!(
                f,
                "level jump above one next to the refined patch at level {level}, coordinates {coords:?}"
            ),
            MeshError::InvalidInput(s) => write!(f, "invalid input: {s}"),
            MeshError::Invariant(s) => write!(f, "invariant violated: {s}"),
            MeshError::Format(s) => write!(f, "bad topology bytes: {s}"),
            MeshError::Version { found, supported } => write!(
                f,
                "topology format version {found} is not supported (this build reads versions 1 to {supported})"
            ),
            MeshError::BandBudget {
                needed_cells,
                budget_cells,
            } => write!(
                f,
                "the wall bands need {needed_cells} cells, the budget is {budget_cells}"
            ),
            MeshError::BandConflict {
                level,
                coords,
                other_level,
            } => write!(
                f,
                "the wall band patch at level {level}, coordinates {coords:?} cannot keep its level: a band of another level touches it, overlaps it or is too close, and requires level {other_level} there"
            ),
            MeshError::BandRule(s) => write!(f, "wall rule: {s}"),
            MeshError::BandMismatch(s) => write!(f, "topology and wall bands disagree: {s}"),
        }
    }
}

impl std::error::Error for MeshError {}
