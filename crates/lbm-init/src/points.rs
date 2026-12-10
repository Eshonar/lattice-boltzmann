//! Point data as it comes out of a file: positions and named columns, nothing else.

use crate::error::InitError;

/// One named column of a [`PointCloud`].
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    /// Name as written in the file.
    pub name: String,
    /// Values per point (1 for a scalar, 3 for a vector).
    pub components: usize,
    /// `components` values per point, point after point.
    pub data: Vec<f64>,
}

/// A set of points with named columns. No connectivity.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PointCloud {
    /// Positions in the units of the file.
    pub points: Vec<[f64; 3]>,
    /// Columns, each with one tuple per point.
    pub columns: Vec<Column>,
}

impl PointCloud {
    /// Number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// True when there are no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The column called `name`.
    pub fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// The column called `name` with `components` values per point, or an error that says
    /// which columns exist.
    pub fn require(&self, name: &str, components: usize) -> Result<&Column, InitError> {
        let column = self.column(name).ok_or_else(|| InitError::Column {
            name: name.to_string(),
            reason: format!(
                "not in the source; it has {}",
                self.columns
                    .iter()
                    .map(|c| format!("`{}` ({})", c.name, c.components))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        })?;
        if column.components != components {
            return Err(InitError::Column {
                name: name.to_string(),
                reason: format!(
                    "has {} components, expected {components}",
                    column.components
                ),
            });
        }
        Ok(column)
    }

    /// Adds a column; its length must be `components` values per point.
    pub fn push_column(
        &mut self,
        name: &str,
        components: usize,
        data: Vec<f64>,
    ) -> Result<(), InitError> {
        if components == 0 || data.len() != components * self.points.len() {
            return Err(InitError::Column {
                name: name.to_string(),
                reason: format!(
                    "{} values for {} points of {components} components",
                    data.len(),
                    self.points.len()
                ),
            });
        }
        self.columns.push(Column {
            name: name.to_string(),
            components,
            data,
        });
        Ok(())
    }

    /// Appends the points and the columns of `other`, which must have the same columns in
    /// the same order.
    pub fn append(&mut self, other: PointCloud) -> Result<(), InitError> {
        if self.points.is_empty() && self.columns.is_empty() {
            *self = other;
            return Ok(());
        }
        let same = self.columns.len() == other.columns.len()
            && self
                .columns
                .iter()
                .zip(&other.columns)
                .all(|(a, b)| a.name == b.name && a.components == b.components);
        if !same {
            return Err(InitError::BadSource(
                "the pieces of the file do not carry the same arrays".to_string(),
            ));
        }
        self.points.extend(other.points);
        for (a, b) in self.columns.iter_mut().zip(other.columns) {
            a.data.extend(b.data);
        }
        Ok(())
    }
}

/// Which columns of a source hold which quantity. The caller fills this in; no name is
/// guessed.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct FieldMap {
    /// Density column. When present it is used and `pressure` is ignored.
    pub density: Option<String>,
    /// Pressure column, used when there is no density column.
    pub pressure: Option<String>,
    /// Velocity: one name of a three-component column, or three names of scalar columns.
    pub velocity: Vec<String>,
    /// Temperature column.
    pub temperature: Option<String>,
    /// Eddy-viscosity column (kinematic).
    pub eddy_viscosity: Option<String>,
    /// Column with the volume each point stands for (a cell volume). Used only as the
    /// weight of the source integrals in the summary.
    pub volume: Option<String>,
    /// Column that marks the usable points: a point is kept when its value in this column
    /// equals `mask_value`. The solver's own `flags` array is 0 in fluid cells.
    pub mask: Option<String>,
    /// Value of the `mask` column that marks a usable point (default 0).
    pub mask_value: f64,
}

impl FieldMap {
    /// The arrays of the solver's own `.vtu` output to start from: `pressure`, `velocity`
    /// and the cell volumes the reader adds.
    ///
    /// The pressure is taken rather than the density because the solver writes single
    /// precision: its `density` lies near the reference density and keeps the deviation to
    /// about 6e-8 only, while its `pressure` is the deviation itself, scaled. With
    /// `Conditions::source_density` at the reference density and `Conditions::lattice_speed`
    /// at `dx / dt` of the run, the pressure maps back to the density deviation it came from.
    pub fn solver_output() -> Self {
        FieldMap {
            pressure: Some("pressure".to_string()),
            velocity: vec!["velocity".to_string()],
            volume: Some(crate::vtk::CELL_VOLUME.to_string()),
            ..FieldMap::default()
        }
    }
}
