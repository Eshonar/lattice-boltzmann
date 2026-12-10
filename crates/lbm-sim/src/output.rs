//! Files a run writes for viewing: `.vtu` volumes and PNG slices.
//!
//! Both read the host M buffers, converted to SI units on the way out, with the velocity at
//! the time of the step (`docs/spec/force.md` 3.1). Cells of the
//! boundary layer never appear as fluid: volume files take the cell mask of
//! `output.vtk` (fluid cells, and solid cells on request; inactive cells never), and
//! slices show fluid cells only and leave out patches without any.

use std::path::Path;

use lbm_core::{FLAG_FLUID, PATCH_CELLS, macro_index};
use lbm_io::config::{Field, SliceConfig};
use lbm_io::{
    CellMask, Config, FieldView, PatchSet, SliceImage, SliceSource, VtuOptions, VtuSummary,
    render_slice, write_vtu,
};

use crate::error::SimError;
use crate::sim::Simulation;

/// What a volume file received.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeWritten {
    pub summary: VtuSummary,
    /// Fields of `output.vtk.fields` the solver does not compute yet.
    pub skipped: Vec<Field>,
}

fn single_level(sim: &Simulation, what: &str) -> Result<(), SimError> {
    if sim.num_levels() == 1 {
        Ok(())
    } else {
        Err(SimError::Unsupported(format!(
            "{what} of a grid with several levels"
        )))
    }
}

impl Simulation {
    /// Writes the `.vtu` file of the current step to `path` with the fields, compression
    /// and cell mask of `output.vtk`.
    pub fn write_volume(
        &mut self,
        config: &Config,
        path: &Path,
    ) -> Result<VolumeWritten, SimError> {
        single_level(self, "a volume file")?;
        self.sync_macros()?;
        let units = config.units();
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let m = self.macros_at_time(0);
        let (m, flags) = (&m[..], self.flags(0));
        let wanted = &config.output.vtk.fields;
        let speed: Vec<f64> = if wanted.contains(&Field::VelocityMagnitude) {
            let mut speed = vec![0.0; flags.len()];
            for p in 0..flags.len() / PATCH_CELLS {
                for c in 0..PATCH_CELLS {
                    let u: [f64; 3] = std::array::from_fn(|k| m[macro_index(p, 1 + k, c)]);
                    speed[p * PATCH_CELLS + c] = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                }
            }
            speed
        } else {
            Vec::new()
        };
        let velocity_scale = units.velocity_scale();
        let mut arrays = Vec::new();
        let mut skipped = Vec::new();
        let mut level_array = false;
        for field in wanted {
            let view = match field {
                Field::Density => {
                    FieldView::blocks(m, 4, 0, 1).scaled(units.density, units.density)
                }
                Field::Pressure => {
                    FieldView::blocks(m, 4, 0, 1).scaled(units.pressure_scale(), 0.0)
                }
                Field::Velocity => FieldView::blocks(m, 4, 1, 3).scaled(velocity_scale, 0.0),
                Field::VelocityX => FieldView::blocks(m, 4, 1, 1).scaled(velocity_scale, 0.0),
                Field::VelocityY => FieldView::blocks(m, 4, 2, 1).scaled(velocity_scale, 0.0),
                Field::VelocityZ => FieldView::blocks(m, 4, 3, 1).scaled(velocity_scale, 0.0),
                Field::VelocityMagnitude => FieldView::scalar(&speed).scaled(velocity_scale, 0.0),
                Field::Flags => FieldView::scalar(flags),
                Field::Level => {
                    level_array = true;
                    continue;
                }
                other => {
                    skipped.push(*other);
                    continue;
                }
            };
            // `output.vtk.precision` decides how floating-point values are written
            arrays.push(config.output.vtk.array(field.name(), view));
        }
        let options = VtuOptions {
            compression: config.output.vtk.compress.then_some(1),
            level_array,
            time: Some(self.time()),
            step: Some(self.step_count()),
            ..VtuOptions::default()
        };
        let set =
            PatchSet::new(self.grid().level_geoms(0)).with_mask(config.output.vtk.mask(flags));
        let summary = write_vtu(path, &set, &arrays, &options)?;
        Ok(VolumeWritten { summary, skipped })
    }

    /// Draws `slice` from the current step.
    pub fn render_slice(
        &mut self,
        slice: &SliceConfig,
        config: &Config,
    ) -> Result<SliceImage, SimError> {
        single_level(self, "a slice")?;
        self.sync_macros()?;
        let units = config.units();
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let m = self.macros_at_time(0);
        let (m, flags) = (&m[..], self.flags(0));
        let velocity = FieldView::blocks(m, 4, 1, 3).scaled(units.velocity_scale(), 0.0);
        let source = match slice.field {
            Field::Density => SliceSource::Scalar(
                FieldView::blocks(m, 4, 0, 1).scaled(units.density, units.density),
            ),
            Field::Pressure => SliceSource::Scalar(
                FieldView::blocks(m, 4, 0, 1).scaled(units.pressure_scale(), 0.0),
            ),
            Field::VelocityX => SliceSource::Component(velocity, 0),
            Field::VelocityY => SliceSource::Component(velocity, 1),
            Field::VelocityZ => SliceSource::Component(velocity, 2),
            Field::VelocityMagnitude => SliceSource::Magnitude(velocity),
            Field::Flags => SliceSource::Scalar(FieldView::scalar(flags)),
            Field::Level => SliceSource::Level,
            other => {
                return Err(SimError::Unsupported(format!(
                    "slices of the field `{}`",
                    other.name()
                )));
            }
        };
        let title = format!(
            "{}  {} = {}  step {}  t = {:.4} s",
            slice.field.name(),
            slice.plane.name(),
            slice.position,
            self.step_count(),
            self.time()
        );
        // Patches of the boundary layer hold no fluid: the picture ends at the domain.
        let hidden: Vec<bool> = flags
            .chunks(PATCH_CELLS)
            .map(|patch| !patch.contains(&FLAG_FLUID))
            .collect();
        let set = PatchSet::new(self.grid().level_geoms(0))
            .with_mask(CellMask::fluid_only(flags))
            .with_hidden(&hidden);
        Ok(render_slice(
            &set,
            slice.plane(),
            &source,
            &slice.options(Some(title)),
        )?)
    }
}
