//! Diagnostics of a run: total mass, largest speed, and how fast the velocity field still
//! changes, which is the measure of steadiness.

use lbm_core::{FLAG_FLUID, PATCH_CELLS, macro_index};

use crate::error::SimError;
use crate::sim::Simulation;

/// Sum with a running compensation (Neumaier), so that the sum of many values of mixed
/// sign carries the rounding error of about one operation.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    pub fn add(&mut self, value: f64) {
        let total = self.sum + value;
        self.compensation += if self.sum.abs() >= value.abs() {
            (self.sum - total) + value
        } else {
            (value - total) + self.sum
        };
        self.sum = total;
    }

    pub fn value(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// When a flow counts as steady.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteadyCriterion {
    /// Limit for [`Sample::change_max`]: the largest change of the velocity of any fluid
    /// cell over one convective time, relative to the reference velocity.
    pub tolerance: f64,
    /// Consecutive samples that must be below the limit.
    pub samples: u32,
}

/// One row of the history of a run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub step: u64,
    /// Simulated time in s.
    pub time: f64,
    /// Sum of the density deviation over all fluid cells, in lattice units: the mass of
    /// the fluid above that of the rest state.
    pub mass: f64,
    /// Largest speed of a fluid cell over the reference velocity.
    pub max_speed: f64,
    /// Largest and root-mean-square change of the velocity of a fluid cell since the
    /// previous sample, over the reference velocity and scaled to one convective time
    /// (reference length over reference velocity). `None` for the first sample.
    pub change_max: Option<f64>,
    pub change_rms: Option<f64>,
    /// False when a density or velocity is not a finite number.
    pub finite: bool,
}

/// Takes samples of a run and remembers the previous velocity field.
#[derive(Debug)]
pub struct Monitor {
    /// Reference velocity in lattice units.
    reference_velocity: f64,
    /// Steps of level 0 in one convective time.
    convective_steps: f64,
    previous: Option<(u64, Vec<f64>)>,
    below: u32,
}

impl Monitor {
    /// A monitor for a run whose reference velocity is `reference_velocity` in lattice
    /// units and whose convective time is `convective_steps` steps.
    pub fn new(reference_velocity: f64, convective_steps: f64) -> Monitor {
        Monitor {
            reference_velocity,
            convective_steps,
            previous: None,
            below: 0,
        }
    }

    /// Steps of level 0 in one convective time.
    pub fn convective_steps(&self) -> f64 {
        self.convective_steps
    }

    /// Samples the current state. Brings the host M buffers up to date.
    pub fn sample(&mut self, sim: &mut Simulation) -> Result<Sample, SimError> {
        sim.sync_macros()?;
        let mut mass = CompensatedSum::default();
        let mut max_speed2 = 0.0f64;
        let mut finite = true;
        let mut velocity = Vec::new();
        let mut change_max2 = 0.0f64;
        let mut change_sum = CompensatedSum::default();
        let mut cells = 0u64;
        let previous = self.previous.as_ref();
        for level in 0..sim.num_levels() {
            // the velocity at the time of the step (docs/spec/force.md 3.1)
            let m = sim.macros_at_time(level);
            let (m, flags) = (&m[..], sim.flags(level));
            for p in 0..flags.len() / PATCH_CELLS {
                for c in 0..PATCH_CELLS {
                    if flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                        continue;
                    }
                    let drho = m[macro_index(p, 0, c)];
                    let u: [f64; 3] = std::array::from_fn(|k| m[macro_index(p, 1 + k, c)]);
                    finite &= drho.is_finite() && u.iter().all(|v| v.is_finite());
                    mass.add(drho);
                    max_speed2 = max_speed2.max(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                    if let Some((_, old)) = previous {
                        let at = velocity.len();
                        let d2: f64 = (0..3).map(|k| (u[k] - old[at + k]).powi(2)).sum();
                        change_max2 = change_max2.max(d2);
                        change_sum.add(d2);
                    }
                    velocity.extend_from_slice(&u);
                    cells += 1;
                }
            }
        }
        let step = sim.step_count();
        let (change_max, change_rms) = match previous {
            Some((old_step, _)) if step > *old_step => {
                // per convective time, relative to the reference velocity
                let scale =
                    self.convective_steps / (step - old_step) as f64 / self.reference_velocity;
                (
                    Some(change_max2.sqrt() * scale),
                    Some((change_sum.value() / cells.max(1) as f64).sqrt() * scale),
                )
            }
            _ => (None, None),
        };
        self.previous = Some((step, velocity));
        Ok(Sample {
            step,
            time: sim.time(),
            mass: mass.value(),
            max_speed: max_speed2.sqrt() / self.reference_velocity,
            change_max,
            change_rms,
            finite,
        })
    }

    /// True once `criterion.samples` consecutive samples, this one included, changed by
    /// less than the tolerance.
    pub fn is_steady(&mut self, sample: &Sample, criterion: &SteadyCriterion) -> bool {
        match sample.change_max {
            Some(change) if change < criterion.tolerance => self.below += 1,
            _ => self.below = 0,
        }
        self.below >= criterion.samples.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compensated_sum_keeps_small_terms() {
        let mut sum = CompensatedSum::default();
        let mut plain = 1.0f64;
        sum.add(1.0);
        for _ in 0..1000 {
            sum.add(1e-17);
            plain += 1e-17;
        }
        sum.add(-1.0);
        plain -= 1.0;
        // The compensation itself is a sum of 1000 terms: its rounding is about 1000 ulp
        // of 1e-14, a relative 1e-13.
        let tolerance = 1e-12 * 1e-14;
        println!(
            "1 + 1000 * 1e-17 - 1 = {:e} (expected 1e-14, tolerance {tolerance:e}); the plain sum gives {plain:e}",
            sum.value()
        );
        assert!((sum.value() - 1e-14).abs() < tolerance);
        assert_eq!(plain, 0.0);
    }
}
