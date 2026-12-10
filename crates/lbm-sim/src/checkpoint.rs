//! What a checkpoint of the solver holds, and how a run continues from one.
//!
//! | section | type | content |
//! | --- | --- | --- |
//! | `topology` | `u8` | `Topology::to_bytes` of the padded box: patch numbering of every buffer |
//! | `level<l>/f` | `u64` | raw slots of `F_src` of level `l`: the pre-collision deviations at the checkpoint's step |
//! | `level<l>/flags` | `u8` | cell flags of level `l` |
//! | `level<l>/pml` | `f64` | time integrals of the matched layers of level `l` (`docs/spec/boundary.md` 8.1), 12 a cell in the order of the level's matched-layer cells; only levels with matched layers |
//! | `config.toml` | text | the configuration in effect, runtime changes included |
//!
//! The header carries the step and the time (bit for bit), and as metadata the storage
//! format, the time step, the buffer convention, whether the state had diverged, and the
//! commanded velocities with their transitions (`crate::ramp`): the polynomial of each
//! value, where it is going, at which step it started and how long it takes, as the bits
//! of the numbers. `gpu_patches` is the cut of every level between the two devices when
//! they shared the grid; a run on both devices continues with it, and it has no part in
//! the result.
//!
//! This is all a bit-identical continuation needs with two distribution buffers: phase (a)
//! recomputes M from `F_src`, and every slot of `F_dst` that a later step reads is written
//! first, by a fluid neighbour or by the bounce-back of the cell itself; the time integrals
//! of the matched layers are the only other state a step carries. Neighbour tables
//! and the wall-velocity table are rebuilt from the topology and the configuration. The
//! flags are rebuilt too; the stored ones are compared with them so that a checkpoint is
//! not continued with other boundaries.

use std::path::Path;

use lbm_io::{CheckpointInfo, CheckpointReader, CheckpointStore, Config};
use lbm_kernels::Storage;
use serde_json::json;

use crate::error::SimError;
use crate::ramp::Commands;
use crate::sim::Simulation;

/// Version of the section layout described above.
pub const CONTENT_VERSION: u64 = 3;

/// Name of the buffer convention: two buffers, the checkpoint holds `F_src`.
const BUFFERS: &str = "two_buffer_f_src";

fn storage_json(storage: Storage) -> serde_json::Value {
    match storage {
        Storage::Fp64 => json!({ "format": "fp64", "frac_bits": 0 }),
        Storage::Fx64 { frac } => json!({ "format": "fx64", "frac_bits": frac }),
    }
}

impl Simulation {
    /// Writes the current state through `store`: temporary file, flush, rename, pointer
    /// file, rotation down to `checkpoint.keep` files. `diverged` marks a state that is
    /// kept for inspection only: it is not continued from and removes no older file.
    pub fn write_checkpoint(
        &mut self,
        store: &CheckpointStore,
        config: &Config,
        diverged: bool,
    ) -> Result<CheckpointInfo, SimError> {
        self.sync_distributions()?;
        let meta = json!({
            "writer": "lbm-sim",
            "content": CONTENT_VERSION,
            "case": config.case.name,
            "levels": self.levels.len(),
            "buffers": BUFFERS,
            "storage": storage_json(self.storage),
            "dt0": self.units.dt0,
            "dt0_bits": format!("{:016x}", self.units.dt0.to_bits()),
            "patches": self.levels.iter().map(|l| l.host.n_patches()).collect::<Vec<_>>(),
            "fluid_cells": self.levels.iter().map(|l| l.fluid_cells).collect::<Vec<_>>(),
            "owner": self.owner.name(),
            "gpu_patches": (0..self.levels.len()).map(|l| self.split(l)).collect::<Vec<_>>(),
            "diverged": diverged,
            "commands": self.commands.to_json(),
            "boundary_counters": (0..self.levels.len())
                .map(|l| self.boundary_counters(l).map(|c| c.to_json()))
                .collect::<Vec<_>>(),
            // the force the stored distributions of each level carry (docs/spec/force.md 3)
            "force_prev": self.levels.iter().map(|l| force_bits(&l.force_prev)).collect::<Vec<_>>(),
        });
        let mut writer = store.begin(self.step, self.time(), meta)?;
        writer.write("topology", &self.grid.topology().to_bytes())?;
        for (index, level) in self.levels.iter().enumerate() {
            writer.write(&format!("level{index}/f"), level.host.f_src_bits())?;
            writer.write(&format!("level{index}/flags"), level.host.flags())?;
        }
        for index in 0..self.levels.len() {
            if let Some(values) = self.pml_state(index)? {
                writer.write(&format!("level{index}/pml"), &values)?;
            }
        }
        writer.write_text("config.toml", &config.to_toml_string()?)?;
        // A diverged state must not push the last good checkpoint out of the directory.
        let keep = if diverged {
            usize::MAX
        } else {
            config.checkpoint.keep as usize
        };
        Ok(store.commit(writer, keep)?)
    }

    /// Replaces the state by the checkpoint at `path`. The simulation must have been
    /// built from a configuration with the same grid, boundaries, storage format and time
    /// step; anything else is refused and leaves the state untouched. Runtime keys may
    /// differ: a wall velocity other than the one the checkpoint was heading for is
    /// approached from this step on.
    pub fn restore(&mut self, path: &Path) -> Result<(), SimError> {
        let mismatch = |reason: String| SimError::CheckpointMismatch {
            path: path.to_path_buf(),
            reason,
        };
        let mut reader = CheckpointReader::open(path)?;
        let meta = reader.meta().clone();
        if meta["writer"] != "lbm-sim" || meta["content"] != CONTENT_VERSION {
            return Err(mismatch(format!(
                "written by `{}` with content version {}, this build reads lbm-sim version {CONTENT_VERSION}",
                meta["writer"], meta["content"]
            )));
        }
        if meta["diverged"] == true {
            return Err(mismatch(
                "it holds a state that had diverged; delete the file to continue from the checkpoint before it"
                    .into(),
            ));
        }
        if meta["buffers"] != BUFFERS {
            return Err(mismatch(format!("buffer convention {}", meta["buffers"])));
        }
        if meta["storage"] != storage_json(self.storage) {
            return Err(mismatch(format!(
                "its distributions are stored as {}, the configuration asks for {}",
                meta["storage"],
                storage_json(self.storage)
            )));
        }
        let dt0_bits = format!("{:016x}", self.units.dt0.to_bits());
        if meta["dt0_bits"] != dt0_bits.as_str() {
            return Err(mismatch(format!(
                "its time step is {} s, the configuration gives {} s",
                meta["dt0"], self.units.dt0
            )));
        }
        let Some(commands) = Commands::from_json(&meta["commands"]) else {
            return Err(mismatch(
                "the commanded velocities in its header cannot be read".into(),
            ));
        };
        // the force the stored distributions of each level carry (docs/spec/force.md 3): the
        // header's, or for a file without it the commanded one of the step before, then zero
        let step = reader.step();
        let accel_before = match step {
            0 => [0.0; 3],
            s => self.units.velocity_to_lattice(commands.frame_increment(s - 1)),
        };
        let mut notes = Vec::new();
        let mut force_prev = Vec::with_capacity(self.levels.len());
        for l in 0..self.levels.len() {
            let stored = match meta.get("force_prev") {
                None => None,
                Some(v) => match v.get(l) {
                    Some(f) => Some(f),
                    None => return Err(mismatch(format!("its header holds no body force for level {l}"))),
                },
            };
            let commanded = lbm_kernels::force::Force::uniform(accel_before).at_level(l);
            force_prev.push(
                checkpoint_force_prev(stored, &commanded, &format!("level {l}"), &mut notes).map_err(mismatch)?,
            );
        }
        if reader.read_vec::<u8>("topology")? != self.grid.topology().to_bytes() {
            return Err(mismatch(
                "the grid differs (domain size, cell size or periodicity)".into(),
            ));
        }
        for (index, level) in self.levels.iter().enumerate() {
            if reader.read_vec::<u8>(&format!("level{index}/flags"))? != level.host.flags() {
                return Err(mismatch(format!(
                    "the cell flags of level {index} differ (boundary conditions)"
                )));
            }
            let stored = reader.section(&format!("level{index}/f"))?.count;
            if stored != level.host.f_src_bits().len() as u64 {
                return Err(mismatch(format!(
                    "level {index} holds {stored} distribution slots, the grid has {}",
                    level.host.f_src_bits().len()
                )));
            }
        }
        // The time integrals of the matched layers: a continuation needs them bit for bit.
        for index in 0..self.levels.len() {
            let name = format!("level{index}/pml");
            let wanted = self.pml_len(index) as u64;
            let stored = if reader.has_section(&name) {
                reader.section(&name)?.count
            } else {
                0
            };
            if stored != wanted {
                return Err(mismatch(if wanted == 0 {
                    format!("level {index} has matched layers in it, the configuration has none")
                } else if stored == 0 {
                    format!(
                        "level {index} holds no time integrals of matched layers, the configuration has them"
                    )
                } else {
                    format!(
                        "level {index} holds {stored} time integrals of matched layers, the configuration has {wanted}"
                    )
                }));
            }
        }
        // Everything was checked; from here on the state is replaced.
        self.flush()?;
        // The cut the load balancing had found. Only where both runs share the grid.
        for level in 0..self.levels.len() {
            if let (Some(now), Some(then)) =
                (self.split(level), meta["gpu_patches"][level].as_i64())
            {
                self.move_split(level, then - now as i64)?;
            }
        }
        for (index, level) in self.levels.iter_mut().enumerate() {
            reader.read_into(&format!("level{index}/f"), level.host.f_src_bits_mut())?;
        }
        self.adopt_host_distributions(reader.step())?;
        for index in 0..self.levels.len() {
            if self.pml_len(index) > 0 {
                let values = reader.read_vec::<f64>(&format!("level{index}/pml"))?;
                self.set_pml_state(index, Some(&values))?;
            }
        }
        for (level, f) in self.levels.iter_mut().zip(force_prev) {
            level.force_prev = f;
        }
        self.notes.extend(notes);
        // The transitions go on where they were. A target that the configuration has
        // changed since is approached from the value reached, starting at this step, as
        // if the change had been made at run time.
        self.commands = commands;
        self.retarget_walls();
        // the counters of the open boundaries go on too; a file without them starts them
        // anew
        let mut missing = false;
        for level in 0..self.levels.len() {
            if self.boundary_counters(level).is_none() {
                continue;
            }
            match crate::open::BoundaryCounters::from_json(&meta["boundary_counters"][level]) {
                Some(counters) => self.set_boundary_counters(level, counters),
                None => missing = true,
            }
        }
        if missing {
            self.reset_boundary_counters()?;
        }
        Ok(())
    }
}

// ==================== body force in checkpoints: begin (docs/spec/force.md 3)
/// The 24 coefficients of a force descriptor (`a0`, `g`, `x0`, `m`) as the hex bits of each
/// f64: how a checkpoint header keeps the force its stored distributions carry.
pub(crate) fn force_bits(f: &lbm_kernels::force::Force) -> serde_json::Value {
    let mut v: Vec<f64> = Vec::with_capacity(24);
    v.extend(f.a0);
    f.g.iter().for_each(|r| v.extend(r));
    v.extend(f.x0);
    f.m.iter().for_each(|r| v.extend(r));
    serde_json::Value::Array(v.into_iter().map(|x| format!("{:016x}", x.to_bits()).into()).collect())
}

/// The descriptor [`force_bits`] wrote; `None` when `v` is not 24 hex values.
pub(crate) fn force_of_bits(v: &serde_json::Value) -> Option<lbm_kernels::force::Force> {
    let a = v.as_array()?;
    if a.len() != 24 {
        return None;
    }
    let mut x = [0.0f64; 24];
    for (k, e) in a.iter().enumerate() {
        x[k] = f64::from_bits(u64::from_str_radix(e.as_str()?, 16).ok()?);
    }
    let m3 = |o: usize| [[x[o], x[o + 1], x[o + 2]], [x[o + 3], x[o + 4], x[o + 5]], [x[o + 6], x[o + 7], x[o + 8]]];
    Some(lbm_kernels::force::Force { a0: [x[0], x[1], x[2]], g: m3(3), x0: [x[12], x[13], x[14]], m: m3(15) })
}

/// The force the stored distributions of a checkpoint carry (docs/spec/force.md 3): the
/// header's `stored` when it has one (a value other than `commanded`, the one the commands
/// give for the step before, is used and reported in `notes`); for a file written before the
/// key existed `commanded`, which must then be zero (the two forms are the same bits only
/// then). `what` names the level in the messages.
pub(crate) fn checkpoint_force_prev(
    stored: Option<&serde_json::Value>,
    commanded: &lbm_kernels::force::Force,
    what: &str,
    notes: &mut Vec<String>,
) -> Result<lbm_kernels::force::Force, String> {
    match stored {
        Some(v) => {
            let Some(f) = force_of_bits(v) else {
                return Err(format!("its header holds no force descriptor of 24 values for {what}"));
            };
            if force_bits(&f) != force_bits(commanded) {
                notes.push(format!(
                    "the checkpoint's stored distributions carry the body force a0 = {:?} of {what}, the commands give a0 = {:?} for the step before; the run continues with the checkpoint's (docs/spec/force.md 3)",
                    f.a0, commanded.a0
                ));
            }
            Ok(f)
        }
        None => {
            if force_bits(commanded) != force_bits(&lbm_kernels::force::Force::NONE) {
                return Err(format!(
                    "it was written before the body force was split in half steps (no force_prev in its header) and the commands give a body force a0 = {:?} for the step before at {what}; such a file continues only where the previous step has no force (docs/spec/force.md 3)",
                    commanded.a0
                ));
            }
            Ok(*commanded)
        }
    }
}
// ==================== body force in checkpoints: end
