//! The grid of a run: the patch topology of `lbm-mesh` and where its patches lie in space.
//!
//! The box of patches that covers the domain is extended by one layer of patches outside
//! every non-periodic face. Those patches hold the boundary cells of the domain
//! ([`crate::boundary`]); the patches inside tile the domain exactly, so a face of the
//! domain is always a patch face.
//!
//! Buffers are kept per level and indexed by the position of a patch inside its level
//! (`docs/spec/layout.md`). Milestone 3 builds one level; nothing here assumes it.

use std::ops::Range;

use lbm_core::{PATCH_N, cell_coords, cell_index};
use lbm_io::{Config, PatchGeom};
use lbm_mesh::{Domain, PatchKey, Topology};

use crate::error::SimError;

/// Topology and geometry of the patches of a run.
#[derive(Clone, Debug)]
pub struct Grid {
    topology: Topology,
    /// Boundary patch layers below the domain along each axis: 1 where the axis is not
    /// periodic, 0 where it is. The same number lies above the domain.
    pad: [u32; 3],
    /// Level-0 cells of the domain along each axis.
    cells: [usize; 3],
    /// Corner of the domain with the smallest coordinates, in m.
    min: [f64; 3],
    dx0: f64,
    /// Every patch in global index order.
    geoms: Vec<PatchGeom>,
}

impl Grid {
    /// The uniform level-0 grid of `config` with its boundary patch layers.
    pub fn from_config(config: &Config) -> Result<Grid, SimError> {
        let cells = config.level0_cells();
        let periodic = config.domain.periodic;
        let mut pad = [0u32; 3];
        let mut n0 = [0u32; 3];
        for a in 0..3 {
            let n = cells[a];
            if n == 0
                || !n.is_multiple_of(PATCH_N as u64)
                || n / PATCH_N as u64 > u64::from(u32::MAX / 2)
            {
                return Err(SimError::Invalid(format!(
                    "the domain is {n} cells of dx0 wide along axis {a}: it must be a positive whole number of {PATCH_N}-cell patches"
                )));
            }
            pad[a] = u32::from(!periodic[a]);
            n0[a] = (n / PATCH_N as u64) as u32 + 2 * pad[a];
        }
        let topology = Topology::uniform(Domain::new(n0, periodic)?)?;
        Ok(Grid::assemble(
            topology,
            pad,
            cells.map(|n| n as usize),
            config.domain.min,
            config.domain.dx0,
        ))
    }

    fn assemble(
        topology: Topology,
        pad: [u32; 3],
        cells: [usize; 3],
        min: [f64; 3],
        dx0: f64,
    ) -> Grid {
        let mut geoms = Vec::with_capacity(topology.num_patches());
        for level in 0..topology.num_levels() {
            let dx = dx0 / (1u64 << level) as f64;
            for p in topology.level_range(level) {
                let key = topology.key(p);
                let origin = std::array::from_fn(|a| {
                    let first = (i64::from(pad[a]) << level) as f64;
                    min[a] + (f64::from(key.coords[a]) - first) * PATCH_N as f64 * dx
                });
                geoms.push(PatchGeom {
                    origin,
                    dx,
                    level: level as u8,
                });
            }
        }
        Grid {
            topology,
            pad,
            cells,
            min,
            dx0,
            geoms,
        }
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    pub fn num_levels(&self) -> usize {
        self.topology.num_levels()
    }

    /// Patches of `level`, boundary patches included: the length of its buffers in patches.
    pub fn level_patches(&self, level: usize) -> usize {
        self.topology.level_range(level).len()
    }

    /// The patches of `level` as global patch indices.
    pub fn level_range(&self, level: usize) -> Range<usize> {
        let r = self.topology.level_range(level);
        r.start as usize..r.end as usize
    }

    /// Position and size of the patches of `level`, in the order of its buffers.
    pub fn level_geoms(&self, level: usize) -> &[PatchGeom] {
        &self.geoms[self.level_range(level)]
    }

    /// Boundary patch layers below (and above) the domain along each axis.
    pub fn pad(&self) -> [u32; 3] {
        self.pad
    }

    /// Cells of the domain along each axis at `level`.
    pub fn cells(&self, level: usize) -> [usize; 3] {
        self.cells.map(|n| n << level)
    }

    /// Corner of the domain with the smallest coordinates, in m.
    pub fn min(&self) -> [f64; 3] {
        self.min
    }

    /// Cell size of `level` in m.
    pub fn dx(&self, level: usize) -> f64 {
        self.dx0 / (1u64 << level) as f64
    }

    /// Position of a cell in cells of its level, counted from the lower corner of the
    /// domain: `0..cells(level)[a]` inside the domain, negative or larger in the boundary
    /// patches. `patch` is the index inside the level.
    pub fn cell_position(&self, level: usize, patch: usize, cell: usize) -> [i64; 3] {
        let global = self.topology.level_range(level).start + patch as u32;
        let key = self.topology.key(global);
        let c = cell_coords(cell);
        std::array::from_fn(|a| {
            let first = i64::from(self.pad[a]) << level;
            (i64::from(key.coords[a]) - first) * PATCH_N as i64 + c[a] as i64
        })
    }

    /// The patch origins of `level` (`docs/spec/force.md` 2.4, 5.2): entry `3 p + a` is the
    /// patch coordinate of patch `p` along axis `a` in the domain frame of the level (the
    /// position of its first cell over the patch width; the pad below zero).
    pub fn level_origins(&self, level: usize) -> Vec<i32> {
        (0..self.level_patches(level))
            .flat_map(|p| self.cell_position(level, p, 0).map(|v| v.div_euclid(PATCH_N as i64) as i32))
            .collect()
    }

    /// How far a cell position lies outside the domain along each axis: 0 inside, `-k`
    /// in the k-th cell layer below the lower face, `+k` in the k-th layer above the
    /// upper face.
    pub fn outside(&self, level: usize, position: [i64; 3]) -> [i64; 3] {
        let n = self.cells(level);
        std::array::from_fn(|a| {
            if position[a] < 0 {
                position[a]
            } else if position[a] >= n[a] as i64 {
                position[a] - n[a] as i64 + 1
            } else {
                0
            }
        })
    }

    /// `(patch, cell)` of the cell at `position` (see [`Grid::cell_position`]), with the
    /// patch index inside the level; `None` when no patch of the level holds it.
    pub fn locate(&self, level: usize, position: [i64; 3]) -> Option<(usize, usize)> {
        let extent = self.topology.domain().extent(level as u8);
        let mut coords = [0u32; 3];
        let mut cell = [0usize; 3];
        for a in 0..3 {
            let shifted = position[a] + (i64::from(self.pad[a]) << level) * PATCH_N as i64;
            if shifted < 0 || shifted >= i64::from(extent[a]) * PATCH_N as i64 {
                return None;
            }
            coords[a] = (shifted / PATCH_N as i64) as u32;
            cell[a] = (shifted % PATCH_N as i64) as usize;
        }
        let key = PatchKey {
            level: level as u8,
            coords,
        };
        let global = self.topology.find(key)?;
        Some((
            (global - self.topology.level_range(level).start) as usize,
            cell_index(cell[0], cell[1], cell[2]),
        ))
    }
}
