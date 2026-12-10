//! The cells that receive the initial state: the cell centres of one refinement level.
//!
//! A target is a list of integer cell coordinates with a cell size, a flag per cell and an
//! optional period per axis. It carries no patch structure, so a dense box, a list of 4x4x4
//! patches and a ghost layer are all described the same way. Gradients are taken on this
//! grid with the central differences of `docs/spec/collision.md` section 7.

use lbm_core::{
    FLAG_FLUID, FLAG_INACTIVE, PATCH_CELLS, PATCH_N, cell_coords, is_solid, wall_index,
};
use rayon::prelude::*;

use crate::error::InitError;
use crate::reconstruct::Gradients;

/// Marks a missing neighbour in [`Topology`].
pub const NONE: u32 = u32::MAX;

/// Largest cell coordinate magnitude a target can hold.
const COORD_LIMIT: i32 = 1 << 20;

/// Target cells of one level.
#[derive(Clone, Debug)]
pub struct Target {
    /// Position of the corner of cell `(0, 0, 0)`, in the length unit of the source after
    /// its coordinate transform (metres).
    pub origin: [f64; 3],
    /// Edge length of a cell in the same unit.
    pub dx: f64,
    /// Integer coordinates of every cell; the centre of cell `c` is
    /// `origin + (c + 1/2) dx`.
    pub cells: Vec<[i32; 3]>,
    /// Flag of every cell as in `docs/spec/layout.md` section 5: 0 fluid, 1..=254 solid with
    /// wall-table row `flag - 1`, 255 inactive.
    pub flags: Vec<u8>,
    /// Wall-velocity table in lattice units. Row 0 is the wall at rest.
    pub walls: Vec<[f64; 3]>,
    /// Number of cells after which the grid repeats along each axis, if it does.
    pub periodic: [Option<i32>; 3],
}

impl Target {
    /// A dense box of fluid cells ordered `x + nx (y + ny z)`, the order of
    /// `lbm_ref::Sim`.
    pub fn dense_box(n: [usize; 3], origin: [f64; 3], dx: f64, periodic: [bool; 3]) -> Self {
        let mut cells = Vec::with_capacity(n[0] * n[1] * n[2]);
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    cells.push([x as i32, y as i32, z as i32]);
                }
            }
        }
        let flags = vec![FLAG_FLUID; cells.len()];
        Target {
            origin,
            dx,
            cells,
            flags,
            walls: vec![[0.0; 3]],
            periodic: [0, 1, 2].map(|a| periodic[a].then_some(n[a] as i32)),
        }
    }

    /// The cells of a list of 4x4x4 patches, 64 per patch in the order of
    /// `lbm_core::cell_index`. `patch_origins` holds the cell coordinates of the first cell
    /// of each patch; every cell is fluid until the caller sets `flags`.
    pub fn from_patches(patch_origins: &[[i32; 3]], origin: [f64; 3], dx: f64) -> Self {
        let mut cells = Vec::with_capacity(patch_origins.len() * PATCH_CELLS);
        for p in patch_origins {
            for c in 0..PATCH_CELLS {
                let [x, y, z] = cell_coords(c);
                cells.push([p[0] + x as i32, p[1] + y as i32, p[2] + z as i32]);
            }
        }
        debug_assert_eq!(PATCH_N * PATCH_N * PATCH_N, PATCH_CELLS);
        let flags = vec![FLAG_FLUID; cells.len()];
        Target {
            origin,
            dx,
            cells,
            flags,
            walls: vec![[0.0; 3]],
            periodic: [None; 3],
        }
    }

    /// Number of cells.
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// True when there are no cells.
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Centre of cell `i`.
    pub fn center(&self, i: usize) -> [f64; 3] {
        let c = self.cells[i];
        [0, 1, 2].map(|a| self.origin[a] + (f64::from(c[a]) + 0.5) * self.dx)
    }

    /// True when cell `i` is fluid.
    pub fn is_fluid(&self, i: usize) -> bool {
        self.flags[i] == FLAG_FLUID
    }

    /// Checks the shape of the data.
    pub fn validate(&self) -> Result<(), InitError> {
        let bad = |reason: String| Err(InitError::BadTarget(reason));
        if self.dx.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !self.dx.is_finite() {
            return bad(format!("cell size {} is not a positive number", self.dx));
        }
        if self.origin.iter().any(|v| !v.is_finite()) {
            return bad("origin is not finite".to_string());
        }
        if self.flags.len() != self.cells.len() {
            return bad(format!(
                "{} flags for {} cells",
                self.flags.len(),
                self.cells.len()
            ));
        }
        if self.cells.len() >= NONE as usize {
            return bad(format!(
                "{} cells exceed the limit of 2^32 - 2",
                self.cells.len()
            ));
        }
        for (a, period) in self.periodic.iter().enumerate() {
            if let Some(n) = period
                && *n <= 0
            {
                return bad(format!("period {n} along axis {a} is not positive"));
            }
        }
        for (i, c) in self.cells.iter().enumerate() {
            if c.iter().any(|v| v.abs() >= COORD_LIMIT) {
                return bad(format!("cell {i} at {c:?} lies outside +-2^20"));
            }
            let flag = self.flags[i];
            if is_solid(flag) && wall_index(flag) >= self.walls.len() {
                return bad(format!(
                    "cell {i} has flag {flag} but the wall table has {} rows",
                    self.walls.len()
                ));
            }
        }
        Ok(())
    }

    fn key(&self, c: [i32; 3]) -> u64 {
        let mut key = 0u64;
        for a in 0..3 {
            let v = match self.periodic[a] {
                Some(n) => c[a].rem_euclid(n),
                None => c[a],
            };
            key = (key << 21) | (v + COORD_LIMIT) as u64;
        }
        key
    }

    /// Finds the six axis neighbours of every cell.
    pub fn topology(&self) -> Result<Topology, InitError> {
        self.validate()?;
        let mut sorted: Vec<(u64, u32)> = self
            .cells
            .par_iter()
            .enumerate()
            .map(|(i, c)| (self.key(*c), i as u32))
            .collect();
        sorted.par_sort_unstable();
        if let Some(w) = sorted.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(InitError::BadTarget(format!(
                "cells {} and {} have the same coordinates {:?}",
                w[0].1, w[1].1, self.cells[w[0].1 as usize]
            )));
        }
        let find = |c: [i32; 3]| -> u32 {
            if !self.in_range(c) {
                return NONE;
            }
            let key = self.key(c);
            match sorted.binary_search_by_key(&key, |e| e.0) {
                Ok(at) => sorted[at].1,
                Err(_) => NONE,
            }
        };
        let neighbors = self
            .cells
            .par_iter()
            .map(|c| {
                let mut out = [NONE; 6];
                for a in 0..3 {
                    for (s, d) in [-1, 1].into_iter().enumerate() {
                        let mut n = *c;
                        n[a] += d;
                        out[2 * a + s] = find(n);
                    }
                }
                out
            })
            .collect();
        Ok(Topology { neighbors, sorted })
    }

    /// True when the coordinates fit the key of [`Target::key`] (after wrapping).
    fn in_range(&self, c: [i32; 3]) -> bool {
        (0..3).all(|a| self.periodic[a].is_some() || c[a].abs() < COORD_LIMIT)
    }

    /// Fills `mac` of solid cells with zero density deviation and the wall velocity, as the
    /// macroscopic buffer of the solver holds them.
    pub fn set_solid_macros(&self, mac: &mut [[f64; 4]]) {
        for (i, m) in mac.iter_mut().enumerate() {
            let flag = self.flags[i];
            if is_solid(flag) {
                let w = self.walls[wall_index(flag)];
                *m = [0.0, w[0], w[1], w[2]];
            }
        }
    }

    /// Velocity and density gradients of cell `i` from the macroscopic values
    /// `mac[cell] = [drho, u_x, u_y, u_z]` (collision spec section 7). Solid cells of `mac`
    /// must hold their wall velocity.
    pub fn gradient(&self, topology: &Topology, mac: &[[f64; 4]], i: usize) -> Gradients {
        let mut g = Gradients::default();
        let center = mac[i];
        // 0 fluid, 1 solid, 2 missing
        let kind = |n: u32| -> u8 {
            if n == NONE {
                return 2;
            }
            let flag = self.flags[n as usize];
            if flag == FLAG_FLUID {
                0
            } else if flag == FLAG_INACTIVE {
                2
            } else {
                1
            }
        };
        for a in 0..3 {
            let (nm, np) = (
                topology.neighbors[i][2 * a],
                topology.neighbors[i][2 * a + 1],
            );
            let (km, kp) = (kind(nm), kind(np));
            if km == 2 || kp == 2 {
                continue;
            }
            let (m, p) = (mac[nm as usize], mac[np as usize]);
            for b in 0..3 {
                let (um, uc, up) = (m[1 + b], center[1 + b], p[1 + b]);
                g.u[a][b] = match (km, kp) {
                    (0, 0) => 0.5 * (up - um),
                    (1, 0) => -(4.0 / 3.0) * um + uc + up / 3.0,
                    (0, 1) => (4.0 / 3.0) * up - uc - um / 3.0,
                    _ => up - um,
                };
            }
            let rm = if km == 1 { center[0] } else { m[0] };
            let rp = if kp == 1 { center[0] } else { p[0] };
            g.rho[a] = 0.5 * (rp - rm);
        }
        g
    }

    /// [`Target::gradient`] of every cell; non-fluid cells get zero gradients.
    pub fn gradients(&self, topology: &Topology, mac: &[[f64; 4]]) -> Vec<Gradients> {
        (0..self.len())
            .into_par_iter()
            .map(|i| {
                if self.is_fluid(i) {
                    self.gradient(topology, mac, i)
                } else {
                    Gradients::default()
                }
            })
            .collect()
    }
}

/// Axis neighbours of the cells of a [`Target`].
#[derive(Clone, Debug)]
pub struct Topology {
    /// `neighbors[cell][2 * axis + side]`, side 0 towards minus and 1 towards plus;
    /// [`NONE`] where the target has no cell.
    pub neighbors: Vec<[u32; 6]>,
    /// Cell keys in increasing order with the cell index of each.
    sorted: Vec<(u64, u32)>,
}

impl Topology {
    /// Index of the cell of `target` with the integer coordinates `c` (wrapped along
    /// periodic axes), if the target has it. `target` must be the one this topology was
    /// built from.
    pub fn find(&self, target: &Target, c: [i32; 3]) -> Option<usize> {
        if !target.in_range(c) {
            return None;
        }
        let key = target.key(c);
        self.sorted
            .binary_search_by_key(&key, |e| e.0)
            .ok()
            .map(|at| self.sorted[at].1 as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_box_neighbours_wrap_only_along_periodic_axes() {
        let t = Target::dense_box([4, 3, 2], [0.0; 3], 0.5, [true, false, true]);
        let topo = t.topology().unwrap();
        let idx = |x: usize, y: usize, z: usize| (x + 4 * (y + 3 * z)) as u32;
        assert_eq!(topo.neighbors[idx(0, 0, 0) as usize][0], idx(3, 0, 0));
        assert_eq!(topo.neighbors[idx(3, 1, 1) as usize][1], idx(0, 1, 1));
        assert_eq!(topo.neighbors[idx(1, 0, 0) as usize][2], NONE);
        assert_eq!(topo.neighbors[idx(1, 2, 0) as usize][3], NONE);
        assert_eq!(topo.neighbors[idx(1, 1, 0) as usize][4], idx(1, 1, 1));
        assert_eq!(topo.neighbors[idx(1, 1, 1) as usize][5], idx(1, 1, 0));
        assert_eq!(t.center(idx(1, 2, 1) as usize), [0.75, 1.25, 0.75]);
    }

    #[test]
    fn duplicate_cells_are_rejected() {
        let mut t = Target::dense_box([2, 2, 1], [0.0; 3], 1.0, [false; 3]);
        t.cells[3] = t.cells[0];
        assert!(matches!(t.topology(), Err(InitError::BadTarget(_))));
    }

    #[test]
    fn patch_cells_follow_the_patch_order() {
        let t = Target::from_patches(&[[4, 0, -4]], [0.0; 3], 1.0);
        assert_eq!(t.len(), 64);
        assert_eq!(t.cells[lbm_core::cell_index(1, 2, 3)], [5, 2, -1]);
    }

    #[test]
    fn gradients_follow_section_7_at_walls_and_gaps() {
        // A line of five cells along x: solid, fluid, fluid, fluid, and nothing beyond.
        let mut t = Target::dense_box([4, 1, 1], [0.0; 3], 1.0, [false; 3]);
        t.walls.push([0.0, 0.3, 0.0]);
        t.flags[0] = 2;
        let topo = t.topology().unwrap();
        // u_y(x) = 0.3 + 0.2 s - 0.05 s^2 with s the distance from the wall face at x = 1.
        let prof = |s: f64| 0.3 + 0.2 * s - 0.05 * s * s;
        let mut mac = vec![[0.0; 4]; 4];
        for (i, m) in mac.iter_mut().enumerate().skip(1) {
            *m = [0.01 * i as f64, 0.0, prof(i as f64 - 0.5), 0.0];
        }
        t.set_solid_macros(&mut mac);
        assert_eq!(mac[0], [0.0, 0.0, 0.3, 0.0]);
        let g1 = t.gradient(&topo, &mac, 1);
        let exact = 0.2 - 0.1 * 0.5;
        println!(
            "one-sided wall gradient {} (exact {exact}, tolerance 1e-15)",
            g1.u[0][1]
        );
        assert!((g1.u[0][1] - exact).abs() < 1e-15);
        // The solid neighbour counts with the cell's own density.
        assert!((g1.rho[0] - 0.5 * (0.02 - 0.01)).abs() < 1e-17);
        let g2 = t.gradient(&topo, &mac, 2);
        assert!((g2.u[0][1] - 0.5 * (prof(2.5) - prof(0.5))).abs() < 1e-16);
        // The last cell has no neighbour on the plus side: zero along x.
        let g3 = t.gradient(&topo, &mac, 3);
        assert_eq!(g3.u[0], [0.0; 3]);
        assert_eq!(g3.rho[0], 0.0);
        // No cells along y and z either.
        assert_eq!(g2.u[1], [0.0; 3]);
    }
}
