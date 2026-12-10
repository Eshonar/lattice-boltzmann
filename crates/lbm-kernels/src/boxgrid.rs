//! A uniform box of patches for tests and benchmarks: fills the neighbour table and the flags
//! of a [`HostLevel`]. The real mesh comes from `lbm-mesh`; this stays small on purpose.

use lbm_core::{FLAG_FLUID, NBR, PATCH_CELLS, PATCH_N, cell_coords, cell_index, nbr_index};

use crate::cell;
use crate::error::KernelError;
use crate::ffi::NbrIx;
use crate::level::HostLevel;
use crate::params::Storage;

/// Boundary treatment of one axis of the box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisBc {
    /// The box wraps around.
    Periodic,
    /// The outermost cell layer at both ends is solid, so the walls sit on the faces between
    /// the first and second and between the last and second-to-last cell. `lo` and `hi` are
    /// rows of the wall-velocity table.
    Walls { lo: u8, hi: u8 },
}

/// A box of `np[0] x np[1] x np[2]` patches at one resolution.
#[derive(Clone, Debug)]
pub struct UniformBox {
    np: [usize; 3],
    bc: [AxisBc; 3],
    /// Patch index by lexicographic patch position `px + np[0] (py + np[1] pz)`.
    index: Vec<u32>,
    /// Patch position by patch index.
    coords: Vec<[u32; 3]>,
}

impl UniformBox {
    /// `morton` orders the patches along the Z curve as the real mesh does; otherwise they
    /// are in lexicographic order. The physics does not depend on the order.
    pub fn new(np: [usize; 3], bc: [AxisBc; 3], morton: bool) -> Result<Self, KernelError> {
        let total = np.iter().try_fold(1usize, |acc, &n| acc.checked_mul(n));
        let total = match total {
            Some(t) if t >= 1 && t <= i32::MAX as usize && np.iter().all(|&n| n < (1 << 20)) => t,
            _ => return Err(KernelError::invalid(format!("UniformBox: bad size {np:?}"))),
        };
        let mut coords = Vec::with_capacity(total);
        for pz in 0..np[2] {
            for py in 0..np[1] {
                for px in 0..np[0] {
                    coords.push([px as u32, py as u32, pz as u32]);
                }
            }
        }
        if morton {
            coords.sort_by_key(|c| morton_key(*c));
        }
        let mut index = vec![0u32; total];
        for (p, c) in coords.iter().enumerate() {
            index[c[0] as usize + np[0] * (c[1] as usize + np[1] * c[2] as usize)] = p as u32;
        }
        Ok(UniformBox {
            np,
            bc,
            index,
            coords,
        })
    }

    pub fn n_patches(&self) -> usize {
        self.coords.len()
    }

    /// Cells along each axis, solid wall layers included.
    pub fn n_cells(&self) -> [usize; 3] {
        self.np.map(|n| n * PATCH_N)
    }

    /// Patch index of a patch position.
    pub fn patch_at(&self, pos: [usize; 3]) -> usize {
        self.index[pos[0] + self.np[0] * (pos[1] + self.np[1] * pos[2])] as usize
    }

    /// `(patch, cell)` of a cell given by its position in the box.
    pub fn locate(&self, x: [usize; 3]) -> (usize, usize) {
        let p = self.patch_at([x[0] / PATCH_N, x[1] / PATCH_N, x[2] / PATCH_N]);
        (
            p,
            cell_index(x[0] % PATCH_N, x[1] % PATCH_N, x[2] % PATCH_N),
        )
    }

    /// Position in the box of cell `cell` of patch `patch`.
    pub fn position(&self, patch: usize, cell: usize) -> [usize; 3] {
        let pc = self.coords[patch];
        let cc = cell_coords(cell);
        [
            pc[0] as usize * PATCH_N + cc[0],
            pc[1] as usize * PATCH_N + cc[1],
            pc[2] as usize * PATCH_N + cc[2],
        ]
    }

    /// Flag of the cell at box position `x`: fluid, or the solid flag of the wall it is in.
    /// A cell in several walls takes the wall of the highest axis.
    pub fn flag_at(&self, x: [usize; 3]) -> u8 {
        let n = self.n_cells();
        let mut flag = FLAG_FLUID;
        for a in 0..3 {
            if let AxisBc::Walls { lo, hi } = self.bc[a] {
                if x[a] == 0 {
                    flag = lo + 1;
                } else if x[a] == n[a] - 1 {
                    flag = hi + 1;
                }
            }
        }
        flag
    }

    /// A level with this box's neighbour table and flags, zero deviations everywhere.
    pub fn build(&self, storage: Storage, wall_u: Vec<[f64; 3]>) -> Result<HostLevel, KernelError> {
        let mut level = HostLevel::new(self.n_patches(), storage, wall_u)?;
        let nbr = level.nbr_mut();
        for (p, pc) in self.coords.iter().enumerate() {
            for dz in -1..=1i32 {
                for dy in -1..=1i32 {
                    for dx in -1..=1i32 {
                        let d = [dx, dy, dz];
                        let mut pos = [0usize; 3];
                        let mut exists = true;
                        for a in 0..3 {
                            let v = pc[a] as i64 + d[a] as i64;
                            let n = self.np[a] as i64;
                            if (0..n).contains(&v) {
                                pos[a] = v as usize;
                            } else if self.bc[a] == AxisBc::Periodic {
                                pos[a] = v.rem_euclid(n) as usize;
                            } else {
                                exists = false;
                            }
                        }
                        nbr[p * NBR + nbr_index(dx, dy, dz)] = if exists {
                            self.patch_at(pos) as NbrIx
                        } else {
                            -1
                        };
                    }
                }
            }
        }
        let flags = level.flags_mut();
        for p in 0..self.n_patches() {
            for c in 0..PATCH_CELLS {
                flags[p * PATCH_CELLS + c] = self.flag_at(self.position(p, c));
            }
        }
        level.validate()?;
        Ok(level)
    }

    /// Sets every fluid cell of `F_src` to the equilibrium of the density and velocity that
    /// `field` returns for the cell's position in the box.
    pub fn init_equilibrium(
        &self,
        level: &mut HostLevel,
        field: impl Fn([usize; 3]) -> (f64, [f64; 3]),
    ) -> Result<(), KernelError> {
        if level.n_patches() != self.n_patches() {
            return Err(KernelError::invalid(
                "UniformBox: level has a different patch count",
            ));
        }
        for p in 0..self.n_patches() {
            for c in 0..PATCH_CELLS {
                if level.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let (rho, u) = field(self.position(p, c));
                level.set_cell_df(p, c, &cell::equilibrium(rho, u)?);
            }
        }
        Ok(())
    }
}

/// Bits of the three coordinates interleaved, x lowest.
fn morton_key(c: [u32; 3]) -> u64 {
    let mut key = 0u64;
    for bit in 0..21 {
        for (a, v) in c.iter().enumerate() {
            key |= (((*v as u64) >> bit) & 1) << (3 * bit + a);
        }
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_order_is_a_permutation_with_the_z_curve_start() {
        let b = UniformBox::new([3, 2, 5], [AxisBc::Periodic; 3], true).unwrap();
        let mut seen = vec![false; b.n_patches()];
        for pz in 0..5 {
            for py in 0..2 {
                for px in 0..3 {
                    let p = b.patch_at([px, py, pz]);
                    assert!(!seen[p]);
                    seen[p] = true;
                }
            }
        }
        assert_eq!(b.patch_at([0, 0, 0]), 0);
        assert_eq!(b.patch_at([1, 0, 0]), 1);
        assert_eq!(b.patch_at([0, 1, 0]), 2);
        assert_eq!(b.patch_at([1, 1, 0]), 3);
        assert_eq!(b.patch_at([0, 0, 1]), 4);
    }

    #[test]
    fn locate_and_position_are_inverse() {
        let b = UniformBox::new([2, 3, 2], [AxisBc::Periodic; 3], true).unwrap();
        for z in 0..8 {
            for y in 0..12 {
                for x in 0..8 {
                    let (p, c) = b.locate([x, y, z]);
                    assert_eq!(b.position(p, c), [x, y, z]);
                }
            }
        }
    }

    #[test]
    fn neighbours_wrap_or_end_at_walls() {
        let bc = [
            AxisBc::Periodic,
            AxisBc::Walls { lo: 0, hi: 1 },
            AxisBc::Periodic,
        ];
        let b = UniformBox::new([2, 2, 1], bc, false).unwrap();
        let level = b
            .build(Storage::Fp64, vec![[0.0; 3], [0.1, 0.0, 0.0]])
            .unwrap();
        let p = b.patch_at([0, 0, 0]);
        let nbr = |dx, dy, dz| level.nbr()[p * NBR + nbr_index(dx, dy, dz)];
        assert_eq!(nbr(0, 0, 0), p as NbrIx);
        assert_eq!(nbr(-1, 0, 0), b.patch_at([1, 0, 0]) as NbrIx); // periodic wrap in x
        assert_eq!(nbr(0, 0, 1), p as NbrIx); // one patch thick and periodic in z
        assert_eq!(nbr(0, -1, 0), -1); // wall axis ends
        assert_eq!(nbr(1, 1, 0), b.patch_at([1, 1, 0]) as NbrIx);
        let (pp, c) = b.locate([3, 0, 2]);
        assert_eq!(level.flags()[pp * PATCH_CELLS + c], 1);
        let (pp, c) = b.locate([3, 7, 2]);
        assert_eq!(level.flags()[pp * PATCH_CELLS + c], 2);
        let (pp, c) = b.locate([3, 1, 2]);
        assert_eq!(level.flags()[pp * PATCH_CELLS + c], FLAG_FLUID);
    }
}
