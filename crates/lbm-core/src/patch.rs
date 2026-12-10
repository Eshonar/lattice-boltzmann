//! 4x4x4 patch indexing and the fixed push table (`docs/spec/layout.md`).

use crate::lattice::{C, Q};

/// Cells along one edge of a patch.
pub const PATCH_N: usize = 4;
/// Cells in a patch.
pub const PATCH_CELLS: usize = PATCH_N * PATCH_N * PATCH_N;
/// Neighbour slots per patch, including the patch itself.
pub const NBR: usize = 27;
/// Neighbour slot of the patch itself.
pub const NBR_SELF: usize = 13;
/// Macroscopic components per cell: density deviation and velocity.
pub const MACRO: usize = 4;

/// Cell flag: fluid.
pub const FLAG_FLUID: u8 = 0;
/// Cell flag: not computed; values sent to it are dropped.
pub const FLAG_INACTIVE: u8 = 255;

/// True for a solid cell (flags `1..=254`).
pub const fn is_solid(flag: u8) -> bool {
    flag != FLAG_FLUID && flag != FLAG_INACTIVE
}

/// Row of the wall-velocity table used by a solid cell. Row 0 is the wall at rest.
pub const fn wall_index(flag: u8) -> usize {
    (flag - 1) as usize
}

/// Cell index inside a patch from coordinates in `0..4`.
pub const fn cell_index(x: usize, y: usize, z: usize) -> usize {
    x + PATCH_N * y + PATCH_N * PATCH_N * z
}

/// Coordinates of a cell index.
pub const fn cell_coords(c: usize) -> [usize; 3] {
    [c % PATCH_N, (c / PATCH_N) % PATCH_N, c / (PATCH_N * PATCH_N)]
}

/// Neighbour slot of the patch offset `(dx, dy, dz)`, each in `-1..=1`.
pub const fn nbr_index(dx: i32, dy: i32, dz: i32) -> usize {
    ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1)) as usize
}

/// Offset into a distribution buffer.
pub const fn f_index(patch: usize, q: usize, cell: usize) -> usize {
    (patch * Q + q) * PATCH_CELLS + cell
}

/// Offset into a macroscopic buffer; `k = 0` is the density deviation, `1..=3` the velocity.
pub const fn macro_index(patch: usize, k: usize, cell: usize) -> usize {
    (patch * MACRO + k) * PATCH_CELLS + cell
}

/// Where a cell sends its post-collision value for one direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PushTarget {
    /// Neighbour slot of the destination patch (`NBR_SELF` when it stays in the patch).
    pub nbr: u8,
    /// Destination cell index inside that patch.
    pub cell: u8,
}

/// `PUSH[cell][q]`: destination of direction `q` leaving `cell`.
pub const PUSH: [[PushTarget; Q]; PATCH_CELLS] = {
    let mut t = [[PushTarget { nbr: 0, cell: 0 }; Q]; PATCH_CELLS];
    let mut c = 0;
    while c < PATCH_CELLS {
        let xyz = cell_coords(c);
        let mut q = 0;
        while q < Q {
            let mut off = [0i32; 3];
            let mut dst = [0usize; 3];
            let mut a = 0;
            while a < 3 {
                let v = xyz[a] as i32 + C[q][a];
                if v < 0 {
                    off[a] = -1;
                    dst[a] = PATCH_N - 1;
                } else if v >= PATCH_N as i32 {
                    off[a] = 1;
                    dst[a] = 0;
                } else {
                    dst[a] = v as usize;
                }
                a += 1;
            }
            t[c][q] = PushTarget {
                nbr: nbr_index(off[0], off[1], off[2]) as u8,
                cell: cell_index(dst[0], dst[1], dst[2]) as u8,
            };
            q += 1;
        }
        c += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::OPP;

    #[test]
    fn cell_index_round_trips() {
        for c in 0..PATCH_CELLS {
            let [x, y, z] = cell_coords(c);
            assert_eq!(cell_index(x, y, z), c);
        }
    }

    #[test]
    fn push_table_is_a_bijection_per_direction() {
        // On a single periodic patch (every neighbour slot is the patch itself) each
        // direction must permute the 64 cells.
        for q in 0..Q {
            let mut seen = [false; PATCH_CELLS];
            for c in 0..PATCH_CELLS {
                let t = PUSH[c][q];
                assert!(!seen[t.cell as usize]);
                seen[t.cell as usize] = true;
            }
        }
    }

    #[test]
    fn push_then_opposite_returns_home() {
        for c in 0..PATCH_CELLS {
            for q in 0..Q {
                let t = PUSH[c][q];
                let back = PUSH[t.cell as usize][OPP[q]];
                assert_eq!(back.cell as usize, c);
                // the patch offsets cancel
                assert_eq!(t.nbr as usize + back.nbr as usize, 2 * NBR_SELF);
            }
        }
    }

    #[test]
    fn interior_cells_stay_in_the_patch() {
        for z in 1..3 {
            for y in 1..3 {
                for x in 1..3 {
                    for q in 0..Q {
                        assert_eq!(PUSH[cell_index(x, y, z)][q].nbr as usize, NBR_SELF);
                    }
                }
            }
        }
    }
}
