//! Patch identity, Morton codes, the level-0 box and the fixed direction tables.

use crate::error::MeshError;
use lbm_core::{NBR, NBR_SELF};

/// Bits per axis in a Morton code. Patch coordinates at every level must fit in this.
pub const COORD_BITS: u32 = 21;

/// Children of a patch.
pub const CHILDREN: usize = 8;

/// Spreads the low 21 bits of `v` so that two zero bits follow each source bit.
#[inline]
pub const fn spread3(v: u32) -> u64 {
    let mut x = (v as u64) & 0x001f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// Inverse of [`spread3`].
#[inline]
pub const fn compact3(m: u64) -> u32 {
    let mut x = m & 0x1249_2492_4924_9249;
    x = (x | (x >> 2)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x >> 4)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x >> 8)) & 0x001f_0000_ff00_00ff;
    x = (x | (x >> 16)) & 0x001f_0000_0000_ffff;
    x = (x | (x >> 32)) & 0x001f_ffff;
    x as u32
}

/// Morton code of integer coordinates: x in bit 0, y in bit 1, z in bit 2 of every triple.
#[inline]
pub const fn morton_encode(c: [u32; 3]) -> u64 {
    spread3(c[0]) | (spread3(c[1]) << 1) | (spread3(c[2]) << 2)
}

/// Coordinates of a Morton code.
#[inline]
pub const fn morton_decode(m: u64) -> [u32; 3] {
    [compact3(m), compact3(m >> 1), compact3(m >> 2)]
}

/// Offsets of the 27 neighbour slots, `n = (dx+1) + 3*(dy+1) + 9*(dz+1)`.
pub const NBR_OFFSETS: [[i32; 3]; NBR] = {
    let mut t = [[0i32; 3]; NBR];
    let mut n = 0;
    while n < NBR {
        t[n] = [
            (n % 3) as i32 - 1,
            ((n / 3) % 3) as i32 - 1,
            (n / 9) as i32 - 1,
        ];
        n += 1;
    }
    t
};

/// `CHILD_NBR[o][n] = (pn, co)`: the neighbour in slot `n` of the child in octant `o` is the
/// child in octant `co` of the parent's neighbour in slot `pn`.
pub const CHILD_NBR: [[(u8, u8); NBR]; CHILDREN] = {
    let mut t = [[(0u8, 0u8); NBR]; CHILDREN];
    let mut o = 0;
    while o < CHILDREN {
        let mut n = 0;
        while n < NBR {
            let mut pn = 0usize;
            let mut co = 0usize;
            let mut a = 0;
            let mut stride = 1;
            while a < 3 {
                let s = ((o >> a) & 1) as i32 + NBR_OFFSETS[n][a];
                let shift = if s < 0 {
                    -1
                } else if s > 1 {
                    1
                } else {
                    0
                };
                pn += ((shift + 1) as usize) * stride;
                co |= ((s & 1) as usize) << a;
                stride *= 3;
                a += 1;
            }
            t[o][n] = (pn as u8, co as u8);
            n += 1;
        }
        o += 1;
    }
    t
};

/// `DIR_OCTANT[n]`: the octant of a sibling group whose neighbour in slot `n` lies in the
/// adjacent sibling group in that direction (the high half on axes where the offset is +1).
pub const DIR_OCTANT: [u8; NBR] = {
    let mut t = [0u8; NBR];
    let mut n = 0;
    while n < NBR {
        let mut o = 0u8;
        let mut a = 0;
        while a < 3 {
            if NBR_OFFSETS[n][a] > 0 {
                o |= 1 << a;
            }
            a += 1;
        }
        t[n] = o;
        n += 1;
    }
    t
};

/// What a patch holds.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// Leaf of the octree: carries the solution.
    Real = 0,
    /// Fine patch laid over a coarser leaf next to a real patch of its own level. Filled by
    /// reconstruction from the coarse level.
    Ghost = 1,
    /// Refined patch kept next to a real patch of its own level. Filled by restriction from its
    /// eight children.
    Covered = 2,
}

impl Role {
    /// All roles in index order inside a level.
    pub const ALL: [Role; 3] = [Role::Real, Role::Ghost, Role::Covered];
}

/// Refinement level and integer coordinates of a patch at that level.
///
/// The patch covers `coords * 4 .. coords * 4 + 4` in cells of its level, and
/// `coords / 2^level .. (coords + 1) / 2^level` in level-0 patch edge lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PatchKey {
    pub level: u8,
    pub coords: [u32; 3],
}

impl PatchKey {
    pub const fn new(level: u8, x: u32, y: u32, z: u32) -> Self {
        PatchKey {
            level,
            coords: [x, y, z],
        }
    }

    /// Morton code of the coordinates (the level is not part of the code).
    #[inline]
    pub const fn morton(&self) -> u64 {
        morton_encode(self.coords)
    }

    #[inline]
    pub const fn from_morton(level: u8, m: u64) -> Self {
        PatchKey {
            level,
            coords: morton_decode(m),
        }
    }

    /// The patch one level up that contains this one. `None` at level 0.
    pub const fn parent(&self) -> Option<PatchKey> {
        if self.level == 0 {
            None
        } else {
            Some(PatchKey {
                level: self.level - 1,
                coords: [
                    self.coords[0] >> 1,
                    self.coords[1] >> 1,
                    self.coords[2] >> 1,
                ],
            })
        }
    }

    /// Child in octant `o = x | y << 1 | z << 2` (each bit selects the high half on that axis).
    pub const fn child(&self, octant: usize) -> PatchKey {
        PatchKey {
            level: self.level + 1,
            coords: [
                (self.coords[0] << 1) | (octant as u32 & 1),
                (self.coords[1] << 1) | ((octant as u32 >> 1) & 1),
                (self.coords[2] << 1) | ((octant as u32 >> 2) & 1),
            ],
        }
    }

    /// Octant of this patch inside its parent.
    pub const fn octant(&self) -> usize {
        ((self.coords[0] & 1) | ((self.coords[1] & 1) << 1) | ((self.coords[2] & 1) << 2)) as usize
    }

    /// Lower and upper corner in units of the level-0 patch edge length.
    pub fn unit_box(&self) -> ([f64; 3], [f64; 3]) {
        let h = 1.0 / (1u64 << self.level) as f64;
        let lo = self.coords.map(|c| c as f64 * h);
        let hi = self.coords.map(|c| (c as f64 + 1.0) * h);
        (lo, hi)
    }

    /// Centre in units of the level-0 patch edge length.
    pub fn unit_centre(&self) -> [f64; 3] {
        let h = 1.0 / (1u64 << self.level) as f64;
        self.coords.map(|c| (c as f64 + 0.5) * h)
    }
}

/// The level-0 box: `n0[0] * n0[1] * n0[2]` patches, periodic or not per axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Domain {
    pub n0: [u32; 3],
    pub periodic: [bool; 3],
}

impl Domain {
    pub fn new(n0: [u32; 3], periodic: [bool; 3]) -> Result<Self, MeshError> {
        let d = Domain { n0, periodic };
        d.validate()?;
        Ok(d)
    }

    pub fn validate(&self) -> Result<(), MeshError> {
        if self.n0.contains(&0) {
            return Err(MeshError::InvalidDomain(format!("empty box {:?}", self.n0)));
        }
        if self.n0.iter().any(|&n| n > 1 << COORD_BITS) {
            return Err(MeshError::InvalidDomain(format!(
                "box {:?} exceeds {} bits per axis",
                self.n0, COORD_BITS
            )));
        }
        let total = self.n0.iter().map(|&n| n as u64).product::<u64>();
        if total >= i32::MAX as u64 {
            return Err(MeshError::InvalidDomain(format!(
                "box {:?} has too many level-0 patches",
                self.n0
            )));
        }
        Ok(())
    }

    /// Patches per axis at `level`.
    pub fn extent(&self, level: u8) -> [u32; 3] {
        self.n0.map(|n| n << level)
    }

    /// Deepest level whose coordinates still fit in a Morton code.
    pub fn max_level(&self) -> u8 {
        let widest = self.n0.iter().copied().max().unwrap_or(1).max(1) as u64;
        let mut l = 0u8;
        while (widest << (l + 1)) <= (1u64 << COORD_BITS) {
            l += 1;
        }
        l
    }

    /// Number of level-0 patches.
    pub fn level0_patches(&self) -> u64 {
        self.n0.iter().map(|&n| n as u64).product()
    }

    pub fn contains(&self, key: PatchKey) -> bool {
        let e = self.extent(key.level);
        (0..3).all(|a| key.coords[a] < e[a])
    }

    /// The patch at `key + offset` on the same level, wrapped on periodic axes.
    /// `None` when it falls outside a non-periodic boundary.
    pub fn neighbour(&self, key: PatchKey, offset: [i32; 3]) -> Option<PatchKey> {
        let e = self.extent(key.level);
        let mut c = [0u32; 3];
        for a in 0..3 {
            let n = e[a] as i64;
            let mut v = key.coords[a] as i64 + offset[a] as i64;
            if v < 0 || v >= n {
                if !self.periodic[a] {
                    return None;
                }
                v = v.rem_euclid(n);
            }
            c[a] = v as u32;
        }
        Some(PatchKey {
            level: key.level,
            coords: c,
        })
    }
}

/// Slot of the opposite neighbour direction.
#[inline]
pub const fn opposite_slot(n: usize) -> usize {
    2 * NBR_SELF - n
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_core::nbr_index;

    #[test]
    fn morton_round_trips_and_orders_children() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let c = [
                (s >> 11) as u32 & 0x1f_ffff,
                (s >> 32) as u32 & 0x1f_ffff,
                (s >> 43) as u32 & 0x1f_ffff,
            ];
            assert_eq!(morton_decode(morton_encode(c)), c);
        }
        assert_eq!(morton_encode([0x1f_ffff; 3]), (1u64 << 63) - 1);
        let p = PatchKey::new(3, 5, 6, 7);
        for o in 0..CHILDREN {
            let c = p.child(o);
            assert_eq!(c.morton(), (p.morton() << 3) | o as u64);
            assert_eq!(c.octant(), o);
            assert_eq!(c.parent(), Some(p));
        }
    }

    #[test]
    fn slot_tables_match_lbm_core() {
        for (n, off) in NBR_OFFSETS.iter().enumerate() {
            assert_eq!(nbr_index(off[0], off[1], off[2]), n);
            let o = opposite_slot(n);
            assert_eq!(NBR_OFFSETS[o], [-off[0], -off[1], -off[2]]);
        }
        assert_eq!(NBR_OFFSETS[NBR_SELF], [0, 0, 0]);
    }

    #[test]
    fn child_neighbour_table_matches_coordinates() {
        let p = PatchKey::new(2, 9, 4, 7);
        for o in 0..CHILDREN {
            let c = p.child(o);
            for (n, off) in NBR_OFFSETS.iter().enumerate() {
                let (pn, co) = CHILD_NBR[o][n];
                let want = [
                    (c.coords[0] as i32 + off[0]) as u32,
                    (c.coords[1] as i32 + off[1]) as u32,
                    (c.coords[2] as i32 + off[2]) as u32,
                ];
                let po = NBR_OFFSETS[pn as usize];
                let np = PatchKey::new(
                    2,
                    (p.coords[0] as i32 + po[0]) as u32,
                    (p.coords[1] as i32 + po[1]) as u32,
                    (p.coords[2] as i32 + po[2]) as u32,
                );
                assert_eq!(np.child(co as usize).coords, want);
            }
        }
    }

    #[test]
    fn domain_wraps_only_periodic_axes() {
        let d = Domain::new([4, 2, 3], [true, false, true]).unwrap();
        let k = PatchKey::new(1, 0, 0, 5);
        assert_eq!(d.extent(1), [8, 4, 6]);
        assert_eq!(d.neighbour(k, [-1, 0, 1]), Some(PatchKey::new(1, 7, 0, 0)));
        assert_eq!(d.neighbour(k, [0, -1, 0]), None);
        assert!(Domain::new([0, 1, 1], [false; 3]).is_err());
        assert_eq!(Domain::new([3, 1, 1], [false; 3]).unwrap().max_level(), 19);
    }
}
