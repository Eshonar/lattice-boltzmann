//! The topology: which patches exist, what they hold, where they sit in the flat buffers and
//! which patches surround them.
//!
//! Patch indices are global. Level 0 comes first, then level 1 and so on. Inside a level the
//! real patches come first, then the ghost patches, then the covered patches; each of the three
//! runs is in Morton order. A kernel launch over one role of one level is a contiguous range.

use std::ops::Range;

use crate::build::Tree;
use crate::error::MeshError;
use crate::key::{CHILDREN, Domain, PatchKey, Role};
use lbm_core::{NBR, PATCH_CELLS};

/// Patch counts by role.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub real: u64,
    pub ghost: u64,
    pub covered: u64,
}

impl Counts {
    pub fn patches(&self) -> u64 {
        self.real + self.ghost + self.covered
    }

    /// Cells that occupy memory: every role stores a full patch.
    pub fn cells(&self) -> u64 {
        self.patches() * PATCH_CELLS as u64
    }

    /// Ghost and covered cells per real cell.
    pub fn overhead(&self) -> f64 {
        (self.ghost + self.covered) as f64 / self.real.max(1) as f64
    }
}

impl std::ops::Add for Counts {
    type Output = Counts;
    fn add(self, o: Counts) -> Counts {
        Counts {
            real: self.real + o.real,
            ghost: self.ghost + o.ghost,
            covered: self.covered + o.covered,
        }
    }
}

/// Patch octree with ghost and covered layers, global indices and neighbour tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    pub(crate) domain: Domain,
    /// Absent positions per level (strictly increasing Morton codes): boxes that hold no patch
    /// of any role. Each is as large as possible; trailing empty levels are dropped.
    pub(crate) holes: Vec<Vec<u64>>,
    /// Per level `[real start, ghost start, covered start, end]` in global patch indices.
    pub(crate) ranges: Vec<[u32; 4]>,
    /// Morton code of every patch.
    pub(crate) morton: Vec<u64>,
    /// 27 same-level neighbours of every patch (global indices, -1 when absent).
    pub(crate) nbr: Vec<i32>,
    /// Coarse source of every ghost patch, concatenated over levels.
    pub(crate) ghost_src: Vec<i32>,
    /// Start of each level in `ghost_src`.
    pub(crate) ghost_off: Vec<u32>,
    /// Eight children of every covered patch, concatenated over levels.
    pub(crate) cov_children: Vec<i32>,
    /// Start of each level in `cov_children`, in patches.
    pub(crate) cov_off: Vec<u32>,
}

impl Topology {
    /// The unrefined level-0 box.
    pub fn uniform(domain: Domain) -> Result<Topology, MeshError> {
        domain.validate()?;
        let mut tree = Tree::new(domain);
        let leaves = vec![tree.box_keys().to_vec()];
        tree.set_leaves(&leaves, &[])?;
        tree.link()?;
        tree.topology()
    }

    /// Builds the topology whose real patches are exactly `leaves`. The leaves must tile the box
    /// (complete sibling groups, no overlap) and satisfy the 2:1 balance across faces, edges and
    /// corners; ghost and covered layers are generated.
    pub fn from_leaves(domain: Domain, leaves: &[PatchKey]) -> Result<Topology, MeshError> {
        Self::from_leaves_with_holes(domain, leaves, &[])
    }

    /// Like [`Topology::from_leaves`] for a box of which some parts hold no grid. `holes` are
    /// the absent positions: boxes of the octree that hold no patch of any role, neither do
    /// the positions inside them, and neighbour slots that point there are -1 as at a
    /// non-periodic face of the box. Leaves and holes together must tile the box. A hole must
    /// be as large as possible (eight sibling holes are one hole of the level above), so its
    /// parent is a refined node and no leaf contains a hole.
    pub fn from_leaves_with_holes(
        domain: Domain,
        leaves: &[PatchKey],
        holes: &[PatchKey],
    ) -> Result<Topology, MeshError> {
        domain.validate()?;
        let deepest = domain.max_level();
        let sorted = |keys: &[PatchKey]| -> Result<Vec<Vec<u64>>, MeshError> {
            let mut per_level: Vec<Vec<u64>> = Vec::new();
            for k in keys {
                if k.level > deepest {
                    return Err(MeshError::InvalidLeaves(format!(
                        "level {} exceeds the deepest level {} of this box",
                        k.level, deepest
                    )));
                }
                if !domain.contains(*k) {
                    return Err(MeshError::InvalidLeaves(format!(
                        "{k:?} lies outside the box"
                    )));
                }
                if per_level.len() <= k.level as usize {
                    per_level.resize(k.level as usize + 1, Vec::new());
                }
                per_level[k.level as usize].push(k.morton());
            }
            for v in &mut per_level {
                v.sort_unstable();
            }
            Ok(per_level)
        };
        let per_level = sorted(leaves)?;
        if per_level.is_empty() {
            return Err(MeshError::InvalidLeaves("no leaves".into()));
        }
        Self::from_sorted(domain, &per_level, &sorted(holes)?)
    }

    /// Like [`Topology::from_leaves_with_holes`] with the Morton codes already sorted per
    /// level.
    pub(crate) fn from_sorted(
        domain: Domain,
        leaves: &[Vec<u64>],
        holes: &[Vec<u64>],
    ) -> Result<Topology, MeshError> {
        let mut tree = Tree::new(domain);
        tree.set_leaves(leaves, holes)?;
        tree.link()?;
        tree.topology()
    }

    /// True when some part of the box holds no grid.
    pub fn has_holes(&self) -> bool {
        !self.holes.is_empty()
    }

    /// The absent positions, level by level in Morton order. Each is as large as possible:
    /// its parent is a refined node.
    pub fn holes(&self) -> Vec<PatchKey> {
        let mut out = Vec::new();
        for (l, h) in self.holes.iter().enumerate() {
            out.extend(h.iter().map(|&m| PatchKey::from_morton(l as u8, m)));
        }
        out
    }

    /// Morton codes of the absent positions of one level.
    pub fn hole_codes(&self, level: usize) -> &[u64] {
        self.holes.get(level).map_or(&[], |h| h.as_slice())
    }

    /// True when `key` lies in an absent position (is one, or lies inside one).
    pub fn is_absent(&self, key: PatchKey) -> bool {
        let m = key.morton();
        for (l, h) in self.holes.iter().enumerate().take(key.level as usize + 1) {
            let a = m >> (3 * (key.level as usize - l));
            if h.binary_search(&a).is_ok() {
                return true;
            }
        }
        false
    }

    /// Volume of the absent positions in level-0 patches.
    pub fn absent_volume(&self) -> f64 {
        self.holes.iter().enumerate().fold(0.0, |v, (l, h)| {
            v + h.len() as f64 / (1u64 << (3 * l)) as f64
        })
    }

    pub fn domain(&self) -> Domain {
        self.domain
    }

    /// Number of levels that hold at least one patch.
    pub fn num_levels(&self) -> usize {
        self.ranges.len()
    }

    /// Patches of all roles and levels: the length of every per-patch buffer.
    pub fn num_patches(&self) -> usize {
        self.morton.len()
    }

    /// All patches of a level.
    pub fn level_range(&self, level: usize) -> Range<u32> {
        let r = self.ranges[level];
        r[0]..r[3]
    }

    /// Patches of one role on one level.
    pub fn role_range(&self, level: usize, role: Role) -> Range<u32> {
        let r = self.ranges[level];
        r[role as usize]..r[role as usize + 1]
    }

    pub fn real_range(&self, level: usize) -> Range<u32> {
        self.role_range(level, Role::Real)
    }

    pub fn ghost_range(&self, level: usize) -> Range<u32> {
        self.role_range(level, Role::Ghost)
    }

    pub fn covered_range(&self, level: usize) -> Range<u32> {
        self.role_range(level, Role::Covered)
    }

    /// Neighbour table of all patches: `nbr[p * 27 + n]` with the slot numbering of
    /// `docs/spec/layout.md`, global indices, -1 when the neighbour does not exist.
    pub fn nbr(&self) -> &[i32] {
        &self.nbr
    }

    /// The 27 neighbour slots of one patch.
    pub fn nbr_of(&self, patch: u32) -> &[i32] {
        &self.nbr[patch as usize * NBR..patch as usize * NBR + NBR]
    }

    /// Neighbour table of one level with indices relative to the start of that level, for
    /// kernels that take one buffer per level. `T` is the entry type of the kernels' tables
    /// (`lbm_kernels::NbrIx`, 64-bit); the entries widen from 32 bits without loss.
    pub fn nbr_local<T: From<i32>>(&self, level: usize) -> Vec<T> {
        let r = self.level_range(level);
        let base = r.start as i32;
        self.nbr[r.start as usize * NBR..r.end as usize * NBR]
            .iter()
            .map(|&n| T::from(if n < 0 { -1 } else { n - base }))
            .collect()
    }

    /// Morton codes of all patches.
    pub fn morton(&self) -> &[u64] {
        &self.morton
    }

    /// Level of a patch.
    pub fn level_of(&self, patch: u32) -> usize {
        debug_assert!((patch as usize) < self.morton.len());
        self.ranges.partition_point(|r| r[3] <= patch)
    }

    /// Role of a patch.
    pub fn role_of(&self, patch: u32) -> Role {
        let r = self.ranges[self.level_of(patch)];
        if patch < r[1] {
            Role::Real
        } else if patch < r[2] {
            Role::Ghost
        } else {
            Role::Covered
        }
    }

    /// Level and coordinates of a patch.
    pub fn key(&self, patch: u32) -> PatchKey {
        PatchKey::from_morton(self.level_of(patch) as u8, self.morton[patch as usize])
    }

    /// Index of the patch with this key, whatever its role.
    pub fn find(&self, key: PatchKey) -> Option<u32> {
        let level = key.level as usize;
        if level >= self.ranges.len() {
            return None;
        }
        let m = key.morton();
        for role in Role::ALL {
            let r = self.role_range(level, role);
            let keys = &self.morton[r.start as usize..r.end as usize];
            if let Ok(i) = keys.binary_search(&m) {
                return Some(r.start + i as u32);
            }
        }
        None
    }

    /// For the ghost patches of `level`, in index order: the real patch one level up that
    /// contains each (global index). The octant inside that patch is `morton & 7`.
    pub fn ghost_src(&self, level: usize) -> &[i32] {
        &self.ghost_src[self.ghost_off[level] as usize..self.ghost_off[level + 1] as usize]
    }

    /// Like [`Topology::ghost_src`] with indices relative to the start of level `level - 1`,
    /// in the entry type `T` of the kernels' tables (see [`Topology::nbr_local`]).
    pub fn ghost_src_local<T: From<i32>>(&self, level: usize) -> Vec<T> {
        if level == 0 {
            return Vec::new();
        }
        let base = self.ranges[level - 1][0] as i32;
        self.ghost_src(level)
            .iter()
            .map(|&s| T::from(s - base))
            .collect()
    }

    /// For the covered patches of `level`, in index order: the eight children of each on the
    /// next level in octant order (global indices). Every child exists, as a real or as a
    /// covered patch, except a child that is an absent position ([`Topology::is_absent`]): its
    /// entry is -1.
    pub fn covered_children(&self, level: usize) -> &[i32] {
        &self.cov_children
            [self.cov_off[level] as usize * CHILDREN..self.cov_off[level + 1] as usize * CHILDREN]
    }

    /// Like [`Topology::covered_children`] with indices relative to the start of level
    /// `level + 1` (-1 stays -1), in the entry type `T` of the kernels' tables (see
    /// [`Topology::nbr_local`]).
    pub fn covered_children_local<T: From<i32>>(&self, level: usize) -> Vec<T> {
        let c = self.covered_children(level);
        if c.is_empty() {
            return Vec::new();
        }
        let base = self.ranges[level + 1][0] as i32;
        c.iter()
            .map(|&s| T::from(if s < 0 { -1 } else { s - base }))
            .collect()
    }

    /// Coarse source of one ghost patch.
    pub fn ghost_source_of(&self, patch: u32) -> u32 {
        let level = self.level_of(patch);
        let r = self.ranges[level];
        debug_assert!(patch >= r[1] && patch < r[2]);
        self.ghost_src[(self.ghost_off[level] + patch - r[1]) as usize] as u32
    }

    /// The eight children of one covered patch.
    pub fn children_of(&self, patch: u32) -> &[i32] {
        let level = self.level_of(patch);
        let r = self.ranges[level];
        debug_assert!(patch >= r[2] && patch < r[3]);
        let i = (self.cov_off[level] + patch - r[2]) as usize * CHILDREN;
        &self.cov_children[i..i + CHILDREN]
    }

    /// Patch counts of one level.
    pub fn level_counts(&self, level: usize) -> Counts {
        let r = self.ranges[level];
        Counts {
            real: (r[1] - r[0]) as u64,
            ghost: (r[2] - r[1]) as u64,
            covered: (r[3] - r[2]) as u64,
        }
    }

    /// Patch counts over all levels.
    pub fn counts(&self) -> Counts {
        (0..self.num_levels())
            .map(|l| self.level_counts(l))
            .fold(Counts::default(), |a, b| a + b)
    }

    /// Cells of all roles: what the field buffers must hold.
    pub fn total_cells(&self) -> u64 {
        self.num_patches() as u64 * PATCH_CELLS as u64
    }

    /// Keys of the real patches, level by level in Morton order.
    pub fn leaves(&self) -> Vec<PatchKey> {
        let mut out = Vec::with_capacity(self.counts().real as usize);
        for l in 0..self.num_levels() {
            for p in self.real_range(l) {
                out.push(PatchKey::from_morton(l as u8, self.morton[p as usize]));
            }
        }
        out
    }

    /// All patches of a level (every role) in the order of the space-filling curve, as global
    /// patch indices. Device ownership is a set of contiguous runs of this order
    /// ([`crate::Partition`]).
    pub fn curve_order(&self, level: usize) -> Vec<u32> {
        let r = self.ranges[level];
        let mut out = Vec::with_capacity((r[3] - r[0]) as usize);
        let (mut a, mut b, mut c) = (r[0], r[1], r[2]);
        loop {
            let ka = if a < r[1] {
                self.morton[a as usize]
            } else {
                u64::MAX
            };
            let kb = if b < r[2] {
                self.morton[b as usize]
            } else {
                u64::MAX
            };
            let kc = if c < r[3] {
                self.morton[c as usize]
            } else {
                u64::MAX
            };
            let k = ka.min(kb).min(kc);
            if k == u64::MAX {
                break;
            }
            if k == ka {
                out.push(a);
                a += 1;
            } else if k == kb {
                out.push(b);
                b += 1;
            } else {
                out.push(c);
                c += 1;
            }
        }
        out
    }

    /// Heap bytes held by the topology tables.
    pub fn memory_bytes(&self) -> usize {
        self.ranges.capacity() * size_of::<[u32; 4]>()
            + self.morton.capacity() * size_of::<u64>()
            + self.nbr.capacity() * size_of::<i32>()
            + self.ghost_src.capacity() * size_of::<i32>()
            + self.ghost_off.capacity() * size_of::<u32>()
            + self.cov_children.capacity() * size_of::<i32>()
            + self.cov_off.capacity() * size_of::<u32>()
            + self
                .holes
                .iter()
                .map(|h| h.capacity() * size_of::<u64>())
                .sum::<usize>()
    }

    /// The real patch that contains a point given in level-0 patch edge lengths, if the point
    /// lies in the box and not in an absent position.
    pub fn locate(&self, point: [f64; 3]) -> Option<u32> {
        for a in 0..3 {
            if !(point[a] >= 0.0 && point[a] < self.domain.n0[a] as f64) {
                return None;
            }
        }
        for level in 0..self.num_levels() {
            let scale = (1u64 << level) as f64;
            let e = self.domain.extent(level as u8);
            let mut c = [0u32; 3];
            for a in 0..3 {
                c[a] = ((point[a] * scale) as u32).min(e[a] - 1);
            }
            let m = PatchKey {
                level: level as u8,
                coords: c,
            }
            .morton();
            let r = self.real_range(level);
            let keys = &self.morton[r.start as usize..r.end as usize];
            if let Ok(i) = keys.binary_search(&m) {
                return Some(r.start + i as u32);
            }
        }
        None
    }
}
