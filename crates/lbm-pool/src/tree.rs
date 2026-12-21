//! The node pool (`docs/spec/amr_pool.md` sections 4 and 6.2, step 2 of section 10): the
//! octree of one device as sibling groups of eight nodes, and the passes that derive from it
//! the node rows, the roles, the ghost groups, the data slots and the kernel tables.
//!
//! The passes are written once ([`derive`]) against [`TreeExec`], which the CPU
//! ([`CpuTree`](crate::CpuTree)) and the GPU ([`GpuTree`](crate::GpuTree)) implement with the
//! element functions of `cxx/include/lbm/pool_tree.h`. A pass is either a selection (an
//! exclusive scan of per-element counts and a scatter, in list order) or a map (every element
//! writes its own nodes and outputs). The results are the same bits on both devices.

use lbm_kernels::KernelError;
use lbm_kernels::pool_ffi as ffi;

use crate::Alloc;
pub use crate::multi::Placement;

/// Nodes per sibling group.
pub const CHILDREN: u64 = 8;
/// Neighbour slots per node.
pub const NBR: usize = 27;

pub use ffi::{
    LBM_POOL_ABSENT as ABSENT, LBM_POOL_DEC_COK as DEC_COK, LBM_POOL_DEC_SEED as DEC_SEED,
    LBM_POOL_GHOST as GHOST, LBM_POOL_INNER as INNER, LBM_POOL_LOCK_BAND as LOCK_BAND,
    LBM_POOL_LOCK_NEXT as LOCK_NEXT, LBM_POOL_MARK_MERGE as MARK_MERGE,
    LBM_POOL_MARK_REFINE as MARK_REFINE, LBM_POOL_REAL as REAL,
    LBM_POOL_ROLE_COVERED as ROLE_COVERED, LBM_POOL_VOID as VOID,
};

/// The two allocators of a tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    /// Sibling groups of the node pool.
    Groups,
    /// Slots of the data pool.
    Slots,
}

impl Pool {
    pub(crate) fn id(self) -> i32 {
        match self {
            Pool::Groups => ffi::LBM_POOL_GROUPS,
            Pool::Slots => ffi::LBM_POOL_SLOTS,
        }
    }

    pub(crate) fn index(self) -> usize {
        self.id() as usize
    }
}

/// Work lists of a tree (u64 entries, one node capacity each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum List {
    /// The identity (element i is node i). Input only, from element 0.
    Nodes,
    /// The tree nodes of every level, level after level, each in Morton order.
    Levels,
    /// The nodes of every patch: per level real, ghost, covered (the order of `lbm-mesh`).
    Patches,
    Scratch,
    Values,
    /// The data slot of every patch.
    PatchSlots,
    /// The orphan group heads that [`finish`] frees.
    Drops,
    /// The moved patches of one level ([`data_move`](crate::data_move)).
    Moves,
    /// The interface patches of every level pair ([`step`](crate::step), `amr_pool.md` 13.4).
    Reflux,
}

impl List {
    pub(crate) fn id(self) -> i32 {
        match self {
            List::Nodes => ffi::LBM_POOL_LIST_NODES,
            List::Levels => ffi::LBM_POOL_LIST_LEVELS,
            List::Patches => ffi::LBM_POOL_LIST_PATCHES,
            List::Scratch => ffi::LBM_POOL_LIST_SCRATCH,
            List::Values => ffi::LBM_POOL_LIST_VALUES,
            List::PatchSlots => ffi::LBM_POOL_LIST_PATCH_SLOTS,
            List::Drops => ffi::LBM_POOL_LIST_DROPS,
            List::Moves => ffi::LBM_POOL_LIST_MOVES,
            List::Reflux => ffi::LBM_POOL_LIST_REFLUX,
        }
    }
}

/// Kernel tables (i64 entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// The kernel neighbour row of every data slot, `[slot][27]`.
    Nbr,
    /// The coarse source slot of every ghost patch, in patch order over all levels.
    Ghost,
    /// The eight child slots of every covered patch (-1 for an absent child).
    Covered,
    /// [`Table::Nbr`] as it was before the derive, for the data move
    /// ([`MoveExec::save_rows`](crate::data_move::MoveExec::save_rows)).
    NbrOld,
    /// The slot origins (`docs/spec/force.md` 2.4): the patch coordinates of every slot's patch
    /// at its level, `[slot][3]` int32 two to an entry ([`origin_entries`]). A slot keeps its
    /// entry until it is assigned again.
    Origin,
}

/// Entries of [`Table::Origin`] for `slots` slots.
pub fn origin_entries(slots: u64) -> u64 {
    (slots * 3).div_ceil(2)
}

/// The slot origins of [`Table::Origin`] entries as int32 `[slot][3]` (the table's layout).
pub fn origins_of(table: &[i64]) -> Vec<i32> {
    table.iter().flat_map(|&v| [v as u64 as u32 as i32, ((v as u64) >> 32) as u32 as i32]).collect()
}

impl Table {
    pub(crate) fn id(self) -> i32 {
        match self {
            Table::Nbr => ffi::LBM_POOL_TABLE_NBR,
            Table::Ghost => ffi::LBM_POOL_TABLE_GHOST,
            Table::Covered => ffi::LBM_POOL_TABLE_COVERED,
            Table::NbrOld => ffi::LBM_POOL_TABLE_NBR_OLD,
            Table::Origin => ffi::LBM_POOL_TABLE_ORIGIN,
        }
    }
}

/// What a map pass uses besides the nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapArgs {
    /// The last allocation round of this pool, over the same list.
    pub round: Option<Pool>,
    /// The list written with one entry per element.
    pub out: Option<List>,
    pub table: Option<Table>,
    pub has_next: bool,
    /// Table entry of the list's first element.
    pub out_base: u64,
    /// The options of the decision passes.
    pub decide: DecideOptions,
    /// Several devices (`amr_pool.md` 8.3, 8.4): the device whose needs `LBM_POOL_MAP_NEED`
    /// and `LBM_POOL_MAP_PEER` ask, the sending device of the latter, and the need bits kept.
    pub target: u32,
    pub from: u32,
    pub need_mask: u8,
}

/// The node arrays of a tree on the host: the storage of [`CpuTree`](crate::CpuTree) and what
/// [`TreeExec::put_groups`] and [`TreeExec::get_groups`] copy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Nodes {
    pub key: Vec<u64>,
    pub level: Vec<u8>,
    pub state: Vec<u8>,
    pub role: Vec<u8>,
    /// [`MARK_REFINE`], [`MARK_MERGE`] or 0, from the decision; kept until [`finish`].
    pub mark: Vec<u8>,
    /// Decision bits: [`DEC_SEED`] and [`DEC_COK`] on real nodes are the requests of
    /// [`decide`]; the rest is its work space.
    pub dec: Vec<u8>,
    /// [`LOCK_BAND`] or [`LOCK_NEXT`] on real nodes of wall bands, else 0; set before
    /// every [`decide`].
    pub lock: Vec<u8>,
    /// Work space of [`decide`]: the buffer distance and its next round.
    pub dist: Vec<u8>,
    pub dist_next: Vec<u8>,
    /// Several devices (`amr_pool.md` 8.3): the need bits of this device's slots
    /// (`LBM_POOL_NEED_*`), and the work space of the exchange lists.
    pub need: Vec<u8>,
    pub peer: Vec<u8>,
    pub child: Vec<i64>,
    pub data: Vec<i64>,
    pub nbr: Vec<i64>,
    pub parent: Vec<i64>,
}

impl Nodes {
    /// `groups` groups of unused nodes.
    pub fn unused(groups: u64) -> Nodes {
        let mut n = Nodes::default();
        n.resize(groups);
        n
    }

    pub fn groups(&self) -> u64 {
        self.parent.len() as u64
    }

    pub fn len(&self) -> u64 {
        self.key.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.key.is_empty()
    }

    /// Grows or shrinks to `groups` groups; new nodes are unused.
    pub fn resize(&mut self, groups: u64) {
        let n = (groups * CHILDREN) as usize;
        self.key.resize(n, 0);
        self.level.resize(n, 0);
        self.state.resize(n, VOID);
        self.role.resize(n, 0);
        self.mark.resize(n, 0);
        self.dec.resize(n, 0);
        self.lock.resize(n, 0);
        self.dist.resize(n, 0);
        self.dist_next.resize(n, 0);
        self.need.resize(n, 0);
        self.peer.resize(n, 0);
        self.child.resize(n, -1);
        self.data.resize(n, -1);
        self.nbr.resize(n * NBR, -1);
        self.parent.resize(groups as usize, -1);
    }

    /// Groups `[first, first + count)` as a [`Nodes`] of their own.
    pub fn groups_range(&self, first: u64, count: u64) -> Nodes {
        let (g0, g1) = (first as usize, (first + count) as usize);
        let (n0, n1) = (g0 * CHILDREN as usize, g1 * CHILDREN as usize);
        Nodes {
            key: self.key[n0..n1].to_vec(),
            level: self.level[n0..n1].to_vec(),
            state: self.state[n0..n1].to_vec(),
            role: self.role[n0..n1].to_vec(),
            mark: self.mark[n0..n1].to_vec(),
            dec: self.dec[n0..n1].to_vec(),
            lock: self.lock[n0..n1].to_vec(),
            dist: self.dist[n0..n1].to_vec(),
            dist_next: self.dist_next[n0..n1].to_vec(),
            need: self.need[n0..n1].to_vec(),
            peer: self.peer[n0..n1].to_vec(),
            child: self.child[n0..n1].to_vec(),
            data: self.data[n0..n1].to_vec(),
            nbr: self.nbr[n0 * NBR..n1 * NBR].to_vec(),
            parent: self.parent[g0..g1].to_vec(),
        }
    }

    /// Writes `src` over the groups from `first`.
    pub fn set_groups(&mut self, src: &Nodes, first: u64) {
        let (g0, g1) = (first as usize, (first + src.groups()) as usize);
        let (n0, n1) = (g0 * CHILDREN as usize, g1 * CHILDREN as usize);
        self.key[n0..n1].copy_from_slice(&src.key);
        self.level[n0..n1].copy_from_slice(&src.level);
        self.state[n0..n1].copy_from_slice(&src.state);
        self.role[n0..n1].copy_from_slice(&src.role);
        self.mark[n0..n1].copy_from_slice(&src.mark);
        self.dec[n0..n1].copy_from_slice(&src.dec);
        self.lock[n0..n1].copy_from_slice(&src.lock);
        self.dist[n0..n1].copy_from_slice(&src.dist);
        self.dist_next[n0..n1].copy_from_slice(&src.dist_next);
        self.need[n0..n1].copy_from_slice(&src.need);
        self.peer[n0..n1].copy_from_slice(&src.peer);
        self.child[n0..n1].copy_from_slice(&src.child);
        self.data[n0..n1].copy_from_slice(&src.data);
        self.nbr[n0 * NBR..n1 * NBR].copy_from_slice(&src.nbr);
        self.parent[g0..g1].copy_from_slice(&src.parent);
    }

    pub(crate) fn view(&mut self) -> ffi::LbmPoolTreeView {
        ffi::LbmPoolTreeView {
            key: self.key.as_mut_ptr(),
            level: self.level.as_mut_ptr(),
            state: self.state.as_mut_ptr(),
            role: self.role.as_mut_ptr(),
            mark: self.mark.as_mut_ptr(),
            dec: self.dec.as_mut_ptr(),
            lock: self.lock.as_mut_ptr(),
            dist: self.dist.as_mut_ptr(),
            dist_next: self.dist_next.as_mut_ptr(),
            child: self.child.as_mut_ptr(),
            data: self.data.as_mut_ptr(),
            nbr: self.nbr.as_mut_ptr(),
            parent: self.parent.as_mut_ptr(),
            n_nodes: self.len(),
            need: self.need.as_mut_ptr(),
            peer: self.peer.as_mut_ptr(),
            cuts: std::ptr::null(),
            cuts_old: std::ptr::null(),
            n_devices: 1,
            cut_levels: 0,
            own_keys: std::ptr::null(),
            n_own: 0,
            own_level: 0,
            own_top: 0,
        }
    }

    pub(crate) fn check(&self, who: &str) -> Result<(), KernelError> {
        let n = self.parent.len() * CHILDREN as usize;
        let ok = [
            self.key.len(),
            self.level.len(),
            self.state.len(),
            self.role.len(),
            self.mark.len(),
            self.dec.len(),
            self.lock.len(),
            self.dist.len(),
            self.dist_next.len(),
            self.need.len(),
            self.peer.len(),
            self.child.len(),
            self.data.len(),
        ]
        .iter()
        .all(|&l| l == n)
            && self.nbr.len() == n * NBR;
        if ok {
            Ok(())
        } else {
            Err(KernelError::invalid(format!(
                "{who}: node arrays do not hold {} whole groups",
                self.parent.len()
            )))
        }
    }
}

/// One device's node pool and its passes. Every call is complete when it returns.
pub trait TreeExec {
    fn capacity(&self, pool: Pool) -> Result<u64, KernelError>;
    fn hwm(&self, pool: Pool) -> Result<u64, KernelError>;
    /// Raises the capacity (never lowers it); new groups hold unused nodes.
    fn grow(&mut self, pool: Pool, capacity: u64) -> Result<(), KernelError>;
    /// Live flags of `[0, live.len())` and the high-water mark, as [`SlotPool::restore`](crate::SlotPool::restore).
    fn restore(&mut self, pool: Pool, live: &[u8]) -> Result<(), KernelError>;
    fn live(&mut self, pool: Pool) -> Result<Vec<u8>, KernelError>;
    fn put_groups(&mut self, nodes: &Nodes, first: u64) -> Result<(), KernelError>;
    fn get_groups(&mut self, first: u64, count: u64) -> Result<Nodes, KernelError>;
    fn put_list(&mut self, list: List, at: u64, src: &[u64]) -> Result<(), KernelError>;
    fn get_list(&mut self, list: List, at: u64, n: u64) -> Result<Vec<u64>, KernelError>;
    fn get_table(&mut self, table: Table, at: u64, n: u64) -> Result<Vec<i64>, KernelError>;
    /// Selection pass from `src[begin .. begin + n)` into `dst` from `at`: returns the
    /// entries written.
    fn select(
        &mut self,
        pass: i32,
        src: List,
        begin: u64,
        n: u64,
        dst: List,
        at: u64,
    ) -> Result<u64, KernelError>;
    /// Map pass over `list[begin .. begin + n)`: returns the elements that report an error.
    fn map(
        &mut self,
        pass: i32,
        list: List,
        begin: u64,
        n: u64,
        args: &MapArgs,
    ) -> Result<u64, KernelError>;
    /// One allocation round whose counts are the map pass `count_pass` over the list.
    fn allocate(
        &mut self,
        pool: Pool,
        count_pass: i32,
        list: List,
        begin: u64,
        n: u64,
    ) -> Result<Alloc, KernelError>;
    /// Releases the values `list[begin .. begin + n)`.
    fn release(&mut self, pool: Pool, list: List, begin: u64, n: u64) -> Result<(), KernelError>;
    /// Which device of several this tree is and how the devices share the patches
    /// (`amr_pool.md` 8.2); a new tree is the only device.
    fn placement(&self) -> &Placement;
    fn set_placement(&mut self, p: Placement) -> Result<(), KernelError>;
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// The own set of this tree ([`crate::multi::OwnSet`]): the patch list of its level lists
    /// the patches of the set and the others in the order its cuts take them, and every
    /// placement set on the tree of several devices carries it. A new tree has none.
    fn own(&self) -> Option<&crate::multi::OwnSet>;
    fn set_own(&mut self, own: Option<crate::multi::OwnSet>) -> Result<(), KernelError>;
    // ==================== own set of a level: end
    // ==================== fixed pools: begin (amr_pool.md 14.39, C-D49)
    /// Whether the data slots are a pool of fixed size: a round the free slots do not cover
    /// fails ([`pool_full`]) instead of growing the pool. A new tree grows.
    fn slots_fixed(&self) -> bool;
    fn fix_slots(&mut self, fixed: bool);
    /// The same for the sibling groups: a change or a derive that needs more groups than the
    /// pool has fails ([`groups_full`]) instead of growing the node arrays.
    fn groups_fixed(&self) -> bool;
    fn fix_groups(&mut self, fixed: bool);
    // ==================== fixed pools: end
}

/// The box of level-0 patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeBox {
    pub n0: [u32; 3],
    pub periodic: [bool; 3],
}

impl TreeBox {
    pub fn patches(&self) -> u64 {
        self.n0.iter().map(|&n| n as u64).product()
    }

    /// Groups that hold the level-0 nodes.
    pub fn groups(&self) -> u64 {
        self.patches().div_ceil(CHILDREN)
    }
}

/// Spreads the low 21 bits of `v` so that two zero bits follow each source bit.
const fn spread3(v: u32) -> u64 {
    let mut x = (v as u64) & 0x001f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

const fn compact3(m: u64) -> u32 {
    let mut x = m & 0x1249_2492_4924_9249;
    x = (x | (x >> 2)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x >> 4)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x >> 8)) & 0x001f_0000_ff00_00ff;
    x = (x | (x >> 16)) & 0x001f_0000_0000_ffff;
    x = (x | (x >> 32)) & 0x001f_ffff;
    x as u32
}

/// Morton code of patch coordinates (x in bit 0 of every triple), as `lbm-mesh`.
pub const fn morton_encode(c: [u32; 3]) -> u64 {
    spread3(c[0]) | (spread3(c[1]) << 1) | (spread3(c[2]) << 2)
}

pub const fn morton_decode(m: u64) -> [u32; 3] {
    [compact3(m), compact3(m >> 1), compact3(m >> 2)]
}

/// A tree to load into a device: the nodes of the leaves, the absent positions and the
/// refined nodes above them, numbered level by level (the level-0 nodes in Morton order,
/// then one group per refined node in level-list order).
#[derive(Clone, Debug)]
pub struct Forest {
    pub tbox: TreeBox,
    pub nodes: Nodes,
}

impl Forest {
    /// From the Morton codes of the leaves and of the absent positions of every level, each
    /// strictly increasing. Together they must cover the box as a complete octree.
    pub fn from_leaves(
        tbox: TreeBox,
        leaves: &[Vec<u64>],
        holes: &[Vec<u64>],
    ) -> Result<Forest, KernelError> {
        let bad = |m: String| Err(KernelError::invalid(format!("Forest::from_leaves: {m}")));
        for (l, v) in leaves.iter().chain(holes.iter()).enumerate() {
            if !v.windows(2).all(|w| w[0] < w[1]) {
                return bad(format!("codes of list {l} are not strictly increasing"));
            }
        }
        let n_box = tbox.patches();
        if n_box == 0 || n_box > (1u64 << 40) {
            return bad(format!("box {:?}", tbox.n0));
        }
        let deepest = leaves.len().max(holes.len());
        let has = |sets: &[Vec<u64>], l: usize, k: u64| {
            sets.get(l).is_some_and(|s| s.binary_search(&k).is_ok())
        };
        let state_of = |l: usize, k: u64| {
            if has(leaves, l, k) {
                REAL
            } else if has(holes, l, k) {
                ABSENT
            } else {
                INNER
            }
        };

        // Level 0: the box positions in Morton order.
        let mut box_keys: Vec<(u64, u64)> = Vec::with_capacity(n_box as usize);
        let [nx, ny, nz] = tbox.n0;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let lex = x as u64 + nx as u64 * (y as u64 + ny as u64 * z as u64);
                    box_keys.push((morton_encode([x, y, z]), lex));
                }
            }
        }
        box_keys.sort_unstable();
        let mut rank0 = vec![0u64; n_box as usize];
        for (r, &(_, lex)) in box_keys.iter().enumerate() {
            rank0[lex as usize] = r as u64;
        }
        let mut nodes = Nodes::unused(tbox.groups());
        for (i, &(k, _)) in box_keys.iter().enumerate() {
            nodes.key[i] = k;
            nodes.level[i] = 0;
            nodes.state[i] = state_of(0, k);
        }
        // Level-0 rows from the box, wrapped on periodic axes.
        for i in 0..n_box as usize {
            let c = morton_decode(nodes.key[i]);
            'slots: for s in 0..NBR {
                let off = [(s % 3) as i64 - 1, ((s / 3) % 3) as i64 - 1, (s / 9) as i64 - 1];
                let mut t = [0u64; 3];
                for a in 0..3 {
                    let e = tbox.n0[a] as i64;
                    let mut v = c[a] as i64 + off[a];
                    if v < 0 || v >= e {
                        if !tbox.periodic[a] {
                            continue 'slots;
                        }
                        v = v.rem_euclid(e);
                    }
                    t[a] = v as u64;
                }
                let lex = t[0] + nx as u64 * (t[1] + ny as u64 * t[2]);
                nodes.nbr[i * NBR + s] = rank0[lex as usize] as i64;
            }
        }

        // Groups for the refined nodes, level by level.
        let mut list: Vec<u64> = (0..n_box).collect();
        let mut used = [vec![0u64; deepest + 1], vec![0u64; deepest + 1]];
        for l in 0.. {
            let mut next = Vec::new();
            for &i in &list {
                let i = i as usize;
                match nodes.state[i] {
                    REAL => used[0][l] += 1,
                    ABSENT => used[1][l] += 1,
                    _ => {}
                }
                if nodes.state[i] != INNER {
                    continue;
                }
                if l + 1 >= deepest {
                    return bad(format!(
                        "level {l}, {:?} has no leaves below it",
                        morton_decode(nodes.key[i])
                    ));
                }
                let g = nodes.groups();
                nodes.resize(g + 1);
                nodes.child[i] = (g * CHILDREN) as i64;
                nodes.parent[g as usize] = i as i64;
                let mut absent = 0;
                for o in 0..CHILDREN {
                    let c = (g * CHILDREN + o) as usize;
                    let k = (nodes.key[i] << 3) | o;
                    nodes.key[c] = k;
                    nodes.level[c] = (l + 1) as u8;
                    nodes.state[c] = state_of(l + 1, k);
                    absent += (nodes.state[c] == ABSENT) as u32;
                    next.push(c as u64);
                }
                if absent == CHILDREN as u32 {
                    return bad(format!(
                        "the eight children of level {l}, {:?} are absent",
                        morton_decode(nodes.key[i])
                    ));
                }
            }
            if next.is_empty() {
                break;
            }
            list = next;
        }
        for l in 0..deepest {
            let (nl, nh) = (
                leaves.get(l).map_or(0, |v| v.len()),
                holes.get(l).map_or(0, |v| v.len()),
            );
            if used[0][l] != nl as u64 || used[1][l] != nh as u64 {
                return bad(format!(
                    "level {l}: {} of {nl} leaves and {} of {nh} absent positions lie in the tree",
                    used[0][l], used[1][l]
                ));
            }
        }
        Ok(Forest { tbox, nodes })
    }
}

/// Puts a forest into a device: its groups from group 0, the group allocator with exactly
/// those groups live, the slot allocator empty, and the level-0 node list.
pub fn load<E: TreeExec>(ex: &mut E, forest: &Forest) -> Result<(), KernelError> {
    forest.nodes.check("load")?;
    let groups = forest.nodes.groups();
    if ex.capacity(Pool::Groups)? < groups {
        ex.grow(Pool::Groups, groups)?;
    }
    ex.put_groups(&forest.nodes, 0)?;
    ex.restore(Pool::Groups, &vec![1u8; groups as usize])?;
    ex.restore(Pool::Slots, &[])?;
    let level0: Vec<u64> = (0..forest.tbox.patches()).collect();
    ex.put_list(List::Levels, 0, &level0)
}

/// Where [`derive`] left the lists of a device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Derived {
    /// `Levels[level_off[l] .. level_off[l + 1])` are the tree nodes of level `l`.
    pub level_off: Vec<u64>,
    /// `Patches[r[0] .. r[1])` real, `[r[1] .. r[2])` ghost, `[r[2] .. r[3])` covered patches
    /// of every level (as `Topology::level_range` and friends of `lbm-mesh`).
    pub ranges: Vec<[u64; 4]>,
    /// `Table::Ghost[ghost_off[l] ..]` are the ghost sources of level `l`.
    pub ghost_off: Vec<u64>,
    /// `Table::Covered[8 cov_off[l] ..]` are the children of the covered patches of level `l`.
    pub cov_off: Vec<u64>,
}

/// What [`finish`] released.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Finished {
    pub released_slots: u64,
    pub released_groups: u64,
}

impl Derived {
    pub fn n_levels(&self) -> usize {
        self.ranges.len()
    }

    pub fn n_patches(&self) -> u64 {
        self.ranges.last().map_or(0, |r| r[3])
    }
}

// ==================== fixed pools: begin (amr_pool.md 14.39, C-D49)
/// How the message of a round that a fixed pool cannot cover starts.
const POOL_FULL: &str = "the fixed data pool is full";

/// The slots a round asked for beyond the free ones, when `err` is the refusal of a fixed pool
/// ([`TreeExec::slots_fixed`]).
pub fn pool_full(err: &KernelError) -> Option<u64> {
    let rest = err.message.strip_prefix(POOL_FULL)?;
    rest.split_whitespace().find_map(|w| w.parse().ok())
}

/// How the message of a round that a fixed group pool cannot cover starts.
const GROUPS_FULL: &str = "the fixed node pool is full";

/// The sibling groups a round asked for beyond the free ones, when `err` is the refusal of a
/// fixed group pool ([`TreeExec::groups_fixed`]).
pub fn groups_full(err: &KernelError) -> Option<u64> {
    let rest = err.message.strip_prefix(GROUPS_FULL)?;
    rest.split_whitespace().find_map(|w| w.parse().ok())
}
// ==================== fixed pools: end

fn grow_for<E: TreeExec>(ex: &mut E, pool: Pool, needed: u64, available: u64) -> Result<(), KernelError> {
    // ==================== fixed pools: begin (amr_pool.md 14.39, C-D49)
    if pool == Pool::Slots && ex.slots_fixed() {
        return Err(KernelError::invalid(format!(
            "{POOL_FULL}: {} slots short ({needed} asked, {available} free of {})",
            needed - available,
            ex.capacity(pool)?
        )));
    }
    if pool == Pool::Groups && ex.groups_fixed() {
        return Err(KernelError::invalid(format!(
            "{GROUPS_FULL}: {} groups short ({needed} asked, {available} free of {})",
            needed - available,
            ex.capacity(pool)?
        )));
    }
    // ==================== fixed pools: end
    let cap = ex.capacity(pool)?;
    let more = (needed - available).max(cap / 2).max(1);
    ex.grow(pool, cap + more)
}

fn allocate_all<E: TreeExec>(
    ex: &mut E,
    pool: Pool,
    count_pass: i32,
    list: List,
    n: u64,
) -> Result<(), KernelError> {
    loop {
        match ex.allocate(pool, count_pass, list, 0, n)? {
            Alloc::Done { .. } => return Ok(()),
            Alloc::Short { needed, available } => grow_for(ex, pool, needed, available)?,
        }
    }
}

/// The first passes of [`derive`]: the level lists (`L_(l+1)` from the children of the
/// refined nodes of `L_l`), then the rows and the roles in increasing level order. Returns the
/// level offsets.
fn shape<E: TreeExec>(ex: &mut E, tbox: &TreeBox, who: &str) -> Result<Vec<u64>, KernelError> {
    let none = MapArgs::default();
    let mut lev = vec![0u64, tbox.patches()];
    loop {
        let l = lev.len() - 2;
        let (b, e) = (lev[l], lev[l + 1]);
        let n = ex.select(ffi::LBM_POOL_SEL_EXPAND, List::Levels, b, e - b, List::Levels, e)?;
        if n == 0 {
            break;
        }
        lev.push(e + n);
    }
    let nl = lev.len() - 1;
    let span = |l: usize| (lev[l], lev[l + 1] - lev[l]);
    for l in 1..nl {
        let (b, n) = span(l);
        ex.map(ffi::LBM_POOL_MAP_ROWS, List::Levels, b, n, &none)?;
    }
    let mut unbalanced = 0;
    for l in 0..nl {
        let (b, n) = span(l);
        let args = MapArgs {
            has_next: l + 1 < nl,
            ..none
        };
        unbalanced += ex.map(ffi::LBM_POOL_MAP_ROLES, List::Levels, b, n, &args)?;
    }
    if unbalanced > 0 {
        return Err(KernelError::invalid(format!(
            "{who}: {unbalanced} refined nodes touch a leaf two levels coarser"
        )));
    }
    Ok(lev)
}

/// The patches of all roles that [`derive`] makes of the tree as it is (after a
/// [`restructure`]): the level, row and role passes of [`derive`] and one sum
/// (`LBM_POOL_MAP_PLAN_COUNT`), without ghost groups, slots or tables. The threshold search
/// ([`plan`](crate::plan)) counts the mesh of every candidate with it on a trial tree.
pub fn count_patches<E: TreeExec>(ex: &mut E, tbox: &TreeBox) -> Result<u64, KernelError> {
    let lev = shape(ex, tbox, "count_patches")?;
    let n_tree = *lev.last().unwrap_or(&0);
    ex.map(ffi::LBM_POOL_MAP_PLAN_COUNT, List::Levels, 0, n_tree, &MapArgs::default())
}

/// Derives everything else from the tree structure (states, children, parents, the level-0
/// rows and the level-0 node list): the level lists, the node rows, the roles, the ghost
/// groups, the patch list, the data slots and the kernel tables (sections 4.3 to 4.5 and
/// 6.2, steps 3 to 6). Nodes keep the slots they no longer need, and groups no longer needed
/// stay, until [`finish`]: between the two they are the sources of the data move (6.3). The
/// tables show slots only of nodes that need them.
pub fn derive<E: TreeExec>(ex: &mut E, tbox: &TreeBox) -> Result<Derived, KernelError> {
    let (lev, ranges) = outline(ex, tbox, "derive")?;
    let n_patches = ranges.last().map_or(0, |r| r[3]);

    // The patches this device keeps (amr_pool.md 8.3; one device: all of them).
    set_needs(ex, n_patches, ffi::LBM_POOL_NEED_STEP)?;

    // Data slots: new ones in patch order.
    assign_slots(ex, n_patches)?;

    // Kernel tables.
    let (ghost_off, cov_off) = write_tables(ex, &ranges, "derive")?;

    Ok(Derived {
        level_off: lev,
        ranges,
        ghost_off,
        cov_off,
    })
}

// ==================== fixed pools: begin (amr_pool.md 14.39, C-D52)
/// [`derive`] without the kernel tables: the lists, the need bits and the slots of the tree
/// as it is. The rehearsal of a regrid runs it on a trial tree to learn whether the slots
/// suffice; the table offsets it returns are empty.
pub fn derive_dry<E: TreeExec>(ex: &mut E, tbox: &TreeBox) -> Result<Derived, KernelError> {
    let (lev, ranges) = outline(ex, tbox, "derive_dry")?;
    let n_patches = ranges.last().map_or(0, |r| r[3]);
    set_needs(ex, n_patches, ffi::LBM_POOL_NEED_STEP)?;
    assign_slots(ex, n_patches)?;
    Ok(Derived {
        level_off: lev,
        ranges,
        ghost_off: Vec::new(),
        cov_off: Vec::new(),
    })
}

/// The lists of [`derive`] alone: the level lists, the roles, the ghost groups and the patch
/// list of the tree as it is, without need bits, slots or tables (the table offsets it returns
/// are empty). The placement of a regrid reads the patches of the coming tree from a trial
/// tree with it (`amr_pool.md` 14.39, C-D51).
pub fn derive_lists<E: TreeExec>(ex: &mut E, tbox: &TreeBox) -> Result<Derived, KernelError> {
    let (lev, ranges) = outline(ex, tbox, "derive_lists")?;
    Ok(Derived {
        level_off: lev,
        ranges,
        ghost_off: Vec::new(),
        cov_off: Vec::new(),
    })
}

/// The Morton key of the patch at position `at` of the patch list.
pub fn patch_key<E: TreeExec>(ex: &mut E, at: u64) -> Result<u64, KernelError> {
    let node = ex.get_list(List::Patches, at, 1)?[0];
    let group = ex.get_groups(node / CHILDREN, 1)?;
    Ok(group.key[(node % CHILDREN) as usize])
}
// ==================== fixed pools: end

/// The first part of [`derive`]: the level lists, the rows, the roles, the ghost groups, the
/// patch list and the ghost rows. Returns the level offsets and the role ranges per level.
fn outline<E: TreeExec>(ex: &mut E, tbox: &TreeBox, who: &str) -> Result<(Vec<u64>, Vec<[u64; 4]>), KernelError> {
    let none = MapArgs::default();
    let fail = |m: String| Err(KernelError::invalid(format!("{who}: {m}")));
    let lev = shape(ex, tbox, who)?;
    let nl = lev.len() - 1;
    let span = |l: usize| (lev[l], lev[l + 1] - lev[l]);

    // Ghost groups.
    let n_tree = lev[nl];
    allocate_all(ex, Pool::Groups, ffi::LBM_POOL_MAP_COUNT_GROUP, List::Levels, n_tree)?;
    let args = MapArgs {
        round: Some(Pool::Groups),
        ..none
    };
    ex.map(ffi::LBM_POOL_MAP_GHOST_SETUP, List::Levels, 0, n_tree, &args)?;

    // Patch list: per level real, ghost (from the leaves one level up), covered.
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    // On the level of the own set every role lists the patches of the set and the others
    // apart, in the order the cuts of the level take them (`OwnSet::cut_key`).
    let own = ex.own().map(|o| (o.level(), o.top()));
    let passes = |l: usize, all: i32, of_set: i32, rest: i32| -> Vec<i32> {
        match own {
            Some((ol, top)) if ol == l => {
                if top {
                    vec![rest, of_set]
                } else {
                    vec![of_set, rest]
                }
            }
            _ => vec![all],
        }
    };
    // ==================== own set of a level: end
    let mut ranges = Vec::with_capacity(nl);
    let mut at = 0u64;
    for l in 0..nl {
        let (b, n) = span(l);
        let r0 = at;
        for pass in passes(l, ffi::LBM_POOL_SEL_REAL, ffi::LBM_POOL_SEL_REAL_OWN, ffi::LBM_POOL_SEL_REAL_REST) {
            at += ex.select(pass, List::Levels, b, n, List::Patches, at)?;
        }
        let r1 = at;
        if l > 0 {
            let (bu, nu) = span(l - 1);
            for pass in passes(l, ffi::LBM_POOL_SEL_GHOST, ffi::LBM_POOL_SEL_GHOST_OWN, ffi::LBM_POOL_SEL_GHOST_REST) {
                at += ex.select(pass, List::Levels, bu, nu, List::Patches, at)?;
            }
        }
        let r2 = at;
        for pass in passes(l, ffi::LBM_POOL_SEL_COVERED, ffi::LBM_POOL_SEL_COVERED_OWN, ffi::LBM_POOL_SEL_COVERED_REST) {
            at += ex.select(pass, List::Levels, b, n, List::Patches, at)?;
        }
        ranges.push([r0, r1, r2, at]);
    }
    // Ghost rows, then the markers of the real rows.
    for r in &ranges[1..] {
        ex.map(ffi::LBM_POOL_MAP_GHOST_ROWS, List::Patches, r[1], r[2] - r[1], &none)?;
    }
    let mut unresolved = 0;
    for r in &ranges[1..] {
        unresolved += ex.map(ffi::LBM_POOL_MAP_RESOLVE, List::Patches, r[0], r[1] - r[0], &none)?;
    }
    if unresolved > 0 {
        return fail(format!("{unresolved} real rows point into a leaf octant that is no ghost"));
    }
    Ok((lev, ranges))
}

/// The need bits of this device (`placement().device`) on every patch of the patch list,
/// those of `mask` (`LBM_POOL_NEED_*`, `amr_pool.md` 8.3).
pub(crate) fn set_needs<E: TreeExec>(ex: &mut E, n_patches: u64, mask: u8) -> Result<(), KernelError> {
    let args = MapArgs {
        target: ex.placement().device,
        need_mask: mask,
        ..MapArgs::default()
    };
    ex.map(ffi::LBM_POOL_MAP_NEED, List::Patches, 0, n_patches, &args)?;
    Ok(())
}

/// A slot for every patch of the patch list that this device keeps and that has none, in
/// patch order.
pub(crate) fn assign_slots<E: TreeExec>(ex: &mut E, n_patches: u64) -> Result<(), KernelError> {
    allocate_all(ex, Pool::Slots, ffi::LBM_POOL_MAP_COUNT_SLOT, List::Patches, n_patches)?;
    let args = MapArgs {
        round: Some(Pool::Slots),
        ..MapArgs::default()
    };
    ex.map(ffi::LBM_POOL_MAP_SLOT_ASSIGN, List::Patches, 0, n_patches, &args)?;
    Ok(())
}

/// The kernel tables of the patch list whose per-level role ranges are `ranges` (4.5): the
/// neighbour rows of the slots this device keeps, the ghost sources and the covered children.
/// Returns the table offsets of the ghosts and the covered patches per level.
pub(crate) fn write_tables<E: TreeExec>(
    ex: &mut E,
    ranges: &[[u64; 4]],
    who: &str,
) -> Result<(Vec<u64>, Vec<u64>), KernelError> {
    let none = MapArgs::default();
    let fail = |m: String| Err(KernelError::invalid(format!("{who}: {m}")));
    let n_patches = ranges.last().map_or(0, |r| r[3]);
    let args = MapArgs {
        out: Some(List::PatchSlots),
        table: Some(Table::Nbr),
        ..none
    };
    let bad = ex.map(ffi::LBM_POOL_MAP_TABLE_NBR, List::Patches, 0, n_patches, &args)?;
    if bad > 0 {
        return fail(format!("{bad} patches this device keeps have no slot in the table"));
    }
    // the slot origins of a force with a position part (docs/spec/force.md 2.4)
    let args = MapArgs {
        table: Some(Table::Origin),
        ..none
    };
    let bad = ex.map(ffi::LBM_POOL_MAP_TABLE_ORIGIN, List::Patches, 0, n_patches, &args)?;
    if bad > 0 {
        return fail(format!("{bad} patches this device keeps have no slot for their origin"));
    }
    let (mut ghost_off, mut cov_off) = (vec![0u64], vec![0u64]);
    for r in ranges {
        let (g, c) = (*ghost_off.last().unwrap(), *cov_off.last().unwrap());
        let args = MapArgs {
            table: Some(Table::Ghost),
            out_base: g,
            ..none
        };
        let bad = ex.map(ffi::LBM_POOL_MAP_TABLE_GHOST, List::Patches, r[1], r[2] - r[1], &args)?;
        let args = MapArgs {
            table: Some(Table::Covered),
            out_base: c,
            ..none
        };
        let bad = bad
            + ex.map(ffi::LBM_POOL_MAP_TABLE_COVERED, List::Patches, r[2], r[3] - r[2], &args)?;
        if bad > 0 {
            return fail(format!("{bad} ghost or covered patches have a broken link"));
        }
        ghost_off.push(g + r[2] - r[1]);
        cov_off.push(c + r[3] - r[2]);
    }
    Ok((ghost_off, cov_off))
}

/// The constraints of a decision: those of `lbm_mesh::AdaptOptions`, and whether wall bands
/// lock nodes (the `lock` bytes are set).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecideOptions {
    /// Finest level that may exist.
    pub max_level: u8,
    /// Only patches of this level or finer are created or removed (at least 1).
    pub min_level: u8,
    /// Patches around every refinement request that are refined too, and groups around
    /// everything that stays fine that are not merged (at most 254).
    pub buffer: u8,
    /// Wall bands are present: `Nodes::lock` holds [`LOCK_BAND`] and [`LOCK_NEXT`].
    pub locked: bool,
}

/// What [`decide`] chose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Decided {
    /// Leaves marked [`MARK_REFINE`].
    pub refined: u64,
    /// Refined nodes marked [`MARK_MERGE`].
    pub merged: u64,
}

/// The decision (section 6.1, step 4): from the requests on the real nodes ([`DEC_SEED`] and
/// [`DEC_COK`] in `dec`) and the locks, the marks that [`restructure`] applies. It follows
/// `lbm_mesh::adapt`'s `Engine::decide` step by step: seeds, the buffer sweep (as Jacobi
/// rounds of a distance), the 2:1 closure, the denial of what cannot be honoured, and the
/// merges level by level from the finest (candidates, erosion, balance). `derived` is what the
/// last [`derive`] of this tree returned.
pub fn decide<E: TreeExec>(
    ex: &mut E,
    derived: &Derived,
    opts: &DecideOptions,
) -> Result<Decided, KernelError> {
    if opts.min_level == 0 || opts.buffer == u8::MAX {
        return Err(KernelError::invalid(format!("decide: options {opts:?}")));
    }
    let args = MapArgs {
        decide: *opts,
        ..MapArgs::default()
    };
    let lev = &derived.level_off;
    let nl = derived.n_levels();
    let n_tree = lev[nl];
    let span = |l: usize| (lev[l], lev[l + 1] - lev[l]);
    let used = ex.hwm(Pool::Groups)? * CHILDREN;

    ex.map(ffi::LBM_POOL_MAP_DECIDE_SEED, List::Nodes, 0, used, &args)?;
    for _ in 0..opts.buffer {
        if ex.map(ffi::LBM_POOL_MAP_DECIDE_RELAX, List::Levels, 0, n_tree, &args)? == 0 {
            break;
        }
        ex.map(ffi::LBM_POOL_MAP_DECIDE_COMMIT, List::Levels, 0, n_tree, &args)?;
    }
    ex.map(ffi::LBM_POOL_MAP_DECIDE_BUFFER, List::Levels, 0, n_tree, &args)?;
    let close = |ex: &mut E| -> Result<(), KernelError> {
        for l in (1..nl).rev() {
            let (b, n) = span(l - 1);
            ex.map(ffi::LBM_POOL_MAP_DECIDE_CLOSE, List::Levels, b, n, &args)?;
        }
        Ok(())
    };
    close(ex)?;

    // Refinement below min_level, of a band patch, or that needs a denied leaf to follow, is
    // dropped with everything that depends on it; then the closure is made again.
    if opts.min_level > 1 || opts.locked {
        let mut denied = 0;
        for l in 0..nl {
            let (b, n) = span(l);
            denied += ex.map(ffi::LBM_POOL_MAP_DECIDE_DENY, List::Levels, b, n, &args)?;
        }
        if denied > 0 {
            ex.map(ffi::LBM_POOL_MAP_DECIDE_REDO, List::Levels, 0, n_tree, &args)?;
            close(ex)?;
        }
    }

    // Merges, finest level first: groups of level l into their parents on level l - 1.
    let mut merged = 0;
    let lowest = (opts.min_level as usize).max(1);
    for l in (lowest..nl).rev() {
        let (b, n) = span(l - 1);
        ex.map(ffi::LBM_POOL_MAP_DECIDE_CAND, List::Levels, b, n, &args)?;
        for _ in 0..opts.buffer {
            let k = ex.select(ffi::LBM_POOL_SEL_ERODE, List::Levels, b, n, List::Scratch, 0)?;
            if k == 0 {
                break;
            }
            ex.map(ffi::LBM_POOL_MAP_DECIDE_UNCAND, List::Scratch, 0, k, &args)?;
        }
        if opts.buffer == 0 || opts.locked {
            let k = ex.select(ffi::LBM_POOL_SEL_UNBALANCED, List::Levels, b, n, List::Scratch, 0)?;
            if k > 0 {
                ex.map(ffi::LBM_POOL_MAP_DECIDE_UNCAND, List::Scratch, 0, k, &args)?;
            }
        }
        merged += ex.map(ffi::LBM_POOL_MAP_DECIDE_GROUP, List::Levels, b, n, &args)?;
    }
    let refined = ex.map(ffi::LBM_POOL_MAP_DECIDE_MARK, List::Levels, 0, n_tree, &args)?;
    Ok(Decided { refined, merged })
}

/// The structural change that the marks ask for (section 6.2 B): a leaf marked
/// [`MARK_REFINE`] becomes a refined node with eight real leaves (its ghost group, or a new
/// group), a refined node marked [`MARK_MERGE`] becomes a leaf. Nothing else changes until
/// [`derive`]. Returns the number of new groups. Fails, changing nothing, when a mark does
/// not fit its node.
pub fn restructure<E: TreeExec>(ex: &mut E) -> Result<u64, KernelError> {
    let none = MapArgs::default();
    let used = ex.hwm(Pool::Groups)? * CHILDREN;
    let bad = ex.map(ffi::LBM_POOL_MAP_CHECK_MARKS, List::Nodes, 0, used, &none)?;
    if bad > 0 {
        return Err(KernelError::invalid(format!("restructure: {bad} marks do not fit their nodes")));
    }
    let before = ex.hwm(Pool::Groups)?;
    allocate_all(ex, Pool::Groups, ffi::LBM_POOL_MAP_COUNT_REFINE, List::Nodes, used)?;
    let args = MapArgs {
        round: Some(Pool::Groups),
        ..none
    };
    ex.map(ffi::LBM_POOL_MAP_STRUCTURE, List::Nodes, 0, used, &args)?;
    Ok(ex.hwm(Pool::Groups)?.saturating_sub(before))
}

/// Ends a change (section 6.3, after the data move): groups that nothing points to any more
/// (ghost groups no longer needed, old children of merged nodes and the ghost groups below
/// them) are cut off, the slots that nodes no longer need are released, then those groups,
/// and the marks are cleared.
pub fn finish<E: TreeExec>(ex: &mut E) -> Result<Finished, KernelError> {
    let none = MapArgs::default();
    let used = ex.hwm(Pool::Groups)? * CHILDREN;
    ex.map(ffi::LBM_POOL_MAP_DETACH, List::Nodes, 0, used, &none)?;

    // Orphans, round after round: cutting a group's nodes off makes the groups below them
    // orphans in the next round.
    let mut heads = 0u64;
    loop {
        let n = ex.select(ffi::LBM_POOL_SEL_ORPHAN, List::Nodes, 0, used, List::Drops, heads)?;
        if n == 0 {
            break;
        }
        ex.map(ffi::LBM_POOL_MAP_ORPHAN, List::Drops, heads, n, &none)?;
        heads += n;
    }

    // Slots (section 5, step 4), then the groups, whose nodes hold no slot any more.
    let dropped = ex.select(ffi::LBM_POOL_SEL_SLOT_DROP, List::Nodes, 0, used, List::Scratch, 0)?;
    let args = MapArgs {
        out: Some(List::Values),
        ..none
    };
    ex.map(ffi::LBM_POOL_MAP_DATA_DROP, List::Scratch, 0, dropped, &args)?;
    ex.release(Pool::Slots, List::Values, 0, dropped)?;
    let held = ex.map(ffi::LBM_POOL_MAP_GROUP_FREE, List::Drops, 0, heads, &args)?;
    if held > 0 {
        return Err(KernelError::invalid(format!("finish: {held} freed groups still hold slots")));
    }
    ex.release(Pool::Groups, List::Values, 0, heads)?;
    ex.map(ffi::LBM_POOL_MAP_CLEAR_MARK, List::Nodes, 0, used, &none)?;
    Ok(Finished {
        released_slots: dropped,
        released_groups: heads,
    })
}

/// Where the data of a real patch comes from in the data move (section 6.3), read from the
/// nodes between [`derive`] and [`finish`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// The patch was real before and keeps its slot.
    Copy,
    /// New child in octant `octant` of the refined leaf whose data is in slot `src`.
    Prolong { src: i64, octant: u8 },
    /// Merged node: the mean of its old children's slots, in octant order.
    Restrict { src: [i64; CHILDREN as usize] },
}

/// The transfer of real node `i` (host form of the rule the data move applies).
pub fn transfer_of(nodes: &Nodes, i: u64) -> Transfer {
    let iu = i as usize;
    if nodes.mark[iu] == MARK_MERGE {
        let c = nodes.child[iu] as usize;
        return Transfer::Restrict {
            src: std::array::from_fn(|o| nodes.data[c + o]),
        };
    }
    if nodes.level[iu] > 0 {
        let p = nodes.parent[iu / CHILDREN as usize];
        if p >= 0 && nodes.mark[p as usize] == MARK_REFINE {
            return Transfer::Prolong {
                src: nodes.data[p as usize],
                octant: (i % CHILDREN) as u8,
            };
        }
    }
    Transfer::Copy
}

/// Everything [`derive`] produced, read back from a device: for tests and checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub derived: Derived,
    /// All groups below the group allocator's mark.
    pub nodes: Nodes,
    pub levels: Vec<u64>,
    pub patches: Vec<u64>,
    pub patch_slots: Vec<u64>,
    /// Kernel rows of the slots below the slot allocator's mark, `[slot][27]`.
    pub nbr: Vec<i64>,
    /// [`Table::Origin`] of the slots below the mark ([`origins_of`] reads them).
    pub origin: Vec<i64>,
    pub ghost_src: Vec<i64>,
    pub cov_children: Vec<i64>,
    pub group_live: Vec<u8>,
    pub slot_live: Vec<u8>,
}

pub fn snapshot<E: TreeExec>(ex: &mut E, d: &Derived) -> Result<Snapshot, KernelError> {
    let groups = ex.hwm(Pool::Groups)?;
    let slots = ex.hwm(Pool::Slots)?;
    let n = d.n_patches();
    let mut group_live = ex.live(Pool::Groups)?;
    group_live.truncate(groups as usize);
    let mut slot_live = ex.live(Pool::Slots)?;
    slot_live.truncate(slots as usize);
    Ok(Snapshot {
        derived: d.clone(),
        nodes: ex.get_groups(0, groups)?,
        levels: ex.get_list(List::Levels, 0, *d.level_off.last().unwrap_or(&0))?,
        patches: ex.get_list(List::Patches, 0, n)?,
        patch_slots: ex.get_list(List::PatchSlots, 0, n)?,
        nbr: ex.get_table(Table::Nbr, 0, slots * NBR as u64)?,
        origin: ex.get_table(Table::Origin, 0, origin_entries(slots))?,
        ghost_src: ex.get_table(Table::Ghost, 0, *d.ghost_off.last().unwrap_or(&0))?,
        cov_children: ex.get_table(
            Table::Covered,
            0,
            *d.cov_off.last().unwrap_or(&0) * CHILDREN,
        )?,
        group_live,
        slot_live,
    })
}

// ==================== node pieces: begin (amr_pool.md 14.39, C-D53)
/// Sibling groups read at a time by the passes over node pieces (16 384 nodes).
pub const NODE_PIECE_GROUPS: u64 = 1 << 11;

/// Visits the nodes of every group below the group allocator's mark in pieces of
/// [`NODE_PIECE_GROUPS`], so the host never holds the node arrays of a whole tree (C-D53).
/// `visit(first, nodes)` takes the index of the piece's first node and the piece; a piece it
/// returns `true` for is written back.
pub fn for_nodes<E: TreeExec>(
    ex: &mut E,
    mut visit: impl FnMut(u64, &mut Nodes) -> Result<bool, KernelError>,
) -> Result<(), KernelError> {
    let groups = ex.hwm(Pool::Groups)?;
    let mut g = 0;
    while g < groups {
        let n = NODE_PIECE_GROUPS.min(groups - g);
        let mut nodes = ex.get_groups(g, n)?;
        if visit(g * CHILDREN, &mut nodes)? {
            ex.put_groups(&nodes, g)?;
        }
        g += n;
    }
    Ok(())
}

/// Visits the pieces of the tree that hold one of `nodes`, in node order: `visit(i, piece, at)`
/// for every `nodes[i]`, the node at `at` of the piece; a piece any visit returns `true` for
/// is written back. Only those pieces are read.
fn for_some_nodes<E: TreeExec>(
    ex: &mut E,
    nodes: &[u64],
    who: &str,
    mut visit: impl FnMut(usize, &mut Nodes, usize) -> bool,
) -> Result<(), KernelError> {
    let groups = ex.hwm(Pool::Groups)?;
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_unstable_by_key(|&i| nodes[i]);
    let mut at = 0;
    while at < order.len() {
        let node = nodes[order[at]];
        let g0 = node / CHILDREN / NODE_PIECE_GROUPS * NODE_PIECE_GROUPS;
        if node / CHILDREN >= groups {
            return Err(KernelError::invalid(format!("{who}: node {node} is past the tree's {groups} groups")));
        }
        let n = NODE_PIECE_GROUPS.min(groups - g0);
        let mut piece = ex.get_groups(g0, n)?;
        let (first, end) = (g0 * CHILDREN, (g0 + n) * CHILDREN);
        let mut changed = false;
        while at < order.len() && nodes[order[at]] < end {
            changed |= visit(order[at], &mut piece, (nodes[order[at]] - first) as usize);
            at += 1;
        }
        if changed {
            ex.put_groups(&piece, g0)?;
        }
    }
    Ok(())
}

/// The Morton keys of the nodes `nodes`, in their order.
pub fn keys_of<E: TreeExec>(ex: &mut E, nodes: &[u64]) -> Result<Vec<u64>, KernelError> {
    let mut keys = vec![0u64; nodes.len()];
    for_some_nodes(ex, nodes, "keys_of", |i, piece, at| {
        keys[i] = piece.key[at];
        false
    })?;
    Ok(keys)
}

/// The need bits of the nodes `nodes`, in their order.
pub fn needs_of<E: TreeExec>(ex: &mut E, nodes: &[u64]) -> Result<Vec<u8>, KernelError> {
    let mut need = vec![0u8; nodes.len()];
    for_some_nodes(ex, nodes, "needs_of", |i, piece, at| {
        need[i] = piece.need[at];
        false
    })?;
    Ok(need)
}

/// Sets `lock` on the nodes `nodes` (the other lock bytes are left as they are).
pub fn lock_nodes<E: TreeExec>(ex: &mut E, nodes: &[u64], lock: u8) -> Result<(), KernelError> {
    for_some_nodes(ex, nodes, "lock_nodes", |_, piece, at| {
        piece.lock[at] = lock;
        true
    })
}
// ==================== node pieces: end
