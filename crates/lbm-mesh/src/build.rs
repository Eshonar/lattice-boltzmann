//! Builds the node tree of a leaf set and derives roles, indices and tables from it.
//!
//! A node is a leaf or a refined patch. Nodes of a level are kept in Morton order, so the eight
//! children of a refined node are adjacent on the next level and the neighbours of a child
//! follow from the neighbours of its parent without any search:
//! `neighbour(child o, slot n) = child co of neighbour(parent, slot pn)` with
//! `(pn, co) = CHILD_NBR[o][n]`.

use crate::error::MeshError;
use crate::key::{CHILD_NBR, CHILDREN, Domain, NBR_OFFSETS, morton_decode, morton_encode};
use crate::par;
use crate::topology::{Counts, Topology};
use lbm_core::NBR;

/// `child` entry of a leaf.
pub(crate) const NO_CHILD: u32 = u32::MAX;
/// `child` entry of an absent position: a node that holds no patch of any role.
pub(crate) const ABSENT: u32 = u32::MAX - 1;
/// `aux` value of a refined node that touches a leaf two levels coarser.
const AUX_UNBALANCED: u8 = 2;
/// Nodes per level that the ghost encoding of the node table can address.
const MAX_NODES_PER_LEVEL: usize = 1 << 28;

/// Nodes of one level.
#[derive(Default)]
pub(crate) struct TreeLevel {
    /// Morton codes, strictly increasing.
    pub keys: Vec<u64>,
    /// Rank of the parent on the level above (not used on level 0).
    pub parent: Vec<u32>,
    /// Rank of the first child on the level below, `NO_CHILD` for a leaf or `ABSENT`.
    pub child: Vec<u32>,
    /// 27 slots per node. `>= 0`: rank of the neighbour node on this level (which may be an
    /// absent position). `-1`: outside the box or inside an absent position. `<= -2`: the position lies in a leaf one level up; the value is
    /// `-2 - (rank of that leaf * 8 + octant)`.
    pub nbr: Vec<i32>,
    /// Leaf: bit `o` set when its octant `o` is a ghost patch of the next level.
    /// Refined node: 1 when it is kept as a covered patch.
    pub aux: Vec<u8>,
}

/// Reusable work space that turns sorted leaf codes into a topology.
pub(crate) struct Tree {
    domain: Domain,
    box_keys: Vec<u64>,
    rank0: Vec<u32>,
    levels: Vec<TreeLevel>,
    n_levels: usize,
}

impl Tree {
    pub fn new(domain: Domain) -> Tree {
        let [nx, ny, nz] = domain.n0;
        let mut pairs: Vec<(u64, u32)> = Vec::with_capacity((nx * ny * nz) as usize);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    pairs.push((morton_encode([x, y, z]), x + nx * (y + ny * z)));
                }
            }
        }
        pairs.sort_unstable();
        let mut rank0 = vec![0u32; pairs.len()];
        for (rank, &(_, lex)) in pairs.iter().enumerate() {
            rank0[lex as usize] = rank as u32;
        }
        Tree {
            domain,
            box_keys: pairs.iter().map(|p| p.0).collect(),
            rank0,
            levels: Vec::new(),
            n_levels: 0,
        }
    }

    /// Morton codes of the level-0 box in index order.
    pub fn box_keys(&self) -> &[u64] {
        &self.box_keys
    }

    /// Loads the leaves and the absent positions (strictly increasing Morton codes per level)
    /// and creates the refined nodes above them. An absent position is a node that holds no
    /// patch; nothing lies below it. Fails when leaves and absent positions together are not a
    /// complete octree cover of the box.
    pub fn set_leaves(&mut self, leaves: &[Vec<u64>], holes: &[Vec<u64>]) -> Result<(), MeshError> {
        let mut nl = leaves.len();
        while nl > 1 && leaves[nl - 1].is_empty() {
            nl -= 1;
        }
        if nl == 0 || leaves[..nl].iter().all(|l| l.is_empty()) {
            return Err(MeshError::InvalidLeaves("no leaves".into()));
        }
        if nl - 1 > self.domain.max_level() as usize {
            return Err(MeshError::InvalidLeaves(format!(
                "level {} exceeds the deepest level {} of this box",
                nl - 1,
                self.domain.max_level()
            )));
        }
        for (l, lf) in leaves.iter().enumerate().take(nl) {
            if !lf.windows(2).all(|w| w[0] < w[1]) {
                return Err(MeshError::InvalidLeaves(format!(
                    "leaves of level {l} are not unique and sorted"
                )));
            }
        }
        for (l, h) in holes.iter().enumerate() {
            if l >= nl && !h.is_empty() {
                return Err(MeshError::InvalidLeaves(format!(
                    "absent positions on level {l}, below the finest leaves"
                )));
            }
            if !h.windows(2).all(|w| w[0] < w[1]) {
                return Err(MeshError::InvalidLeaves(format!(
                    "absent positions of level {l} are not unique and sorted"
                )));
            }
        }
        while self.levels.len() < nl {
            self.levels.push(TreeLevel::default());
        }
        self.n_levels = nl;

        for l in (0..nl).rev() {
            let (lo, hi) = self.levels.split_at_mut(l + 1);
            let cur = &mut lo[l];
            let mut up = hi.first_mut().filter(|_| l + 1 < nl);
            let n_up = up.as_ref().map_or(0, |u| u.keys.len());
            let incomplete = |at: u64| {
                MeshError::InvalidLeaves(format!(
                    "level {} has an incomplete sibling group near {:?}",
                    l + 1,
                    morton_decode(at)
                ))
            };
            if let Some(up) = up.as_mut() {
                if n_up % CHILDREN != 0 {
                    return Err(incomplete(up.keys[n_up - 1]));
                }
                up.parent.clear();
                up.parent.resize(n_up, 0);
            }
            let lf: &[u64] = &leaves[l];
            let hl: &[u64] = holes.get(l).map_or(&[], |h| h.as_slice());
            cur.keys.clear();
            cur.child.clear();
            cur.keys.reserve(lf.len() + hl.len() + n_up / CHILDREN);
            cur.child.reserve(lf.len() + hl.len() + n_up / CHILDREN);
            let (mut a, mut h) = (0usize, 0usize);
            // Appends the leaves and absent positions below `limit`, which is the next refined
            // node (or the end).
            let mut push_below = |limit: u64, cur: &mut TreeLevel| -> Result<(), MeshError> {
                loop {
                    let ka = lf.get(a).copied().unwrap_or(u64::MAX);
                    let kh = hl.get(h).copied().unwrap_or(u64::MAX);
                    let k = ka.min(kh);
                    if k == u64::MAX || k > limit {
                        return Ok(());
                    }
                    if ka == kh {
                        return Err(MeshError::InvalidLeaves(format!(
                            "level {l}, {:?} is both a leaf and absent",
                            morton_decode(k)
                        )));
                    }
                    if k == limit {
                        return Err(MeshError::InvalidLeaves(format!(
                            "level {l}, {:?} is a leaf or absent and holds finer nodes",
                            morton_decode(k)
                        )));
                    }
                    cur.keys.push(k);
                    if k == ka {
                        cur.child.push(NO_CHILD);
                        a += 1;
                    } else {
                        cur.child.push(ABSENT);
                        h += 1;
                    }
                }
            };
            if let Some(up) = up.as_mut() {
                for g in 0..n_up / CHILDREN {
                    let base = up.keys[CHILDREN * g];
                    if base & 7 != 0 || up.keys[CHILDREN * g + 7] != base + 7 {
                        return Err(incomplete(base));
                    }
                    let group = &up.child[CHILDREN * g..CHILDREN * g + CHILDREN];
                    if group.iter().all(|&c| c == ABSENT) {
                        return Err(MeshError::InvalidLeaves(format!(
                            "the eight absent positions at level {}, {:?} must be one absent \
                             position of the level above",
                            l + 1,
                            morton_decode(base)
                        )));
                    }
                    let pk = base >> 3;
                    push_below(pk, cur)?;
                    let rank = cur.keys.len() as u32;
                    cur.keys.push(pk);
                    cur.child.push((CHILDREN * g) as u32);
                    up.parent[CHILDREN * g..CHILDREN * g + CHILDREN].fill(rank);
                }
            }
            push_below(u64::MAX, cur)?;
        }

        if self.levels[0].keys != self.box_keys {
            return Err(MeshError::InvalidLeaves(format!(
                "the leaves do not tile the {:?} box ({} level-0 nodes, {} expected)",
                self.domain.n0,
                self.levels[0].keys.len(),
                self.box_keys.len()
            )));
        }
        if self.levels[..nl]
            .iter()
            .any(|lv| lv.keys.len() >= MAX_NODES_PER_LEVEL)
        {
            return Err(MeshError::InvalidLeaves(
                "too many patches on one level".into(),
            ));
        }
        Ok(())
    }

    /// Fills the node neighbour tables and the role marks. Fails when the leaves violate the
    /// 2:1 balance.
    pub fn link(&mut self) -> Result<(), MeshError> {
        self.link_level0();
        for l in 1..self.n_levels {
            self.link_level(l);
        }
        for l in 0..self.n_levels {
            self.mark_level(l)?;
        }
        Ok(())
    }

    fn link_level0(&mut self) {
        let lv = &mut self.levels[0];
        let n = lv.keys.len();
        let n0 = self.domain.n0;
        let periodic = self.domain.periodic;
        lv.nbr.clear();
        lv.nbr.resize(n * NBR, -1);
        for i in 0..n {
            let c = morton_decode(lv.keys[i]);
            'slots: for (s, off) in NBR_OFFSETS.iter().enumerate() {
                let mut t = [0u32; 3];
                for a in 0..3 {
                    let e = n0[a] as i64;
                    let mut v = c[a] as i64 + off[a] as i64;
                    if v < 0 || v >= e {
                        if !periodic[a] {
                            continue 'slots;
                        }
                        v = v.rem_euclid(e);
                    }
                    t[a] = v as u32;
                }
                let lex = t[0] + n0[0] * (t[1] + n0[1] * t[2]);
                lv.nbr[i * NBR + s] = self.rank0[lex as usize] as i32;
            }
        }
    }

    fn link_level(&mut self, l: usize) {
        let (lo, hi) = self.levels.split_at_mut(l);
        let prev = &lo[l - 1];
        let TreeLevel {
            keys, parent, nbr, ..
        } = &mut hi[0];
        nbr.clear();
        nbr.resize(keys.len() * NBR, -1);
        let (keys, parent) = (&*keys, &*parent);
        par::chunks_mut(nbr, NBR, |first, rows| {
            for (j, row) in rows.as_chunks_mut::<NBR>().0.iter_mut().enumerate() {
                let c = first + j;
                let p = parent[c] as usize;
                let prow = &prev.nbr[p * NBR..p * NBR + NBR];
                let lut = &CHILD_NBR[(keys[c] & 7) as usize];
                for s in 0..NBR {
                    let (pn, co) = lut[s];
                    let n = prow[pn as usize];
                    // A parent slot inside a coarser leaf (n <= -2) breaks the balance; it is
                    // reported by `mark_level` for the parent, so the child slot stays -1.
                    if n >= 0 {
                        let cb = prev.child[n as usize];
                        row[s] = if cb == NO_CHILD {
                            -2 - (n * CHILDREN as i32 + co as i32)
                        } else if cb == ABSENT {
                            -1
                        } else {
                            (cb + co as u32) as i32
                        };
                    }
                }
            }
        });
    }

    fn mark_level(&mut self, l: usize) -> Result<(), MeshError> {
        let n_levels = self.n_levels;
        let (lo, hi) = self.levels.split_at_mut(l + 1);
        let next = if l + 1 < n_levels { Some(&hi[0]) } else { None };
        let (above, lo) = lo.split_at_mut(l);
        // Roles of the level above, marked before this one.
        let up_aux: Option<&[u8]> = above.last().map(|u| u.aux.as_slice());
        let TreeLevel {
            keys,
            parent,
            child,
            nbr,
            aux,
            ..
        } = &mut lo[0];
        let (child, nbr, parent) = (&*child, &*nbr, &*parent);
        aux.clear();
        aux.resize(child.len(), 0);
        par::chunks_mut(aux, 1, |first, out| {
            for (j, a) in out.iter_mut().enumerate() {
                let i = first + j;
                let row = &nbr[i * NBR..i * NBR + NBR];
                if child[i] == ABSENT {
                    continue;
                }
                if child[i] != NO_CHILD {
                    if row.iter().any(|&n| n <= -2) {
                        *a = AUX_UNBALANCED;
                    } else if row.iter().any(|&n| n >= 0 && child[n as usize] == NO_CHILD) {
                        *a = 1;
                    } else if up_aux.is_some_and(|u| u[parent[i] as usize] == 1) {
                        // A covered patch holds the mean of its children, so its refined
                        // children are kept as covered too. Without absent positions they
                        // always are already: the children that face the leaf next to the
                        // parent are leaves (2:1), and all eight siblings touch each other.
                        // An absent child can take the place of that leaf.
                        *a = 1;
                    }
                    continue;
                }
                let Some(next) = next else { continue };
                if !row.iter().any(|&n| n >= 0 && child[n as usize] < ABSENT) {
                    continue;
                }
                // An octant of this leaf is a ghost patch when one of its 26 neighbours on the
                // next level is a leaf there.
                let mut mask = 0u8;
                for (o, lut) in CHILD_NBR.iter().enumerate() {
                    for &(pn, co) in lut.iter() {
                        let n = row[pn as usize];
                        if n >= 0 {
                            let cb = child[n as usize];
                            if cb < ABSENT && next.child[(cb + co as u32) as usize] == NO_CHILD {
                                mask |= 1 << o;
                                break;
                            }
                        }
                    }
                }
                *a = mask;
            }
        });
        for i in 0..child.len() {
            if child[i] < ABSENT && aux[i] == AUX_UNBALANCED {
                return Err(MeshError::Unbalanced {
                    level: l as u8,
                    coords: morton_decode(keys[i]),
                });
            }
        }
        Ok(())
    }

    /// Patch counts per level. Valid after [`Tree::link`].
    pub fn level_counts(&self) -> Vec<Counts> {
        let mut out = vec![Counts::default(); self.n_levels];
        for l in 0..self.n_levels {
            let lv = &self.levels[l];
            let mut real = 0u64;
            let mut covered = 0u64;
            let mut ghost_below = 0u64;
            for i in 0..lv.child.len() {
                if lv.child[i] == NO_CHILD {
                    real += 1;
                    ghost_below += lv.aux[i].count_ones() as u64;
                } else if lv.child[i] != ABSENT {
                    covered += (lv.aux[i] == 1) as u64;
                }
            }
            out[l].real = real;
            out[l].covered = covered;
            if l + 1 < self.n_levels {
                out[l + 1].ghost = ghost_below;
            }
        }
        out
    }

    /// Patch counts over all levels. Valid after [`Tree::link`].
    pub fn counts(&self) -> Counts {
        self.level_counts()
            .into_iter()
            .fold(Counts::default(), |a, b| a + b)
    }

    /// Assigns global indices and writes the patch tables. Valid after [`Tree::link`].
    pub fn topology(&self) -> Result<Topology, MeshError> {
        let nl = self.n_levels;
        let counts = self.level_counts();
        let total: u64 = counts.iter().map(|c| c.patches()).sum();
        if total >= i32::MAX as u64 {
            return Err(MeshError::InvalidLeaves(format!(
                "{total} patches exceed the index type"
            )));
        }

        let mut ranges = Vec::with_capacity(nl);
        let mut ghost_off = Vec::with_capacity(nl + 1);
        let mut cov_off = Vec::with_capacity(nl + 1);
        let (mut at, mut g_at, mut c_at) = (0u32, 0u32, 0u32);
        for c in &counts {
            let r0 = at;
            let r1 = r0 + c.real as u32;
            let r2 = r1 + c.ghost as u32;
            let r3 = r2 + c.covered as u32;
            ranges.push([r0, r1, r2, r3]);
            ghost_off.push(g_at);
            cov_off.push(c_at);
            at = r3;
            g_at += c.ghost as u32;
            c_at += c.covered as u32;
        }
        ghost_off.push(g_at);
        cov_off.push(c_at);

        // Patch index of every node (-1 for a refined node that is not kept) and, for leaves,
        // the index of their first ghost octant on the next level.
        let mut node_patch: Vec<Vec<i32>> = Vec::with_capacity(nl);
        let mut ghost_base: Vec<Vec<u32>> = Vec::with_capacity(nl);
        for l in 0..nl {
            let lv = &self.levels[l];
            let n = lv.keys.len();
            let mut np = vec![-1i32; n];
            let mut gb = vec![0u32; if l + 1 < nl { n } else { 0 }];
            let mut real = ranges[l][0];
            let mut cov = ranges[l][2];
            let mut ghost = if l + 1 < nl { ranges[l + 1][1] } else { 0 };
            for i in 0..n {
                if lv.child[i] == NO_CHILD {
                    np[i] = real as i32;
                    real += 1;
                    if l + 1 < nl {
                        gb[i] = ghost;
                        ghost += lv.aux[i].count_ones();
                    }
                } else if lv.child[i] != ABSENT && lv.aux[i] == 1 {
                    np[i] = cov as i32;
                    cov += 1;
                }
            }
            node_patch.push(np);
            ghost_base.push(gb);
        }

        let total = total as usize;
        let mut morton = vec![0u64; total];
        let mut nbr = vec![-1i32; total * NBR];
        let mut ghost_src = vec![-1i32; g_at as usize];
        let mut cov_children = vec![-1i32; c_at as usize * CHILDREN];

        for l in 0..nl {
            let lv = &self.levels[l];
            let r = ranges[l];
            let n_level = (r[3] - r[0]) as usize;
            let n_real = (r[1] - r[0]) as usize;
            let n_ghost = (r[2] - r[1]) as usize;

            // Where each patch of the level comes from: a node of this level (real, covered) or
            // octant `o` of leaf `n` one level up, stored as `n * 8 + o` (ghost).
            let mut origin = vec![0u32; n_level];
            {
                let (mut real, mut cov) = (0usize, n_real + n_ghost);
                for i in 0..lv.keys.len() {
                    if lv.child[i] == NO_CHILD {
                        origin[real] = i as u32;
                        real += 1;
                    } else if lv.child[i] != ABSENT && lv.aux[i] == 1 {
                        origin[cov] = i as u32;
                        cov += 1;
                    }
                }
                if l > 0 {
                    let up = &self.levels[l - 1];
                    let mut g = n_real;
                    for i in 0..up.keys.len() {
                        if up.child[i] == NO_CHILD && up.aux[i] != 0 {
                            for o in 0..CHILDREN {
                                if (up.aux[i] >> o) & 1 == 1 {
                                    origin[g] = (i * CHILDREN + o) as u32;
                                    g += 1;
                                }
                            }
                        }
                    }
                    debug_assert_eq!(g, n_real + n_ghost);
                }
            }

            let np = &node_patch[l];
            let up = if l > 0 {
                Some(&self.levels[l - 1])
            } else {
                None
            };
            let up_gb: &[u32] = if l > 0 { &ghost_base[l - 1] } else { &[] };
            let ghost_index = |leaf: usize, o: usize, mask: u8| -> i32 {
                if (mask >> o) & 1 == 1 {
                    (up_gb[leaf] + (mask & ((1u8 << o) - 1)).count_ones()) as i32
                } else {
                    -1
                }
            };
            let origin = &origin;
            let level_rows = &mut nbr[r[0] as usize * NBR..r[3] as usize * NBR];
            par::chunks_mut(level_rows, NBR, |first, rows| {
                for (j, row) in rows.as_chunks_mut::<NBR>().0.iter_mut().enumerate() {
                    let local = first + j;
                    if local >= n_real && local < n_real + n_ghost {
                        let Some(up) = up else { continue };
                        let leaf = origin[local] as usize / CHILDREN;
                        let o = origin[local] as usize % CHILDREN;
                        let prow = &up.nbr[leaf * NBR..leaf * NBR + NBR];
                        for (s, &(pn, co)) in CHILD_NBR[o].iter().enumerate() {
                            let m = prow[pn as usize];
                            if m >= 0 {
                                let cb = up.child[m as usize];
                                row[s] = if cb == NO_CHILD {
                                    ghost_index(m as usize, co as usize, up.aux[m as usize])
                                } else if cb == ABSENT {
                                    -1
                                } else {
                                    np[(cb + co as u32) as usize]
                                };
                            }
                        }
                    } else {
                        let i = origin[local] as usize;
                        let nrow = &lv.nbr[i * NBR..i * NBR + NBR];
                        for s in 0..NBR {
                            let e = nrow[s];
                            row[s] = if e >= 0 {
                                np[e as usize]
                            } else if e == -1 {
                                -1
                            } else {
                                let Some(up) = up else { continue };
                                let code = (-2 - e) as usize;
                                ghost_index(
                                    code / CHILDREN,
                                    code % CHILDREN,
                                    up.aux[code / CHILDREN],
                                )
                            };
                        }
                    }
                }
            });

            for local in 0..n_level {
                let p = r[0] as usize + local;
                if local >= n_real && local < n_real + n_ghost {
                    let leaf = origin[local] as usize / CHILDREN;
                    let o = origin[local] as usize % CHILDREN;
                    morton[p] = (self.levels[l - 1].keys[leaf] << 3) | o as u64;
                    ghost_src[ghost_off[l] as usize + local - n_real] = node_patch[l - 1][leaf];
                } else {
                    let i = origin[local] as usize;
                    morton[p] = lv.keys[i];
                    if local >= n_real + n_ghost {
                        let k = cov_off[l] as usize + local - n_real - n_ghost;
                        let cb = lv.child[i] as usize;
                        for o in 0..CHILDREN {
                            let c = node_patch[l + 1][cb + o];
                            // An absent child has no patch: its slot stays -1.
                            if c < 0 && self.levels[l + 1].child[cb + o] != ABSENT {
                                return Err(MeshError::Invariant(format!(
                                    "child {o} of the covered patch at level {l}, {:?} is not kept",
                                    morton_decode(lv.keys[i])
                                )));
                            }
                            cov_children[k * CHILDREN + o] = c;
                        }
                    }
                }
            }
        }

        let mut holes: Vec<Vec<u64>> = (0..nl)
            .map(|l| {
                let lv = &self.levels[l];
                (0..lv.keys.len())
                    .filter(|&i| lv.child[i] == ABSENT)
                    .map(|i| lv.keys[i])
                    .collect()
            })
            .collect();
        while holes.last().is_some_and(|h| h.is_empty()) {
            holes.pop();
        }

        Ok(Topology {
            domain: self.domain,
            holes,
            ranges,
            morton,
            nbr,
            ghost_src,
            ghost_off,
            cov_children,
            cov_off,
        })
    }

    /// Heap bytes currently reserved by the work space.
    pub fn memory_bytes(&self) -> usize {
        let mut b = self.box_keys.capacity() * 8 + self.rank0.capacity() * 4;
        for lv in &self.levels {
            b += lv.keys.capacity() * 8
                + lv.parent.capacity() * 4
                + lv.child.capacity() * 4
                + lv.nbr.capacity() * 4
                + lv.aux.capacity();
        }
        b
    }
}
