//! From refine and coarsen marks to a new topology and the map that moves the field data.
//!
//! One call changes the level of a leaf by at most one. Refinement has priority: a refined
//! leaf drags its coarser neighbours along (2:1 balance across faces, edges and corners), and a
//! sibling group is merged only when that cannot break the balance.

use crate::bands::Bands;
use crate::build::Tree;
use crate::error::MeshError;
use crate::key::{CHILD_NBR, CHILDREN, DIR_OCTANT, Role};
use crate::topology::{Counts, Topology};
use lbm_core::{NBR, NBR_SELF};

/// Where the data of a new patch comes from.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferKind {
    /// The same real patch existed: copy it. `src` is its old index.
    Copy = 0,
    /// The old real parent was refined: prolong (reconstruct) octant `morton & 7` of it.
    /// `src` is the old index of the parent.
    Prolong = 1,
    /// Eight old real children were merged: restrict them. `src` is the old index of child 0;
    /// the eight children are `src..src + 8` in octant order.
    Restrict = 2,
    /// Ghost or covered patch: derived data, to be filled by the regular ghost reconstruction
    /// or restriction once the real patches are in place. `src` is the old index when the same
    /// patch existed in the same role, otherwise -1.
    Fresh = 3,
}

impl TransferKind {
    pub fn from_u8(v: u8) -> Option<TransferKind> {
        match v {
            0 => Some(TransferKind::Copy),
            1 => Some(TransferKind::Prolong),
            2 => Some(TransferKind::Restrict),
            3 => Some(TransferKind::Fresh),
            _ => None,
        }
    }
}

/// For every patch of the new topology, where its data comes from in the old one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferMap {
    /// [`TransferKind`] as `u8`, one per new patch.
    pub kind: Vec<u8>,
    /// Old patch index, see [`TransferKind`]. One per new patch.
    pub src: Vec<i32>,
    /// Per new level: the level holds the same patches in the same roles and order as before.
    /// Its level-relative indices and neighbour table are then unchanged; global indices shift
    /// by the change in the patch count of the levels below.
    pub level_unchanged: Vec<bool>,
    /// Number of entries of each kind, indexed by `TransferKind as usize`.
    pub counts: [usize; 4],
}

impl TransferMap {
    /// The map from a topology to itself.
    pub fn identity(topo: &Topology) -> TransferMap {
        let np = topo.num_patches();
        let mut kind = vec![TransferKind::Fresh as u8; np];
        let mut counts = [0usize; 4];
        for l in 0..topo.num_levels() {
            for p in topo.real_range(l) {
                kind[p as usize] = TransferKind::Copy as u8;
            }
            counts[TransferKind::Copy as usize] += topo.real_range(l).len();
        }
        counts[TransferKind::Fresh as usize] = np - counts[0];
        TransferMap {
            kind,
            src: (0..np as i32).collect(),
            level_unchanged: vec![true; topo.num_levels()],
            counts,
        }
    }

    pub fn kind_of(&self, new_patch: u32) -> TransferKind {
        TransferKind::from_u8(self.kind[new_patch as usize]).unwrap_or(TransferKind::Fresh)
    }

    /// True when no patch was created, removed or renumbered.
    pub fn is_identity(&self) -> bool {
        self.counts[TransferKind::Prolong as usize] == 0
            && self.counts[TransferKind::Restrict as usize] == 0
            && self.level_unchanged.iter().all(|&u| u)
            && self.src.iter().enumerate().all(|(i, &s)| s == i as i32)
    }

    /// New patches of one level with the given kind, in index order: the launch list of the
    /// kernel that performs that kind of transfer.
    pub fn list(&self, new: &Topology, level: usize, kind: TransferKind) -> Vec<u32> {
        new.level_range(level)
            .filter(|&p| self.kind[p as usize] == kind as u8)
            .collect()
    }
}

/// Constraints of one adaptation step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptOptions {
    /// Finest level that may exist.
    pub max_level: u8,
    /// Only patches of this level or finer are created or removed (1 = everything).
    pub min_level: u8,
    /// Patches around every refinement request that are refined too, and patch groups around
    /// everything that stays fine that are not merged.
    pub buffer: u8,
}

impl AdaptOptions {
    pub(crate) fn validate(&self, topo: &Topology) -> Result<(), MeshError> {
        let deepest = topo.domain().max_level();
        if self.max_level > deepest {
            return Err(MeshError::InvalidInput(format!(
                "max_level {} exceeds the deepest level {} this box can address",
                self.max_level, deepest
            )));
        }
        if self.min_level == 0 {
            return Err(MeshError::InvalidInput(
                "min_level must be at least 1 (level 0 is never created or removed)".into(),
            ));
        }
        Ok(())
    }
}

/// Result of [`adapt`].
#[derive(Clone, Debug)]
pub struct Adapted {
    pub topology: Topology,
    pub transfer: TransferMap,
    /// Old real patches that were refined (the buffer and the balance included).
    pub refined: usize,
    /// Sibling groups of eight that were merged.
    pub coarsened_groups: usize,
}

/// Applies explicit marks. `refine` and `coarsen` hold one flag per old patch (entries of
/// ghost and covered patches are ignored). A patch is refined when it is marked, lies in the
/// buffer of a marked patch or must follow for the 2:1 balance. A sibling group is merged when
/// all eight are real, all are marked `coarsen`, none is refined and the balance and the buffer
/// allow it.
pub fn adapt(
    old: &Topology,
    opts: &AdaptOptions,
    refine: &[bool],
    coarsen: &[bool],
) -> Result<Adapted, MeshError> {
    adapt_locked(old, opts, refine, coarsen, Vec::new())
}

/// [`adapt`] with wall bands: a patch of a band is neither refined nor merged, whatever the
/// marks, the buffer and the 2:1 balance ask for. A refinement that would need a band patch to
/// follow is dropped together with everything that depends on it. `old` must hold the bands
/// and the absent positions of `bands` ([`Bands::matches`]); a mesh that starts from
/// [`Bands::base`] and is only changed through the `_pinned` functions always does.
pub fn adapt_pinned(
    old: &Topology,
    opts: &AdaptOptions,
    refine: &[bool],
    coarsen: &[bool],
    bands: &Bands,
) -> Result<Adapted, MeshError> {
    let lock = bands.locks(old)?;
    adapt_locked(old, opts, refine, coarsen, lock)
}

fn adapt_locked(
    old: &Topology,
    opts: &AdaptOptions,
    refine: &[bool],
    coarsen: &[bool],
    lock: Vec<u8>,
) -> Result<Adapted, MeshError> {
    opts.validate(old)?;
    let np = old.num_patches();
    if refine.len() != np || coarsen.len() != np {
        return Err(MeshError::InvalidInput(format!(
            "marks have {} and {} entries for {} patches",
            refine.len(),
            coarsen.len(),
            np
        )));
    }
    let mut e = Engine::new(old, *opts);
    e.lock = lock;
    for l in 0..old.num_levels() {
        let can_refine = e.can_refine(l);
        let can_coarsen = e.can_coarsen(l);
        for p in old.real_range(l) {
            let p = p as usize;
            let mut s = 0u8;
            if refine[p] && can_refine {
                s |= SEED;
            }
            // A refine mark that cannot be honoured (finest level) still forbids merging.
            if coarsen[p] && can_coarsen && !refine[p] {
                s |= COK;
            }
            e.st[p] = s;
        }
    }
    e.decide(None, u8::MAX);
    let (topology, transfer) = e.finish()?;
    Ok(Adapted {
        topology,
        transfer,
        refined: e.n_refine,
        coarsened_groups: e.n_groups,
    })
}

/// `Engine::lock` value of a wall band patch.
pub(crate) const LOCK_BAND: u8 = 1;
/// `Engine::lock` value of a real patch that can never be merged: it is a leaf of the coarsest
/// mesh that holds the bands.
pub(crate) const LOCK_NEXT: u8 = 2;

// Per-patch state bits of one decision pass.
/// Refinement requested by the caller.
pub(crate) const SEED: u8 = 1;
/// Requested, the buffer included.
const REQ: u8 = 2;
/// Will be refined.
const REF: u8 = 4;
/// Reached by the buffer sweep.
const VIS: u8 = 8;
/// The caller allows merging this patch with its siblings.
pub(crate) const COK: u8 = 16;
/// Must not be merged: the parent lies in the buffer of a request.
const VETO: u8 = 32;
/// Member of a sibling group that is still a merge candidate.
const CAND: u8 = 64;
/// Member of a sibling group that will be merged.
const GRP: u8 = 128;

/// Decision pass over one old topology. The work space is reused between passes.
pub(crate) struct Engine<'a> {
    topo: &'a Topology,
    opts: AdaptOptions,
    /// State bits per old patch. The caller sets `SEED` and `COK` on real patches (and clears
    /// everything else) before [`Engine::decide`].
    pub st: Vec<u8>,
    /// Per old patch: `LOCK_BAND` for a real patch that must keep its level (wall band),
    /// `LOCK_NEXT` for a real patch that the bands and the 2:1 balance keep from ever being
    /// merged. Empty when there are no bands.
    pub lock: Vec<u8>,
    deny: Vec<u8>,
    frontier: Vec<u32>,
    next: Vec<u32>,
    cand: Vec<u32>,
    keep: Vec<u32>,
    drop: Vec<u32>,
    leaves: Vec<Vec<u64>>,
    okind: Vec<Vec<u8>>,
    osrc: Vec<Vec<i32>>,
    tree: Tree,
    pub n_refine: usize,
    pub n_groups: usize,
}

impl<'a> Engine<'a> {
    pub fn new(topo: &'a Topology, opts: AdaptOptions) -> Engine<'a> {
        Engine {
            topo,
            opts,
            st: vec![0u8; topo.num_patches()],
            lock: Vec::new(),
            deny: Vec::new(),
            frontier: Vec::new(),
            next: Vec::new(),
            cand: Vec::new(),
            keep: Vec::new(),
            drop: Vec::new(),
            leaves: Vec::new(),
            okind: Vec::new(),
            osrc: Vec::new(),
            tree: Tree::new(topo.domain()),
            n_refine: 0,
            n_groups: 0,
        }
    }

    /// A real patch of `level` may be replaced by its children.
    pub fn can_refine(&self, level: usize) -> bool {
        level < self.opts.max_level as usize && level + 1 >= self.opts.min_level as usize
    }

    /// Real patches of `level` may be merged into their parent.
    pub fn can_coarsen(&self, level: usize) -> bool {
        level >= 1 && level >= self.opts.min_level as usize
    }

    #[inline]
    fn ghost_src_of(&self, level: usize, ghost: u32) -> usize {
        let t = self.topo;
        t.ghost_src[(t.ghost_off[level] + ghost - t.ranges[level][1]) as usize] as usize
    }

    #[inline]
    fn children_at(&self, level: usize, covered: u32) -> &'a [i32] {
        let t = self.topo;
        let i = (t.cov_off[level] + covered - t.ranges[level][2]) as usize * CHILDREN;
        &t.cov_children[i..i + CHILDREN]
    }

    /// Turns the `SEED` and `COK` bits into the final refine set (`REF`) and merge set (`GRP`).
    ///
    /// `parent_req`, when given, holds for child 0 of every complete real sibling group the
    /// level its parent's region is required to have; a group whose parent must stay refined is
    /// not merged. `req_cap` limits those requirements.
    pub fn decide(&mut self, parent_req: Option<&[u8]>, req_cap: u8) {
        let t = self.topo;
        let nl = t.num_levels();
        let buffer = self.opts.buffer as usize;
        let locked = !self.lock.is_empty();

        for l in 0..nl {
            for p in t.real_range(l) {
                let mut s = self.st[p as usize] & (SEED | COK);
                if locked && self.lock[p as usize] == LOCK_BAND {
                    s = 0;
                }
                self.st[p as usize] = if s & SEED != 0 { s | REQ } else { s };
            }
            let r = t.ranges[l];
            self.st[r[1] as usize..r[3] as usize].fill(0);
        }

        if buffer > 0 {
            for l in 0..nl {
                self.sweep_buffer(l, buffer);
            }
        }

        // Balance: a refined leaf needs every touching leaf at its own level or finer. The
        // coarser leaves that touch it are the sources of its ghost neighbours.
        for l in 0..nl {
            for p in t.real_range(l) {
                if self.st[p as usize] & REQ != 0 {
                    self.st[p as usize] |= REF;
                }
            }
        }
        self.close_refinement();

        // Refinement that would create patches below `min_level`, or that asks a locked patch
        // to follow, is dropped together with everything that depends on it; then the closure
        // is rebuilt from what remains.
        if self.opts.min_level > 1 || locked {
            self.deny.clear();
            self.deny.resize(t.num_patches(), 0);
            let mut any = false;
            for l in 0..nl {
                let r = t.ranges[l];
                for x in r[0]..r[1] {
                    if self.st[x as usize] & REF == 0 {
                        continue;
                    }
                    let mut denied = l + 1 < self.opts.min_level as usize
                        || (locked && self.lock[x as usize] == LOCK_BAND);
                    if !denied {
                        for &y in t.nbr_of(x) {
                            if y >= r[1] as i32
                                && y < r[2] as i32
                                && self.deny[self.ghost_src_of(l, y as u32)] != 0
                            {
                                denied = true;
                                break;
                            }
                        }
                    }
                    if denied {
                        self.deny[x as usize] = 1;
                        any = true;
                    }
                }
            }
            if any {
                for l in 0..nl {
                    for p in t.real_range(l) {
                        let p = p as usize;
                        self.st[p] &= !REF;
                        if self.st[p] & REQ != 0 && self.deny[p] == 0 {
                            self.st[p] |= REF;
                        }
                    }
                }
                self.close_refinement();
            }
        }

        self.n_refine = 0;
        for l in 0..nl {
            for p in t.real_range(l) {
                self.n_refine += (self.st[p as usize] & REF != 0) as usize;
            }
        }

        // Merging, finest level first so that a level can rely on the decisions of the level
        // above it.
        self.n_groups = 0;
        let lowest = (self.opts.min_level as usize).max(1);
        for l in (lowest..nl).rev() {
            self.merge_level(l, buffer, parent_req, req_cap);
        }
    }

    /// Marks the buffer around the seeds of one level: `buffer` steps over the 26 neighbours.
    /// Real neighbours are requested too, the coarser leaf under a ghost neighbour is
    /// requested, and the children of a covered neighbour must not be merged.
    fn sweep_buffer(&mut self, l: usize, buffer: usize) {
        let t = self.topo;
        let r = t.ranges[l];
        self.frontier.clear();
        for p in r[0]..r[1] {
            if self.st[p as usize] & SEED != 0 {
                self.st[p as usize] |= VIS;
                self.frontier.push(p);
            }
        }
        if self.frontier.is_empty() {
            return;
        }
        let refine_here = self.can_refine(l);
        let refine_up = l > 0 && self.can_refine(l - 1);
        let finer_real_end = if l + 1 < t.num_levels() {
            t.ranges[l + 1][1]
        } else {
            0
        };
        for _ in 0..buffer {
            self.next.clear();
            for fi in 0..self.frontier.len() {
                let x = self.frontier[fi];
                for (s, &y) in t.nbr_of(x).iter().enumerate() {
                    if s == NBR_SELF || y < 0 {
                        continue;
                    }
                    let y = y as u32;
                    if y < r[1] {
                        if self.st[y as usize] & VIS == 0 {
                            self.st[y as usize] |= VIS | if refine_here { REQ } else { 0 };
                            self.next.push(y);
                        }
                    } else if y < r[2] {
                        if refine_up {
                            let src = self.ghost_src_of(l, y);
                            self.st[src] |= REQ;
                        }
                    } else if self.st[y as usize] & VIS == 0 {
                        self.st[y as usize] |= VIS;
                        for &c in self.children_at(l, y) {
                            if (c as u32) < finer_real_end {
                                self.st[c as usize] |= VETO;
                            }
                        }
                        self.next.push(y);
                    }
                }
            }
            std::mem::swap(&mut self.frontier, &mut self.next);
            if self.frontier.is_empty() {
                break;
            }
        }
    }

    /// Extends `REF` to every coarser leaf that touches a refined leaf, finest level first.
    fn close_refinement(&mut self) {
        let t = self.topo;
        for l in (1..t.num_levels()).rev() {
            let r = t.ranges[l];
            if r[1] == r[2] {
                continue;
            }
            for x in r[0]..r[1] {
                if self.st[x as usize] & REF == 0 {
                    continue;
                }
                for &y in t.nbr_of(x) {
                    if y >= r[1] as i32 && y < r[2] as i32 {
                        let src = self.ghost_src_of(l, y as u32);
                        self.st[src] |= REF;
                    }
                }
            }
        }
    }

    /// Chooses the sibling groups of level `l` that are merged.
    fn merge_level(&mut self, l: usize, buffer: usize, parent_req: Option<&[u8]>, req_cap: u8) {
        let t = self.topo;
        let r = t.ranges[l];
        self.cand.clear();
        let mut i = r[0];
        while i + 8 <= r[1] {
            let m = t.morton[i as usize];
            if m & 7 != 0 || t.morton[i as usize + 7] != m + 7 {
                i += 1;
                continue;
            }
            let base = i as usize;
            let free = parent_req.is_none_or(|q| (q[base].min(req_cap) as usize) < l);
            if free && (0..CHILDREN).all(|o| self.st[base + o] & (COK | REF | VETO) == COK) {
                for o in 0..CHILDREN {
                    self.st[base + o] |= CAND;
                }
                self.cand.push(i);
            }
            i += 8;
        }

        // Erosion: a group stays a candidate only while all 26 neighbouring groups are
        // candidates too, already coarser, or outside the box. This keeps the interface
        // `buffer` parent patches away from everything that stays fine. Not counted as fine:
        // a band patch (the band carries its own margin) and a patch that may be merged but
        // never can be, because the bands need it. Otherwise a mesh that was refined next to a
        // band could not return to where it started.
        let locked = !self.lock.is_empty();
        for _ in 0..buffer {
            if self.cand.is_empty() {
                break;
            }
            self.keep.clear();
            self.drop.clear();
            for ci in 0..self.cand.len() {
                let i = self.cand[ci];
                let mut ok = true;
                for s in 0..NBR {
                    if s == NBR_SELF {
                        continue;
                    }
                    let y = t.nbr[(i as usize + DIR_OCTANT[s] as usize) * NBR + s];
                    if y < 0 {
                        continue;
                    }
                    let y = y as u32;
                    let fine = y < r[1]
                        && self.st[y as usize] & CAND == 0
                        && !(locked
                            && match self.lock[y as usize] {
                                LOCK_BAND => true,
                                LOCK_NEXT => self.st[y as usize] & COK != 0,
                                _ => false,
                            });
                    if fine || y >= r[2] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.keep.push(i);
                } else {
                    self.drop.push(i);
                }
            }
            if self.drop.is_empty() {
                break;
            }
            for di in 0..self.drop.len() {
                let base = self.drop[di] as usize;
                for o in 0..CHILDREN {
                    self.st[base + o] &= !CAND;
                }
            }
            std::mem::swap(&mut self.cand, &mut self.keep);
        }

        // Balance: after the merge the parent is a leaf of level l - 1, so nothing that touches
        // the group may end up finer than level l. With erosion this holds by construction,
        // except next to the patches the erosion lets pass on behalf of a band.
        if buffer == 0 || locked {
            self.keep.clear();
            let finer_real_end = if l + 1 < t.num_levels() {
                t.ranges[l + 1][1]
            } else {
                0
            };
            for ci in 0..self.cand.len() {
                let i = self.cand[ci];
                let mut ok = true;
                'group: for o in 0..CHILDREN {
                    let x = i as usize + o;
                    for s in 0..NBR {
                        if CHILD_NBR[o][s].0 as usize == NBR_SELF {
                            continue;
                        }
                        let y = t.nbr[x * NBR + s];
                        if y < 0 {
                            continue;
                        }
                        let y = y as u32;
                        if y < r[1] {
                            if self.st[y as usize] & REF != 0 {
                                ok = false;
                                break 'group;
                            }
                        } else if y >= r[2] {
                            let merged = self.children_at(l, y).iter().all(|&c| {
                                (c as u32) < finer_real_end && self.st[c as usize] & GRP != 0
                            });
                            if !merged {
                                ok = false;
                                break 'group;
                            }
                        }
                    }
                }
                if ok {
                    self.keep.push(i);
                }
            }
            std::mem::swap(&mut self.cand, &mut self.keep);
        }

        for ci in 0..self.cand.len() {
            let base = self.cand[ci] as usize;
            for o in 0..CHILDREN {
                self.st[base + o] |= GRP;
            }
        }
        self.n_groups += self.cand.len();
    }

    /// Writes the leaves of the new topology per level in Morton order, with the origin of each
    /// when `with_origin` is set.
    fn collect_leaves(&mut self, with_origin: bool) {
        let t = self.topo;
        let nl = t.num_levels();
        let new_nl = nl + 1;
        self.leaves.resize_with(new_nl, Vec::new);
        self.okind.resize_with(new_nl, Vec::new);
        self.osrc.resize_with(new_nl, Vec::new);
        let st = &self.st;
        let morton = &t.morton;
        for l in 0..new_nl {
            let keys = &mut self.leaves[l];
            let okind = &mut self.okind[l];
            let osrc = &mut self.osrc[l];
            keys.clear();
            okind.clear();
            osrc.clear();
            // Three sorted sources: kept leaves of this level, children of refined leaves of
            // the level above, parents of merged groups of the level below.
            let (mut a, a_end) = if l < nl {
                (t.ranges[l][0], t.ranges[l][1])
            } else {
                (0, 0)
            };
            let (mut b, b_end) = if l >= 1 {
                (t.ranges[l - 1][0], t.ranges[l - 1][1])
            } else {
                (0, 0)
            };
            let (mut c, c_end) = if l + 1 < nl {
                (t.ranges[l + 1][0], t.ranges[l + 1][1])
            } else {
                (0, 0)
            };
            let mut bo = 0u64;
            let skip_a = |mut a: u32| {
                while a < a_end && st[a as usize] & (REF | GRP) != 0 {
                    a += 1;
                }
                a
            };
            let skip_b = |mut b: u32| {
                while b < b_end && st[b as usize] & REF == 0 {
                    b += 1;
                }
                b
            };
            let skip_c = |mut c: u32| {
                while c < c_end && (st[c as usize] & GRP == 0 || morton[c as usize] & 7 != 0) {
                    c += 1;
                }
                c
            };
            a = skip_a(a);
            b = skip_b(b);
            c = skip_c(c);
            loop {
                let ka = if a < a_end {
                    morton[a as usize]
                } else {
                    u64::MAX
                };
                let kb = if b < b_end {
                    (morton[b as usize] << 3) | bo
                } else {
                    u64::MAX
                };
                let kc = if c < c_end {
                    morton[c as usize] >> 3
                } else {
                    u64::MAX
                };
                let k = ka.min(kb).min(kc);
                if k == u64::MAX {
                    break;
                }
                keys.push(k);
                if k == ka {
                    if with_origin {
                        okind.push(TransferKind::Copy as u8);
                        osrc.push(a as i32);
                    }
                    a = skip_a(a + 1);
                } else if k == kb {
                    if with_origin {
                        okind.push(TransferKind::Prolong as u8);
                        osrc.push(b as i32);
                    }
                    bo += 1;
                    if bo == CHILDREN as u64 {
                        bo = 0;
                        b = skip_b(b + 1);
                    }
                } else {
                    if with_origin {
                        okind.push(TransferKind::Restrict as u8);
                        osrc.push(c as i32);
                    }
                    c = skip_c(c + CHILDREN as u32);
                }
            }
        }
    }

    /// Patch counts of the topology the current decisions lead to.
    pub fn count(&mut self) -> Result<Counts, MeshError> {
        self.collect_leaves(false);
        self.tree.set_leaves(&self.leaves, &self.topo.holes)?;
        self.tree.link()?;
        Ok(self.tree.counts())
    }

    /// Builds the topology the current decisions lead to and its transfer map.
    pub fn finish(&mut self) -> Result<(Topology, TransferMap), MeshError> {
        self.collect_leaves(true);
        self.tree.set_leaves(&self.leaves, &self.topo.holes)?;
        self.tree.link()?;
        let new = self.tree.topology()?;
        let old = self.topo;
        let np = new.num_patches();
        let mut kind = vec![TransferKind::Fresh as u8; np];
        let mut src = vec![-1i32; np];
        let mut counts = [0usize; 4];
        let mut level_unchanged = vec![false; new.num_levels()];
        for l in 0..new.num_levels() {
            let r = new.ranges[l];
            let n_real = (r[1] - r[0]) as usize;
            debug_assert_eq!(n_real, self.okind[l].len());
            kind[r[0] as usize..r[1] as usize].copy_from_slice(&self.okind[l][..n_real]);
            src[r[0] as usize..r[1] as usize].copy_from_slice(&self.osrc[l][..n_real]);
            for &k in &self.okind[l][..n_real] {
                counts[k as usize] += 1;
            }
            counts[TransferKind::Fresh as usize] += (r[3] - r[1]) as usize;
            if l >= old.num_levels() {
                continue;
            }
            // Ghost and covered patches that existed in the same role keep a link to their old
            // index. Both lists are sorted, so one merge pass finds them.
            for role in [Role::Ghost, Role::Covered] {
                let nr = new.role_range(l, role);
                let or = old.role_range(l, role);
                let mut j = or.start;
                for p in nr {
                    let m = new.morton[p as usize];
                    while j < or.end && old.morton[j as usize] < m {
                        j += 1;
                    }
                    if j < or.end && old.morton[j as usize] == m {
                        src[p as usize] = j as i32;
                    }
                }
            }
            let q = old.ranges[l];
            level_unchanged[l] = (1..4).all(|k| r[k] - r[0] == q[k] - q[0])
                && new.morton[r[0] as usize..r[3] as usize]
                    == old.morton[q[0] as usize..q[3] as usize];
        }
        Ok((
            new,
            TransferMap {
                kind,
                src,
                level_unchanged,
                counts,
            },
        ))
    }

    /// Heap bytes reserved by the work space (state, leaf lists and the node tree).
    pub fn memory_bytes(&self) -> usize {
        let lists = |v: &Vec<u32>| v.capacity() * 4;
        self.st.capacity()
            + self.lock.capacity()
            + self.deny.capacity()
            + lists(&self.frontier)
            + lists(&self.next)
            + lists(&self.cand)
            + lists(&self.keep)
            + lists(&self.drop)
            + self.leaves.iter().map(|v| v.capacity() * 8).sum::<usize>()
            + self.okind.iter().map(|v| v.capacity()).sum::<usize>()
            + self.osrc.iter().map(|v| v.capacity() * 4).sum::<usize>()
            + self.tree.memory_bytes()
    }
}
