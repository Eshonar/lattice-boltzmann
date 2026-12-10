//! Wall bands and solid interiors without grid.
//!
//! A refinement-level interface must not pass through a wall. The caller, who knows the
//! geometry, describes every wall by yes/no rules about patch positions ([`Pinned`]); the mesh
//! never sees the geometry itself. [`Bands::build`] evaluates the rules once and turns them
//! into plain sets of patch keys:
//!
//! - the *wall patches* of a wall: the patches of its level that the wall passes through;
//! - its *band*: the wall patches and `margin` layers of patches around them (26
//!   neighbourhood). Every position of a band holds a real patch of exactly the wall level,
//!   except that on the solid side only `solid_margin` layers are kept: a position of the
//!   margin for which `absent` is true and that lies farther than `solid_margin` from every wall
//!   patch is absent instead. The mesh is refined around it as if it were a band patch;
//! - the *absent positions*: boxes inside a solid that is not solved, outside every band.
//!   They hold no patch of any role. The solver treats a missing patch as solid at rest
//!   (`docs/spec/layout.md` 5).
//!
//! The `_pinned` variants of `adapt`, `regrid` and `refine_to_rules` keep the bands, and
//! [`check_pinned`] verifies a topology against the rules without using any of this.

use std::collections::{HashMap, HashSet};

use crate::adapt::{AdaptOptions, LOCK_BAND, LOCK_NEXT, adapt};
use crate::build::Tree;
use crate::error::MeshError;
use crate::key::{CHILDREN, Domain, NBR_OFFSETS, PatchKey, Role, morton_decode};
use crate::topology::{Counts, Topology};
use lbm_core::NBR_SELF;

/// A yes/no rule about patch positions. It is asked about keys of any level and must be a pure
/// function of the key: the same answer every time, for the lifetime of the mesh.
pub type PatchRule<'a> = dyn Fn(PatchKey) -> bool + Sync + 'a;

/// One wall: the surface of a body, or a wall on a face of the box.
///
/// What the rules must satisfy. The mesh cannot see the geometry, so only the points marked
/// *checked* are verified; the others are the caller's responsibility.
///
/// - `touches(key)`: the closed box of the patch reaches the wall (the surface between fluid
///   and solid, or the surface of a solid that is solved). It must be true for every such
///   patch of every level. A cautious yes for a patch the wall just misses is allowed and only
///   widens the band; a miss is not allowed. It must hold for the parent whenever it holds for
///   a patch (*checked* around the wall patches: a yes next to a wall patch that the walk from
///   level 0 did not reach is refused). It may also be true throughout the solid; then all of
///   the solid that is not absent is pinned.
/// - `absent(key)`, optional: the box lies entirely in a solid that is not solved, so none of
///   its cells is a fluid cell. It must hold for every patch inside a patch for which it holds
///   (*checked* for the eight children of every absent position). `None` for a body whose
///   interior is solved and for walls on box faces. The solver treats every cell of an absent
///   position as solid at rest, so the rule must not be true inside a moving body. Within
///   `solid_margin` patches of a wall patch the band wins over it, so those solid cells stay.
/// - A patch for which `absent` is true is not a wall patch even when `touches` is true.
#[derive(Clone, Copy)]
pub struct Pinned<'a> {
    /// The level of the wall: every patch of the band is a real patch of this level.
    pub level: u8,
    /// Layers of patches of that level around the wall patches that belong to the band, on
    /// both sides of the wall. At least 1: then every wall patch has all its 26 neighbours as
    /// real patches of its level, or absent where `solid_margin` is 0. From 2 on, no covered
    /// patch contains a wall patch either.
    pub margin: u8,
    /// Layers of the band on the solid side: a patch of the margin for which `absent` is true
    /// stays only within this many patches of a wall patch, and is absent farther out. 0 keeps
    /// no patch that lies entirely in the solid; `margin` keeps the band whole. At most
    /// `margin`; without `absent` it has no effect.
    pub solid_margin: u8,
    pub touches: &'a PatchRule<'a>,
    pub absent: Option<&'a PatchRule<'a>>,
}

fn contains(sorted: &[u64], m: u64) -> bool {
    sorted.binary_search(&m).is_ok()
}

/// The bands and absent positions of a set of walls, as key sets, with the smallest mesh that
/// holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bands {
    domain: Domain,
    /// Band patches per level, strictly increasing Morton codes.
    band: Vec<Vec<u64>>,
    /// Wall patches per level, a subset of `band`.
    wall: Vec<Vec<u64>>,
    /// Absent positions per level, each as large as possible.
    holes: Vec<Vec<u64>>,
    base: Topology,
}

impl Bands {
    /// Evaluates the rules of `walls` and builds the bands.
    ///
    /// The absent positions are the boxes for which an `absent` rule is true, that overlap no
    /// band, and whose parent overlaps a band (or that are level-0 patches). A solid region
    /// that is separated from every band by patches for which no `absent` rule is true is
    /// therefore kept as ordinary grid; it is not an error.
    ///
    /// Errors:
    /// - [`MeshError::BandConflict`] when bands of different levels touch or overlap, or lie
    ///   so close that the levels between them do not fit; the error names the place;
    /// - [`MeshError::BandRule`] when a rule breaks the contract of [`Pinned`];
    /// - [`MeshError::InvalidInput`] for a level the box cannot address or a margin of 0.
    pub fn build(domain: Domain, walls: &[Pinned<'_>]) -> Result<Bands, MeshError> {
        domain.validate()?;
        let deepest = domain.max_level();
        for (i, w) in walls.iter().enumerate() {
            if w.level > deepest {
                return Err(MeshError::InvalidInput(format!(
                    "wall {i}: level {} exceeds the deepest level {deepest} this box can address",
                    w.level
                )));
            }
            if w.margin == 0 {
                return Err(MeshError::InvalidInput(format!(
                    "wall {i}: the margin must be at least 1 (the 26 neighbours of a wall patch belong to its band)"
                )));
            }
            if w.solid_margin > w.margin {
                return Err(MeshError::InvalidInput(format!(
                    "wall {i}: the solid margin {} exceeds the margin {}",
                    w.solid_margin, w.margin
                )));
            }
        }
        let nl = walls
            .iter()
            .map(|w| w.level as usize + 1)
            .max()
            .unwrap_or(0);
        let level0 = Tree::new(domain).box_keys().to_vec();

        let mut band: Vec<Vec<u64>> = vec![Vec::new(); nl];
        let mut wall: Vec<Vec<u64>> = vec![Vec::new(); nl];
        // Positions of a margin left out on the solid side (`Pinned::solid_margin`): absent,
        // but the mesh around them is shaped as if they were band patches.
        let mut left_out: Vec<Vec<u64>> = vec![Vec::new(); nl];
        for (i, w) in walls.iter().enumerate() {
            let s = wall_patches(domain, &level0, i, w)?;
            let mut b = dilate(domain, w.level, &s, w.margin);
            if let Some(a) = w.absent
                && w.solid_margin < w.margin
            {
                let near = dilate(domain, w.level, &s, w.solid_margin);
                let (keep, out): (Vec<u64>, Vec<u64>) = b
                    .iter()
                    .partition(|&&m| contains(&near, m) || !a(PatchKey::from_morton(w.level, m)));
                b = keep;
                left_out[w.level as usize].extend(out);
            }
            band[w.level as usize].extend(b);
            wall[w.level as usize].extend(s);
        }
        for v in band
            .iter_mut()
            .chain(wall.iter_mut())
            .chain(left_out.iter_mut())
        {
            v.sort_unstable();
            v.dedup();
        }
        // Another wall's band keeps what one wall leaves out.
        for (o, b) in left_out.iter_mut().zip(&band) {
            o.retain(|&m| !contains(b, m));
        }
        // The frame: band patches and left-out positions. It shapes the mesh.
        let frame: Vec<Vec<u64>> = band
            .iter()
            .zip(&left_out)
            .map(|(b, o)| {
                let mut f: Vec<u64> = b.iter().chain(o).copied().collect();
                f.sort_unstable();
                f
            })
            .collect();

        // Bands of different levels must neither overlap nor touch.
        for lb in 1..nl {
            for la in 0..lb {
                if frame[la].is_empty() {
                    continue;
                }
                for &m in &frame[lb] {
                    let key = PatchKey::from_morton(lb as u8, m);
                    for off in NBR_OFFSETS.iter() {
                        let Some(y) = domain.neighbour(key, *off) else {
                            continue;
                        };
                        if contains(&frame[la], y.morton() >> (3 * (lb - la))) {
                            return Err(MeshError::BandConflict {
                                level: lb as u8,
                                coords: key.coords,
                                other_level: la as u8,
                            });
                        }
                    }
                }
            }
        }

        // cover[l]: boxes of level l that contain frame positions of a finer level; holds[l]:
        // those that contain band patches.
        let ancestors = |sets: &[Vec<u64>]| {
            let mut out: Vec<Vec<u64>> = vec![Vec::new(); nl];
            for lb in 1..nl {
                for (l, c) in out.iter_mut().enumerate().take(lb) {
                    c.extend(sets[lb].iter().map(|&m| m >> (3 * (lb - l))));
                }
            }
            for c in &mut out {
                c.sort_unstable();
                c.dedup();
            }
            out
        };
        let cover = ancestors(&frame);
        let holds = ancestors(&band);

        // The smallest balanced mesh that holds every band patch, still covering the whole box:
        // refine whatever contains a finer band patch until nothing does.
        let mut full = Topology::uniform(domain)?;
        if nl > 1 {
            let opts = AdaptOptions {
                max_level: (nl - 1) as u8,
                min_level: 1,
                buffer: 0,
            };
            for _ in 0..nl {
                let np = full.num_patches();
                let mut refine = vec![false; np];
                let mut any = false;
                for (l, c) in cover.iter().enumerate().take(full.num_levels().min(nl - 1)) {
                    let r = full.real_range(l);
                    let keys = &full.morton[r.start as usize..r.end as usize];
                    let mut j = 0usize;
                    for &m in c {
                        while j < keys.len() && keys[j] < m {
                            j += 1;
                        }
                        if j < keys.len() && keys[j] == m {
                            refine[r.start as usize + j] = true;
                            any = true;
                        }
                    }
                }
                if !any {
                    break;
                }
                full = adapt(&full, &opts, &refine, &vec![false; np])?.topology;
            }
        }
        // The balance may have refined a band patch on behalf of a finer band nearby.
        for (l, b) in band.iter().enumerate() {
            let keys: &[u64] = if l < full.num_levels() {
                let r = full.real_range(l);
                &full.morton[r.start as usize..r.end as usize]
            } else {
                &[]
            };
            for &m in b {
                if contains(keys, m) {
                    continue;
                }
                let mut finest = l;
                for f in l + 1..full.num_levels() {
                    let r = full.real_range(f);
                    let k = &full.morton[r.start as usize..r.end as usize];
                    let lo = m << (3 * (f - l));
                    let hi = (m + 1) << (3 * (f - l));
                    let a = k.partition_point(|&x| x < lo);
                    if a < k.len() && k[a] < hi {
                        finest = f;
                    }
                }
                return Err(MeshError::BandConflict {
                    level: l as u8,
                    coords: morton_decode(m),
                    other_level: finest as u8,
                });
            }
        }

        // Absent positions: walk down through the boxes that overlap a band; a box that
        // overlaps none is absent when a rule says so. A box that is not absent is looked into
        // only when it holds left-out positions, and not looked into otherwise.
        let mut holes: Vec<Vec<u64>> = vec![Vec::new(); nl];
        if walls.iter().any(|w| w.absent.is_some()) {
            let solid = |key: PatchKey| walls.iter().any(|w| w.absent.is_some_and(|a| a(key)));
            let mut stack: Vec<(u8, u64)> = level0.iter().rev().map(|&m| (0u8, m)).collect();
            let inside = |lu: usize| lu + 1 < nl;
            while let Some((l, m)) = stack.pop() {
                let lu = l as usize;
                if contains(&band[lu], m) {
                    continue;
                }
                let key = PatchKey::from_morton(l, m);
                let descend = inside(lu)
                    && (contains(&holds[lu], m) || (contains(&cover[lu], m) && !solid(key)));
                if descend {
                    for o in (0..CHILDREN as u64).rev() {
                        stack.push((l + 1, (m << 3) | o));
                    }
                    continue;
                }
                if !solid(key) {
                    continue;
                }
                if l < deepest {
                    for o in 0..CHILDREN {
                        if !solid(key.child(o)) {
                            return Err(MeshError::BandRule(format!(
                                "`absent` is true at level {l}, {:?} but false for its child {o}",
                                key.coords
                            )));
                        }
                    }
                }
                holes[lu].push(m);
            }
        }
        // Eight absent siblings are one absent parent. The parent box is the union of the
        // eight, so it lies entirely in the solid even where a cautious rule says no. This
        // happens only inside boxes that hold left-out positions.
        for l in (1..holes.len()).rev() {
            let (mut keep, mut merged) = (Vec::with_capacity(holes[l].len()), Vec::new());
            for group in holes[l].chunk_by(|a, b| a >> 3 == b >> 3) {
                if group.len() == CHILDREN {
                    merged.push(group[0] >> 3);
                } else {
                    keep.extend_from_slice(group);
                }
            }
            if !merged.is_empty() {
                holes[l] = keep;
                holes[l - 1].extend(merged);
                holes[l - 1].sort_unstable();
            }
        }
        while holes.last().is_some_and(|h| h.is_empty()) {
            holes.pop();
        }
        debug_assert!(holes.iter().all(|h| h.windows(2).all(|w| w[0] < w[1])));

        let base = if holes.is_empty() {
            full
        } else {
            let in_hole = |l: usize, m: u64| {
                (0..=l.min(holes.len() - 1)).any(|h| contains(&holes[h], m >> (3 * (l - h))))
            };
            let leaves: Vec<Vec<u64>> = (0..full.num_levels())
                .map(|l| {
                    let r = full.real_range(l);
                    full.morton[r.start as usize..r.end as usize]
                        .iter()
                        .copied()
                        .filter(|&m| !in_hole(l, m))
                        .collect()
                })
                .collect();
            Topology::from_sorted(domain, &leaves, &holes).map_err(|e| {
                MeshError::BandRule(format!("the absent positions leave no valid mesh: {e}"))
            })?
        };

        Ok(Bands {
            domain,
            band,
            wall,
            holes,
            base,
        })
    }

    pub fn domain(&self) -> Domain {
        self.domain
    }

    /// True when there is neither a band nor an absent position.
    pub fn is_empty(&self) -> bool {
        self.holes.is_empty() && self.band.iter().all(|b| b.is_empty())
    }

    /// Levels up to the finest wall level.
    pub fn num_levels(&self) -> usize {
        self.band.len()
    }

    /// Morton codes of the band patches of one level, strictly increasing.
    pub fn band(&self, level: usize) -> &[u64] {
        self.band.get(level).map_or(&[], |b| b.as_slice())
    }

    /// Morton codes of the wall patches of one level (a subset of the band).
    pub fn wall(&self, level: usize) -> &[u64] {
        self.wall.get(level).map_or(&[], |b| b.as_slice())
    }

    /// Morton codes of the absent positions of one level.
    pub fn holes(&self, level: usize) -> &[u64] {
        self.holes.get(level).map_or(&[], |b| b.as_slice())
    }

    /// Band patches over all levels.
    pub fn band_patches(&self) -> usize {
        self.band.iter().map(|b| b.len()).sum()
    }

    /// The level `key` is pinned to: `key` is a band patch or lies inside one.
    pub fn pinned_level(&self, key: PatchKey) -> Option<u8> {
        let m = key.morton();
        (0..self.band.len().min(key.level as usize + 1))
            .find(|&l| contains(&self.band[l], m >> (3 * (key.level as usize - l))))
            .map(|l| l as u8)
    }

    /// The smallest mesh that holds the bands: the box refined only as far as the bands and
    /// the 2:1 balance require, without the absent positions. The starting point of a run.
    pub fn base(&self) -> &Topology {
        &self.base
    }

    /// Cells of [`Bands::base`], ghost and covered patches included: what the bands cost
    /// before anything else is refined.
    pub fn min_cells(&self) -> u64 {
        self.base.total_cells()
    }

    /// Patch counts of [`Bands::base`].
    pub fn min_counts(&self) -> Counts {
        self.base.counts()
    }

    /// Checks that `topo` holds these bands: every band patch is a real patch of its level and
    /// the absent positions are the same. A topology made for other rules is refused here.
    pub fn matches(&self, topo: &Topology) -> Result<(), MeshError> {
        self.locks(topo).map(|_| ())
    }

    /// One value per patch of `topo`: `LOCK_BAND` for the band patches, `LOCK_NEXT` for the
    /// other real patches that are leaves of the base mesh too. Those can never be merged: the
    /// base mesh is the coarsest mesh that holds the bands. Empty without bands.
    pub(crate) fn locks(&self, topo: &Topology) -> Result<Vec<u8>, MeshError> {
        if topo.domain() != self.domain {
            return Err(MeshError::BandMismatch(format!(
                "the topology has the box {:?}, the bands {:?}",
                topo.domain(),
                self.domain
            )));
        }
        if topo.holes != self.holes {
            return Err(MeshError::BandMismatch(format!(
                "the absent positions differ ({} in the topology, {} in the bands)",
                topo.holes.iter().map(|h| h.len()).sum::<usize>(),
                self.holes.iter().map(|h| h.len()).sum::<usize>()
            )));
        }
        if self.band.iter().all(|b| b.is_empty()) {
            return Ok(Vec::new());
        }
        let mut lock = vec![0u8; topo.num_patches()];
        for (l, b) in self.band.iter().enumerate() {
            if b.is_empty() {
                continue;
            }
            let (start, keys): (usize, &[u64]) = if l < topo.num_levels() {
                let r = topo.real_range(l);
                (
                    r.start as usize,
                    &topo.morton[r.start as usize..r.end as usize],
                )
            } else {
                (0, &[])
            };
            let mut j = 0usize;
            for &m in b {
                while j < keys.len() && keys[j] < m {
                    j += 1;
                }
                if j == keys.len() || keys[j] != m {
                    return Err(MeshError::BandMismatch(format!(
                        "the band patch at level {l}, {:?} is not a real patch of the topology",
                        morton_decode(m)
                    )));
                }
                lock[start + j] = LOCK_BAND;
            }
        }
        for l in 1..topo.num_levels().min(self.base.num_levels()) {
            let b = self.base.real_range(l);
            let c = &self.base.morton[b.start as usize..b.end as usize];
            let mut j = 0usize;
            for p in topo.real_range(l) {
                let m = topo.morton[p as usize];
                while j < c.len() && c[j] < m {
                    j += 1;
                }
                if j < c.len() && c[j] == m && lock[p as usize] == 0 {
                    lock[p as usize] = LOCK_NEXT;
                }
            }
        }
        Ok(lock)
    }
}

/// Patches of the wall level that the wall passes through (`touches` and not `absent`), found
/// by walking down from level 0 through the patches for which `touches` is true.
fn wall_patches(
    domain: Domain,
    level0: &[u64],
    index: usize,
    w: &Pinned<'_>,
) -> Result<Vec<u64>, MeshError> {
    let level = w.level as usize;
    let solid = |key: PatchKey| w.absent.is_some_and(|a| a(key));
    let mut cur: Vec<u64> = level0
        .iter()
        .copied()
        .filter(|&m| (w.touches)(PatchKey::from_morton(0, m)))
        .collect();
    // Boxes for which both rules are true: everything inside is solid and holds no wall
    // patch, so the walk stops there.
    let mut blocks: Vec<Vec<u64>> = vec![Vec::new(); level + 1];
    for l in 0..level {
        let mut next = Vec::with_capacity(cur.len() * 4);
        for &m in &cur {
            if solid(PatchKey::from_morton(l as u8, m)) {
                blocks[l].push(m);
                continue;
            }
            for o in 0..CHILDREN as u64 {
                let c = (m << 3) | o;
                if (w.touches)(PatchKey::from_morton(l as u8 + 1, c)) {
                    next.push(c);
                }
            }
        }
        cur = next;
    }
    let mut wall = Vec::with_capacity(cur.len());
    for &m in &cur {
        if solid(PatchKey::from_morton(w.level, m)) {
            blocks[level].push(m);
        } else {
            wall.push(m);
        }
    }

    // `touches` must hold for the parent whenever it holds for a patch. A violation hides
    // wall patches from the walk; next to the wall patches that were found it shows up as a
    // yes at a position the walk did not reach.
    let reached = |m: u64| {
        contains(&wall, m) || (0..=level).any(|l| contains(&blocks[l], m >> (3 * (level - l))))
    };
    let mut seen: HashSet<u64> = HashSet::new();
    for &m in &wall {
        let key = PatchKey::from_morton(w.level, m);
        for (s, off) in NBR_OFFSETS.iter().enumerate() {
            if s == NBR_SELF {
                continue;
            }
            let Some(y) = domain.neighbour(key, *off) else {
                continue;
            };
            let ym = y.morton();
            if reached(ym) || !seen.insert(ym) {
                continue;
            }
            if (w.touches)(y) {
                return Err(MeshError::BandRule(format!(
                    "wall {index}: `touches` is true at level {level}, {:?} but false for a patch that contains it",
                    y.coords
                )));
            }
        }
    }
    Ok(wall)
}

/// `seeds` and `margin` layers of 26-neighbours around them, sorted.
fn dilate(domain: Domain, level: u8, seeds: &[u64], margin: u8) -> Vec<u64> {
    let mut set: HashSet<u64> = seeds.iter().copied().collect();
    let mut frontier = seeds.to_vec();
    for _ in 0..margin {
        let mut next = Vec::new();
        for &m in &frontier {
            let key = PatchKey::from_morton(level, m);
            for off in NBR_OFFSETS.iter() {
                if let Some(y) = domain.neighbour(key, *off)
                    && set.insert(y.morton())
                {
                    next.push(y.morton());
                }
            }
        }
        frontier = next;
    }
    let mut out: Vec<u64> = set.into_iter().collect();
    out.sort_unstable();
    out
}

/// What [`check_pinned`] counted while checking.
#[derive(Clone, Debug, PartialEq)]
pub struct PinnedReport {
    /// Real patches a wall passes through. Each lies on its wall level.
    pub wall_patches: usize,
    /// Real patches within the margin of a wall patch, the wall patches included.
    pub band_patches: usize,
    /// Covered patches that contain a wall patch. Possible only for a wall with margin 1.
    pub covered_on_wall: usize,
    /// Absent positions (each as large as possible).
    pub holes: usize,
    /// Their volume in level-0 patches.
    pub absent_volume: f64,
    /// Neighbour slots of real patches that are empty because the position is absent.
    pub absent_slots: u64,
    /// Those of them that belong to wall patches: possible only with `solid_margin` 0, and
    /// only toward positions where an `absent` rule is true. Every one is a link of fluid
    /// cells that bounces back from a missing patch (`docs/spec/layout.md` 5).
    pub wall_absent_slots: u64,
    /// Real patches outside every band for which an `absent` rule is true: solid that was not
    /// removed because no band reaches it.
    pub solid_kept: usize,
    /// Real patches outside every band that border an absent position. With an `absent` rule
    /// that is true right behind the band there are none; otherwise these are solid patches
    /// in the gap between the band and the removed region (the mesh cannot tell them from
    /// fluid, the caller can).
    pub free_at_absent: usize,
}

/// Checks a topology against the rules of its walls, from the rules alone:
///
/// - every real patch a wall passes through has the level of that wall, and every position
///   within `margin` patches of it (inside the box) holds a real patch of that level, except
///   positions farther than `solid_margin` for which `absent` is true; so a wall patch has all
///   its neighbours, none of them a ghost patch, and none absent unless `solid_margin` is 0
///   and an `absent` rule is true there;
/// - no real patch coarser or finer than the wall level contains or lies in a wall patch, and
///   no ghost patch lies in one;
/// - no covered patch contains a wall patch of a wall with margin 2 or more (with margin 1
///   they are counted);
/// - an `absent` rule is true for every absent position, or for each of its eight children
///   (recursively): eight absent siblings are one absent parent even where a cautious rule
///   says no for the parent.
///
/// The rules are evaluated for every real patch and every wall, so this is a tool for tests
/// and start-up checks, not for every regrid.
pub fn check_pinned(topo: &Topology, walls: &[Pinned<'_>]) -> Result<PinnedReport, MeshError> {
    let domain = topo.domain();
    let nl = topo.num_levels();
    let fail = |msg: String| -> Result<PinnedReport, MeshError> { Err(MeshError::Invariant(msg)) };
    let real_at = |key: PatchKey| {
        topo.find(key)
            .is_some_and(|p| topo.role_of(p) == Role::Real)
    };

    // Wall patches with the largest margin of the walls that pass through them, and the band.
    let mut wall_set: HashMap<(u8, u64), u8> = HashMap::new();
    let mut band: HashSet<(u8, u64)> = HashSet::new();
    for (i, w) in walls.iter().enumerate() {
        let solid = |key: PatchKey| w.absent.is_some_and(|a| a(key));
        let is_wall = |key: PatchKey| (w.touches)(key) && !solid(key);
        let margin = w.margin as i32;
        for l in 0..nl {
            for p in topo.real_range(l) {
                let key = topo.key(p);
                if key.level > w.level {
                    let shift = key.level - w.level;
                    let anc = PatchKey {
                        level: w.level,
                        coords: key.coords.map(|c| c >> shift),
                    };
                    if is_wall(anc) {
                        return fail(format!(
                            "wall {i}: the real patch at level {l}, {:?} lies in a wall patch of level {}",
                            key.coords, w.level
                        ));
                    }
                    continue;
                }
                if !(w.touches)(key) {
                    continue;
                }
                if key.level < w.level {
                    // A cautious yes is fine as long as no wall patch lies inside.
                    let mut stack = vec![key];
                    while let Some(k) = stack.pop() {
                        if !(w.touches)(k) || solid(k) {
                            continue;
                        }
                        if k.level == w.level {
                            return fail(format!(
                                "wall {i}: the real patch at level {l}, {:?} contains the wall patch at level {}, {:?}",
                                key.coords, w.level, k.coords
                            ));
                        }
                        stack.extend((0..CHILDREN).map(|o| k.child(o)));
                    }
                    continue;
                }
                if solid(key) {
                    continue;
                }
                let e = wall_set.entry((w.level, key.morton())).or_insert(0);
                *e = (*e).max(w.margin);
                for dz in -margin..=margin {
                    for dy in -margin..=margin {
                        for dx in -margin..=margin {
                            let Some(y) = domain.neighbour(key, [dx, dy, dz]) else {
                                continue;
                            };
                            let reach = dx.abs().max(dy.abs()).max(dz.abs());
                            if reach > w.solid_margin as i32 && solid(y) {
                                // Left out on the solid side; absent or kept by another wall.
                                continue;
                            }
                            if !real_at(y) {
                                let what = if topo.is_absent(y) {
                                    "is absent".to_string()
                                } else {
                                    match topo.find(y) {
                                        Some(q) => format!("holds a {:?} patch", topo.role_of(q)),
                                        None => "holds no patch of that level".to_string(),
                                    }
                                };
                                return fail(format!(
                                    "wall {i}: level {}, {:?}, within {} patches of the wall patch {:?}, {what}",
                                    w.level, y.coords, w.margin, key.coords
                                ));
                            }
                            band.insert((w.level, y.morton()));
                        }
                    }
                }
            }
        }
    }

    // Ghost patches inside a wall patch, covered patches around one.
    let mut wall_above: HashMap<(u8, u64), u8> = HashMap::new();
    for (&(level, m), &margin) in &wall_set {
        for up in 0..level {
            let e = wall_above
                .entry((up, m >> (3 * (level - up) as u32)))
                .or_insert(0);
            *e = (*e).max(margin);
        }
    }
    let wall_levels: HashSet<u8> = wall_set.keys().map(|k| k.0).collect();
    let mut covered_on_wall = 0usize;
    for l in 0..nl {
        for p in topo.ghost_range(l) {
            let m = topo.morton[p as usize];
            for &wl in &wall_levels {
                if (wl as usize) < l && wall_set.contains_key(&(wl, m >> (3 * (l - wl as usize)))) {
                    return fail(format!(
                        "the ghost patch at level {l}, {:?} lies in a wall patch of level {wl}",
                        morton_decode(m)
                    ));
                }
            }
        }
        for p in topo.covered_range(l) {
            let m = topo.morton[p as usize];
            if let Some(&margin) = wall_above.get(&(l as u8, m)) {
                if margin >= 2 {
                    return fail(format!(
                        "the covered patch at level {l}, {:?} contains a wall patch of a wall with margin {margin}",
                        morton_decode(m)
                    ));
                }
                covered_on_wall += 1;
            }
        }
    }

    // Absent positions and what borders them. A position for which no rule is true is still
    // solid when each of its eight children is (the parent of eight absent siblings).
    let solid_any = |key: PatchKey| walls.iter().any(|w| w.absent.is_some_and(|a| a(key)));
    let solid_deep = |key: PatchKey| {
        let mut stack = vec![key];
        while let Some(k) = stack.pop() {
            if solid_any(k) {
                continue;
            }
            if k.level as usize + 1 >= nl {
                return false;
            }
            stack.extend((0..CHILDREN).map(|o| k.child(o)));
        }
        true
    };
    let mut n_holes = 0usize;
    for key in topo.holes() {
        n_holes += 1;
        if !solid_deep(key) {
            return fail(format!(
                "level {}, {:?} is absent but neither an `absent` rule nor its children say it is solid",
                key.level, key.coords
            ));
        }
    }
    let mut absent_slots = 0u64;
    let mut wall_absent_slots = 0u64;
    let mut solid_kept = 0usize;
    let mut free_at_absent = 0usize;
    for l in 0..nl {
        for p in topo.real_range(l) {
            let key = topo.key(p);
            let mut missing = 0u64;
            for (s, off) in NBR_OFFSETS.iter().enumerate() {
                if topo.nbr_of(p)[s] < 0 && domain.neighbour(key, *off).is_some() {
                    missing += 1;
                }
            }
            if missing > 0 && wall_set.contains_key(&(key.level, key.morton())) {
                for (s, off) in NBR_OFFSETS.iter().enumerate() {
                    if let Some(y) = domain.neighbour(key, *off)
                        && topo.nbr_of(p)[s] < 0
                        && !solid_any(y)
                    {
                        return fail(format!(
                            "the wall patch at level {l}, {:?} misses its neighbour {:?}, where no `absent` rule is true",
                            key.coords, y.coords
                        ));
                    }
                }
                wall_absent_slots += missing;
            }
            absent_slots += missing;
            if !band.contains(&(key.level, key.morton())) {
                free_at_absent += (missing > 0) as usize;
                solid_kept += solid_any(key) as usize;
            }
        }
    }

    Ok(PinnedReport {
        wall_patches: wall_set.len(),
        band_patches: band.len(),
        covered_on_wall,
        holes: n_holes,
        absent_volume: topo.absent_volume(),
        absent_slots,
        wall_absent_slots,
        solid_kept,
        free_at_absent,
    })
}
