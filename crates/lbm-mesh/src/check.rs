//! Invariant checkers.
//!
//! [`check_topology`] recomputes everything from the patch keys with hash maps and coordinate
//! arithmetic. It shares no code with the builder, so an error in the builder's tables shows up
//! here.

use std::collections::{HashMap, HashSet};

use crate::adapt::{TransferKind, TransferMap};
use crate::error::MeshError;
use crate::key::{CHILDREN, NBR_OFFSETS, PatchKey, Role, morton_decode, opposite_slot};
use crate::topology::{Counts, Topology};
use lbm_core::{NBR, NBR_SELF};

/// What [`check_topology`] counted while checking.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckReport {
    pub levels: usize,
    pub counts: Counts,
    pub level_counts: Vec<Counts>,
    /// `(patch, slot)` pairs that have a neighbour, the patch itself included.
    pub neighbour_links: u64,
    /// Neighbour slots of real patches that are empty because they lie outside the box.
    pub boundary_slots: u64,
    /// Neighbour slots of real patches that hold a ghost patch: the fine side of the interfaces.
    pub interface_slots: u64,
    /// Neighbour slots of real patches that are empty because the position is absent.
    pub absent_slots: u64,
    /// Absent positions (each as large as possible).
    pub holes: usize,
}

/// What [`check_transfer`] counted while checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferReport {
    pub copied: usize,
    pub prolonged: usize,
    pub restricted: usize,
    pub fresh: usize,
    /// Fresh patches that existed with the same role before.
    pub fresh_kept: usize,
    /// Volume of the real patches in units of the finest cell of either topology divided by 64
    /// (one finest patch = 1). Identical before and after.
    pub volume: u128,
}

fn fail<T>(msg: String) -> Result<T, MeshError> {
    Err(MeshError::Invariant(msg))
}

fn role_at(r: &[u32; 4], p: u32) -> Role {
    if p < r[1] {
        Role::Real
    } else if p < r[2] {
        Role::Ghost
    } else {
        Role::Covered
    }
}

/// Checks every structural invariant of a topology:
///
/// - index ranges are contiguous and each role of each level is in strict Morton order;
/// - the real patches and the absent positions together tile the box exactly (complete
///   sibling groups, no overlap), no patch of any role lies in an absent position, and the
///   parent of an absent position is a refined node;
/// - touching real patches (face, edge, corner) differ by at most one level;
/// - the ghost patches are exactly the positions inside a coarser leaf that touch a real patch
///   of their level, and the covered patches exactly the refined patches that touch a real
///   patch of their level and the refined children of covered patches (complete and
///   minimal; the second kind exists only next to absent positions);
/// - the neighbour table equals coordinate arithmetic with periodic wrap, is symmetric, and a
///   real patch misses a neighbour only outside a non-periodic boundary or at an absent
///   position;
/// - every ghost patch points at its real parent and every covered patch at its eight
///   children, with -1 exactly for a child that is an absent position.
pub fn check_topology(t: &Topology) -> Result<CheckReport, MeshError> {
    let nl = t.num_levels();
    let np = t.num_patches();
    let domain = t.domain();
    if nl == 0 {
        return fail("no levels".into());
    }

    // Index ranges and table lengths.
    let mut at = 0u32;
    for l in 0..nl {
        let r = t.ranges[l];
        if r[0] != at || r[1] < r[0] || r[2] < r[1] || r[3] < r[2] {
            return fail(format!(
                "level {l}: ranges {r:?} are not contiguous from {at}"
            ));
        }
        at = r[3];
        if t.ghost_off[l + 1] - t.ghost_off[l] != r[2] - r[1]
            || t.cov_off[l + 1] - t.cov_off[l] != r[3] - r[2]
        {
            return fail(format!(
                "level {l}: ghost or covered table offsets disagree with ranges"
            ));
        }
    }
    if at as usize != np
        || t.nbr.len() != np * NBR
        || t.ghost_src.len() != t.ghost_off[nl] as usize
        || t.cov_children.len() != t.cov_off[nl] as usize * CHILDREN
    {
        return fail("table lengths disagree with the patch count".into());
    }
    if t.ranges[0][2] != t.ranges[0][1] {
        return fail("level 0 has ghost patches".into());
    }
    if t.ranges[nl - 1][1] == t.ranges[nl - 1][0] {
        return fail("the finest level has no real patch".into());
    }

    // Order, bounds, uniqueness.
    let mut maps: Vec<HashMap<u64, u32>> = Vec::with_capacity(nl);
    for l in 0..nl {
        let r = t.ranges[l];
        let ext = domain.extent(l as u8);
        let mut map = HashMap::with_capacity((r[3] - r[0]) as usize);
        for role in Role::ALL {
            let rr = t.role_range(l, role);
            let keys = &t.morton[rr.start as usize..rr.end as usize];
            if !keys.windows(2).all(|w| w[0] < w[1]) {
                return fail(format!(
                    "level {l}: {role:?} patches are not in strict Morton order"
                ));
            }
            for (i, &m) in keys.iter().enumerate() {
                let c = morton_decode(m);
                if (0..3).any(|a| c[a] >= ext[a]) {
                    return fail(format!("level {l}: patch {c:?} lies outside the box"));
                }
                if map.insert(m, rr.start + i as u32).is_some() {
                    return fail(format!("level {l}: patch {c:?} appears twice"));
                }
            }
        }
        maps.push(map);
    }
    let is_real = |l: usize, m: u64| -> bool {
        maps[l]
            .get(&m)
            .is_some_and(|&p| role_at(&t.ranges[l], p) == Role::Real)
    };

    // Absent positions: sorted, inside the box, on levels that exist.
    if t.holes.len() > nl || t.holes.last().is_some_and(|h| h.is_empty()) {
        return fail(format!(
            "absent positions on {} levels, {nl} levels exist (or a trailing empty level)",
            t.holes.len()
        ));
    }
    let mut holes: Vec<HashSet<u64>> = vec![HashSet::new(); nl];
    let mut n_holes = 0usize;
    for (l, h) in t.holes.iter().enumerate() {
        if !h.windows(2).all(|w| w[0] < w[1]) {
            return fail(format!(
                "level {l}: absent positions are not in strict Morton order"
            ));
        }
        let ext = domain.extent(l as u8);
        for &m in h {
            let c = morton_decode(m);
            if (0..3).any(|a| c[a] >= ext[a]) {
                return fail(format!(
                    "level {l}: absent position {c:?} lies outside the box"
                ));
            }
        }
        holes[l] = h.iter().copied().collect();
        n_holes += h.len();
    }
    // The absent position that contains the position `m` of level `l`, if any.
    let absent = |l: usize, m: u64| -> Option<(usize, u64)> {
        (0..=l)
            .map(|up| (up, m >> (3 * (l - up))))
            .find(|&(up, a)| holes[up].contains(&a))
    };
    for l in 0..nl {
        for p in t.level_range(l) {
            if let Some((up, a)) = absent(l, t.morton[p as usize]) {
                return fail(format!(
                    "{:?} patch at level {l}, {:?} lies in the absent position at level {up}, {:?}",
                    role_at(&t.ranges[l], p),
                    morton_decode(t.morton[p as usize]),
                    morton_decode(a)
                ));
            }
        }
    }

    // Exact tiling: volumes add up and no real patch has a real ancestor.
    let lmax = nl - 1;
    let mut volume: u128 = 0;
    let mut refined: Vec<HashSet<u64>> = vec![HashSet::new(); nl];
    for l in 0..nl {
        for p in t.real_range(l) {
            volume += 1u128 << (3 * (lmax - l));
            let mut m = t.morton[p as usize];
            for up in (0..l).rev() {
                m >>= 3;
                if is_real(up, m) {
                    return fail(format!(
                        "real patch at level {l}, {:?} lies inside the real patch at level {up}, {:?}",
                        morton_decode(t.morton[p as usize]),
                        morton_decode(m)
                    ));
                }
                if !refined[up].insert(m) {
                    break;
                }
            }
        }
    }
    // An absent position is as large as possible and does not lie in a leaf: its parent is a
    // refined node, that is, a node with a real patch below it.
    let mut absent_volume: u128 = 0;
    for l in 0..nl {
        for &m in &holes[l] {
            absent_volume += 1u128 << (3 * (lmax - l));
            if l > 0 && !refined[l - 1].contains(&(m >> 3)) {
                return fail(format!(
                    "the parent of the absent position at level {l}, {:?} is not a refined node",
                    morton_decode(m)
                ));
            }
        }
    }
    let want = (domain.level0_patches() as u128) << (3 * lmax);
    if volume + absent_volume != want {
        return fail(format!(
            "real patches cover volume {volume} and absent positions {absent_volume}, the box has {want}"
        ));
    }

    // Balance, and the ghost and covered sets it implies.
    let mut want_ghost: Vec<HashSet<u64>> = vec![HashSet::new(); nl];
    let mut want_covered: Vec<HashSet<u64>> = vec![HashSet::new(); nl];
    for l in 0..nl {
        for p in t.real_range(l) {
            let key = PatchKey::from_morton(l as u8, t.morton[p as usize]);
            for (s, off) in NBR_OFFSETS.iter().enumerate() {
                if s == NBR_SELF {
                    continue;
                }
                let Some(y) = domain.neighbour(key, *off) else {
                    continue;
                };
                let ym = y.morton();
                if is_real(l, ym) || absent(l, ym).is_some() {
                    continue;
                }
                if refined[l].contains(&ym) {
                    want_covered[l].insert(ym);
                    // The children of y that face this patch must be leaves.
                    for o in 0..CHILDREN {
                        let facing = (0..3).all(|a| match off[a] {
                            1 => (o >> a) & 1 == 0,
                            -1 => (o >> a) & 1 == 1,
                            _ => true,
                        });
                        let cm = (ym << 3) | o as u64;
                        if facing
                            && !(l + 1 < nl && (is_real(l + 1, cm) || holes[l + 1].contains(&cm)))
                        {
                            return fail(format!(
                                "level jump above one between the real patch at level {l}, {:?} and octant {o} of {:?}",
                                key.coords, y.coords
                            ));
                        }
                    }
                } else if l > 0 && is_real(l - 1, ym >> 3) {
                    want_ghost[l].insert(ym);
                } else {
                    return fail(format!(
                        "level jump above one: the real patch at level {l}, {:?} touches a leaf coarser than level {}",
                        key.coords,
                        l.saturating_sub(1)
                    ));
                }
            }
        }
    }
    // A covered patch holds the mean of its children: its refined children are covered too.
    for l in 0..nl.saturating_sub(1) {
        let (here, below) = want_covered.split_at_mut(l + 1);
        for &m in here[l].iter() {
            for o in 0..CHILDREN as u64 {
                let cm = (m << 3) | o;
                if refined[l + 1].contains(&cm) {
                    below[0].insert(cm);
                }
            }
        }
    }
    for l in 0..nl {
        for (role, want, why) in [
            (
                Role::Ghost,
                &want_ghost[l],
                "is not next to a real patch of its level",
            ),
            (
                Role::Covered,
                &want_covered[l],
                "is neither next to a real patch of its level nor a child of a covered patch",
            ),
        ] {
            let rr = t.role_range(l, role);
            for p in rr.clone() {
                if !want.contains(&t.morton[p as usize]) {
                    return fail(format!(
                        "level {l}: {role:?} patch {:?} {why} (layer not minimal)",
                        morton_decode(t.morton[p as usize])
                    ));
                }
            }
            if rr.len() != want.len() {
                return fail(format!(
                    "level {l}: {} {role:?} patches, {} required (layer not complete)",
                    rr.len(),
                    want.len()
                ));
            }
        }
    }

    // Neighbour table.
    let mut links = 0u64;
    let mut boundary = 0u64;
    let mut interface = 0u64;
    let mut absent_slots = 0u64;
    for l in 0..nl {
        let r = t.ranges[l];
        for p in r[0]..r[3] {
            let key = PatchKey::from_morton(l as u8, t.morton[p as usize]);
            let role = role_at(&r, p);
            let row = t.nbr_of(p);
            for (s, off) in NBR_OFFSETS.iter().enumerate() {
                let inside = domain.neighbour(key, *off);
                let want = inside.and_then(|y| maps[l].get(&y.morton()).copied());
                let got = row[s];
                if got != want.map_or(-1, |w| w as i32) {
                    return fail(format!(
                        "neighbour slot {s} of patch {p} (level {l}, {:?}) is {got}, expected {want:?}",
                        key.coords
                    ));
                }
                if got >= 0 {
                    links += 1;
                    if t.nbr_of(got as u32)[opposite_slot(s)] != p as i32 {
                        return fail(format!(
                            "neighbour table not symmetric between patch {p} slot {s} and patch {got}"
                        ));
                    }
                    if role == Role::Real && role_at(&r, got as u32) == Role::Ghost {
                        interface += 1;
                    }
                } else if role == Role::Real {
                    match inside {
                        None => boundary += 1,
                        Some(y) if absent(l, y.morton()).is_some() => absent_slots += 1,
                        Some(_) => {
                            return fail(format!(
                                "real patch {p} (level {l}, {:?}) has no neighbour in slot {s} inside the box",
                                key.coords
                            ));
                        }
                    }
                }
            }
            if row[NBR_SELF] != p as i32 {
                return fail(format!("patch {p} is not its own centre neighbour"));
            }
        }
    }

    // Cross-level tables.
    for l in 0..nl {
        let r = t.ranges[l];
        for (i, &src) in t.ghost_src(l).iter().enumerate() {
            let p = r[1] + i as u32;
            let m = t.morton[p as usize];
            let ok = l > 0 && src >= 0 && {
                let q = t.ranges[l - 1];
                (src as u32) >= q[0] && (src as u32) < q[1] && t.morton[src as usize] == m >> 3
            };
            if !ok {
                return fail(format!(
                    "ghost patch {p}: source {src} is not its real parent"
                ));
            }
            if t.ghost_source_of(p) != src as u32 {
                return fail(format!(
                    "ghost patch {p}: accessor disagrees with the table"
                ));
            }
        }
        for (i, ch) in t
            .covered_children(l)
            .as_chunks::<CHILDREN>()
            .0
            .iter()
            .enumerate()
        {
            let p = r[2] + i as u32;
            let m = t.morton[p as usize];
            for (o, &c) in ch.iter().enumerate() {
                let cm = (m << 3) | o as u64;
                let ok = l + 1 < nl
                    && if c < 0 {
                        c == -1 && holes[l + 1].contains(&cm)
                    } else {
                        let q = t.ranges[l + 1];
                        let c = c as u32;
                        c >= q[0]
                            && c < q[3]
                            && role_at(&q, c) != Role::Ghost
                            && t.morton[c as usize] == cm
                    };
                if !ok {
                    return fail(format!(
                        "covered patch {p}: child {o} is {c}, not a real or covered child (-1 only for an absent position)"
                    ));
                }
            }
            if t.children_of(p) != ch {
                return fail(format!(
                    "covered patch {p}: accessor disagrees with the table"
                ));
            }
        }
    }

    Ok(CheckReport {
        levels: nl,
        counts: t.counts(),
        level_counts: (0..nl).map(|l| t.level_counts(l)).collect(),
        neighbour_links: links,
        boundary_slots: boundary,
        interface_slots: interface,
        absent_slots,
        holes: n_holes,
    })
}

/// Checks a transfer map against the two topologies it connects:
///
/// - every new patch has exactly one entry;
/// - a new real patch is copied from the old real patch with the same key, prolonged from the
///   old real patch that is its parent, or restricted from the eight old real patches that are
///   its children; ghost and covered patches are marked fresh;
/// - volume is conserved patch by patch: every old real patch is consumed exactly once, as one
///   copy, as eight prolonged octants or as one of eight restricted children;
/// - the absent positions are the same on both sides.
pub fn check_transfer(
    old: &Topology,
    new: &Topology,
    map: &TransferMap,
) -> Result<TransferReport, MeshError> {
    let np = new.num_patches();
    if map.kind.len() != np || map.src.len() != np {
        return fail(format!(
            "transfer map has {} entries for {} new patches",
            map.kind.len(),
            np
        ));
    }
    if old.domain() != new.domain() {
        return fail("the two topologies have different boxes".into());
    }
    if old.holes != new.holes {
        return fail("the two topologies have different absent positions".into());
    }
    let old_real = |l: usize, s: i32| -> bool {
        l < old.num_levels() && s >= 0 && {
            let q = old.ranges[l];
            (s as u32) >= q[0] && (s as u32) < q[1]
        }
    };
    // Eighths of each old patch that the new real patches consume.
    let mut used = vec![0u8; old.num_patches()];
    let mut rep = TransferReport {
        copied: 0,
        prolonged: 0,
        restricted: 0,
        fresh: 0,
        fresh_kept: 0,
        volume: 0,
    };
    let lmax = old.num_levels().max(new.num_levels()) - 1;
    for l in 0..new.num_levels() {
        let r = new.ranges[l];
        for p in r[0]..r[3] {
            let m = new.morton[p as usize];
            let s = map.src[p as usize];
            let kind = TransferKind::from_u8(map.kind[p as usize]);
            let role = role_at(&r, p);
            let bad = |why: &str| {
                fail(format!(
                    "new patch {p} (level {l}, {:?}, {role:?}): {kind:?} from {s}: {why}",
                    morton_decode(m)
                ))
            };
            match (role, kind) {
                (Role::Real, Some(TransferKind::Copy)) => {
                    if !old_real(l, s) || old.morton[s as usize] != m {
                        return bad("source is not the same real patch");
                    }
                    used[s as usize] = used[s as usize].saturating_add(8);
                    rep.copied += 1;
                }
                (Role::Real, Some(TransferKind::Prolong)) => {
                    if l == 0 || !old_real(l - 1, s) || old.morton[s as usize] != m >> 3 {
                        return bad("source is not the real parent");
                    }
                    used[s as usize] = used[s as usize].saturating_add(1);
                    rep.prolonged += 1;
                }
                (Role::Real, Some(TransferKind::Restrict)) => {
                    for o in 0..CHILDREN as i32 {
                        if !old_real(l + 1, s + o)
                            || old.morton[(s + o) as usize] != (m << 3) | o as u64
                        {
                            return bad("sources are not the eight real children");
                        }
                        used[(s + o) as usize] = used[(s + o) as usize].saturating_add(8);
                    }
                    rep.restricted += 1;
                }
                (Role::Ghost | Role::Covered, Some(TransferKind::Fresh)) => {
                    rep.fresh += 1;
                    if s >= 0 {
                        let same = l < old.num_levels() && {
                            let q = old.ranges[l];
                            (s as u32) >= q[0]
                                && (s as u32) < q[3]
                                && role_at(&q, s as u32) == role
                                && old.morton[s as usize] == m
                        };
                        if !same {
                            return bad("the old patch is not the same patch in the same role");
                        }
                        rep.fresh_kept += 1;
                    }
                }
                _ => return bad("kind does not fit the role"),
            }
            if role == Role::Real {
                rep.volume += 1u128 << (3 * (lmax - l));
            }
        }
    }
    let mut old_volume: u128 = 0;
    for l in 0..old.num_levels() {
        let q = old.ranges[l];
        for p in q[0]..q[3] {
            let want = if p < q[1] { 8 } else { 0 };
            if used[p as usize] != want {
                return fail(format!(
                    "old patch {p} (level {l}, {:?}, {:?}) is consumed {}/8 times, expected {}/8",
                    morton_decode(old.morton[p as usize]),
                    role_at(&q, p),
                    used[p as usize],
                    want
                ));
            }
            if p < q[1] {
                old_volume += 1u128 << (3 * (lmax - l));
            }
        }
    }
    if old_volume != rep.volume {
        return fail(format!(
            "volume changes from {old_volume} to {}",
            rep.volume
        ));
    }
    if map.level_unchanged.len() != new.num_levels() {
        return fail("level_unchanged has the wrong length".into());
    }
    for l in 0..new.num_levels() {
        if map.level_unchanged[l] {
            let same = l < old.num_levels() && {
                let (r, q) = (new.ranges[l], old.ranges[l]);
                (1..4).all(|k| r[k] - r[0] == q[k] - q[0])
                    && new.morton[r[0] as usize..r[3] as usize]
                        == old.morton[q[0] as usize..q[3] as usize]
            };
            if !same {
                return fail(format!("level {l} is marked unchanged but differs"));
            }
        }
    }
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapt::{AdaptOptions, Adapted, adapt};
    use crate::key::Domain;

    fn refine_one(t: &Topology, key: PatchKey) -> Adapted {
        let mut refine = vec![false; t.num_patches()];
        refine[t.find(key).expect("patch exists") as usize] = true;
        let none = vec![false; t.num_patches()];
        let opts = AdaptOptions {
            max_level: 4,
            min_level: 1,
            buffer: 0,
        };
        adapt(t, &opts, &refine, &none).expect("adapt")
    }

    /// A 4x4x4 box with patch (1,1,1) refined and its first child refined again: three levels
    /// with ghost and covered patches.
    fn sample() -> (Topology, Adapted) {
        let domain = Domain::new([4, 4, 4], [false; 3]).expect("domain");
        let base = Topology::uniform(domain).expect("uniform");
        let one = refine_one(&base, PatchKey::new(0, 1, 1, 1)).topology;
        let two = refine_one(&one, PatchKey::new(1, 2, 2, 2));
        check_topology(&two.topology).expect("the sample is valid");
        check_transfer(&one, &two.topology, &two.transfer).expect("the sample transfer is valid");
        (one, two)
    }

    fn rejects(t: &Topology, needle: &str) {
        match check_topology(t) {
            Ok(_) => panic!("damage went unnoticed; expected an error containing '{needle}'"),
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains(needle), "expected '{needle}' in: {msg}");
                println!("caught: {msg}");
            }
        }
    }

    /// Removes patch `p` from the Morton list and the neighbour table and shifts the ranges.
    fn remove_patch(t: &mut Topology, level: usize, role: Role, p: u32) {
        t.morton.remove(p as usize);
        t.nbr.drain(p as usize * NBR..(p as usize + 1) * NBR);
        let first = match role {
            Role::Real => 1,
            Role::Ghost => 2,
            Role::Covered => 3,
        };
        for k in first..4 {
            t.ranges[level][k] -= 1;
        }
        for r in &mut t.ranges[level + 1..] {
            for v in r.iter_mut() {
                *v -= 1;
            }
        }
    }

    /// A 2x2x2 box: patch (0,0,0) is refined and its child 0 is an absent position.
    fn sample_with_hole() -> Topology {
        let domain = Domain::new([2, 2, 2], [false; 3]).expect("domain");
        let mut leaves: Vec<PatchKey> = (1..8u64).map(|m| PatchKey::from_morton(0, m)).collect();
        leaves.extend((1..8u64).map(|m| PatchKey::from_morton(1, m)));
        let t = Topology::from_leaves_with_holes(domain, &leaves, &[PatchKey::new(1, 0, 0, 0)])
            .expect("the sample is valid");
        check_topology(&t).expect("the sample passes");
        t
    }

    #[test]
    fn damage_around_absent_positions_is_caught() {
        let t = sample_with_hole();
        let rep = check_topology(&t).expect("valid");
        // The seven siblings of the hole each miss one neighbour.
        assert_eq!((rep.holes, rep.absent_slots), (1, 7));
        assert_eq!(rep.counts.real, 14);
        let covered = t.covered_range(0).start;
        assert_eq!(t.children_of(covered)[0], -1);
        assert!(t.children_of(covered)[1..].iter().all(|&c| c >= 0));

        // The hole forgotten: the box is no longer filled.
        let mut bad = t.clone();
        bad.holes.clear();
        rejects(&bad, "the box has");
        // A hole where a real patch is, and one around a covered patch.
        let mut bad = t.clone();
        bad.holes[1] = vec![0, 1];
        rejects(&bad, "lies in the absent position");
        let mut bad = t.clone();
        bad.holes[0] = vec![0];
        rejects(
            &bad,
            "Covered patch at level 0, [0, 0, 0] lies in the absent position",
        );
        // Order, bounds, levels.
        let mut bad = t.clone();
        bad.holes[1] = vec![0, 0];
        rejects(&bad, "absent positions are not in strict Morton order");
        let mut bad = t.clone();
        bad.holes[1] = vec![0, PatchKey::new(1, 4, 0, 0).morton()];
        rejects(&bad, "lies outside the box");
        let mut bad = t.clone();
        bad.holes.push(Vec::new());
        rejects(&bad, "absent positions on 3 levels");
        // A hole inside a leaf: where a ghost patch lies it is caught as such, elsewhere by
        // its parent, which is a real patch and not a refined node.
        let mut bad = t.clone();
        bad.holes[1] = vec![0, 8];
        rejects(
            &bad,
            "Ghost patch at level 1, [2, 0, 0] lies in the absent position",
        );
        let mut bad = t.clone();
        bad.holes[1] = vec![0, 63];
        rejects(&bad, "is not a refined node");
        // A neighbour entry that points into the hole.
        let p = t
            .find(PatchKey::new(1, 1, 0, 0))
            .expect("sibling of the hole");
        assert_eq!(t.nbr_of(p)[12], -1);
        let mut bad = t.clone();
        bad.nbr[p as usize * NBR + 12] = p as i32;
        rejects(&bad, "neighbour slot 12");
        // The child table of the covered parent: -1 exactly at the hole.
        let mut bad = t.clone();
        bad.cov_children[0] = bad.cov_children[1];
        rejects(&bad, "child 0 is");
        let mut bad = t.clone();
        bad.cov_children[1] = -1;
        rejects(&bad, "child 1 is -1");

        // A transfer map between meshes with different absent positions is refused.
        let full = Topology::uniform(t.domain()).expect("uniform");
        let map = TransferMap::identity(&t);
        let e = check_transfer(&full, &t, &map).expect_err("different holes");
        assert!(e.to_string().contains("different absent positions"), "{e}");
        check_transfer(&t, &t, &map).expect("identity");
    }

    #[test]
    fn neighbour_table_damage_is_caught() {
        let (_, s) = sample();
        let t = s.topology;
        let p = t.real_range(1).start;
        // A wrong neighbour.
        let mut bad = t.clone();
        bad.nbr[p as usize * NBR + 14] = p as i32;
        rejects(&bad, "neighbour slot 14");
        // A missing neighbour inside the box.
        let mut bad = t.clone();
        bad.nbr[p as usize * NBR + 14] = -1;
        rejects(&bad, "neighbour slot 14");
        // The centre slot.
        let mut bad = t.clone();
        bad.nbr[p as usize * NBR + NBR_SELF] = -1;
        rejects(&bad, "neighbour slot 13");
        // A neighbour where the box ends.
        let corner = t.find(PatchKey::new(0, 3, 3, 3)).expect("corner patch");
        let mut bad = t.clone();
        bad.nbr[corner as usize * NBR + 26] = corner as i32;
        rejects(&bad, "neighbour slot 26");
    }

    #[test]
    fn incomplete_and_superfluous_layers_are_caught() {
        let (_, s) = sample();
        let t = s.topology;
        // One ghost patch missing.
        let mut bad = t.clone();
        let g = t.ghost_range(1).end - 1;
        let n = t.ghost_range(1).len();
        remove_patch(&mut bad, 1, Role::Ghost, g);
        bad.ghost_src
            .remove((t.ghost_off[1] + g - t.ranges[1][1]) as usize);
        for off in &mut bad.ghost_off[2..] {
            *off -= 1;
        }
        rejects(
            &bad,
            &format!(
                "{} Ghost patches, {} required (layer not complete)",
                n - 1,
                n
            ),
        );
        // A ghost patch far from every real patch of its level: (7,7,7) on level 1.
        let mut bad = t.clone();
        bad.morton[g as usize] = PatchKey::new(1, 7, 7, 7).morton();
        rejects(&bad, "layer not minimal");
        // One covered patch missing.
        let mut bad = t.clone();
        let c = t.covered_range(1).start;
        remove_patch(&mut bad, 1, Role::Covered, c);
        let at = t.cov_off[1] as usize * CHILDREN;
        bad.cov_children.drain(at..at + CHILDREN);
        for off in &mut bad.cov_off[2..] {
            *off -= 1;
        }
        rejects(&bad, "0 Covered patches, 1 required (layer not complete)");
    }

    #[test]
    fn order_range_and_tiling_damage_is_caught() {
        let (_, s) = sample();
        let t = s.topology;
        let r = t.real_range(2);
        let mut bad = t.clone();
        bad.morton.swap(r.start as usize, r.start as usize + 1);
        rejects(&bad, "not in strict Morton order");
        let mut bad = t.clone();
        bad.ranges[1][1] -= 1;
        rejects(&bad, "offsets disagree with ranges");
        let mut bad = t.clone();
        bad.ranges[1][0] += 1;
        rejects(&bad, "not contiguous");
        let mut bad = t.clone();
        bad.morton[r.end as usize - 1] = PatchKey::new(2, 16, 0, 0).morton();
        rejects(&bad, "outside the box");
        // A real patch missing: the leaves no longer fill the box.
        let mut bad = t.clone();
        remove_patch(&mut bad, 0, Role::Real, t.real_range(0).end - 1);
        rejects(&bad, "cover volume");
        // A real patch inside another real patch: the covered level-0 patch declared real.
        let mut bad = t.clone();
        let c = t.covered_range(0).start;
        let m = bad.morton.remove(c as usize);
        let at = t.morton[..t.ranges[0][1] as usize].partition_point(|&k| k < m);
        bad.morton.insert(at, m);
        bad.ranges[0][1] += 1;
        bad.ranges[0][2] += 1;
        bad.cov_children.drain(..CHILDREN);
        for off in &mut bad.cov_off[1..] {
            *off -= 1;
        }
        rejects(&bad, "lies inside the real patch");
    }

    #[test]
    fn cross_level_table_damage_is_caught() {
        let (_, s) = sample();
        let t = s.topology;
        let mut bad = t.clone();
        bad.ghost_src[0] = t.real_range(0).end as i32 - 1;
        rejects(&bad, "is not its real parent");
        let mut bad = t.clone();
        bad.cov_children.swap(0, 1);
        rejects(&bad, "not a real or covered child");
        let mut bad = t.clone();
        let last = bad.cov_children.len() - 1;
        bad.cov_children[last] = -1;
        rejects(&bad, "not a real or covered child");
    }

    #[test]
    fn a_level_jump_of_two_is_caught() {
        // A 2x1x1 box built by hand: patch 0 is refined, its four children on the side of
        // patch 1 are refined again, so level-2 patches touch the level-0 patch 1.
        let domain = Domain::new([2, 1, 1], [false; 3]).expect("domain");
        let mut morton = vec![1u64];
        morton.extend([0u64, 2, 4, 6]);
        for parent in [1u64, 3, 5, 7] {
            morton.extend((0..8).map(|o| (parent << 3) | o));
        }
        let t = Topology {
            domain,
            holes: Vec::new(),
            ranges: vec![[0, 1, 1, 1], [1, 5, 5, 5], [5, 37, 37, 37]],
            nbr: vec![-1; morton.len() * NBR],
            morton,
            ghost_src: Vec::new(),
            ghost_off: vec![0; 4],
            cov_children: Vec::new(),
            cov_off: vec![0; 4],
        };
        rejects(&t, "level jump above one");
        // The builder refuses the same leaves.
        let leaves = t.leaves();
        let e = Topology::from_leaves(domain, &leaves).expect_err("unbalanced leaves");
        assert!(matches!(e, MeshError::Unbalanced { .. }), "{e}");
    }

    #[test]
    fn transfer_map_damage_is_caught() {
        let (old, s) = sample();
        let (new, map) = (s.topology, s.transfer);
        let caught = |m: &TransferMap, needle: &str| match check_transfer(&old, &new, m) {
            Ok(_) => panic!("damage went unnoticed; expected '{needle}'"),
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains(needle), "expected '{needle}' in: {msg}");
                println!("caught: {msg}");
            }
        };
        let copy = (0..new.num_patches())
            .find(|&p| map.kind[p] == TransferKind::Copy as u8 && new.level_of(p as u32) == 1)
            .expect("a copied patch");
        let prolong = (0..new.num_patches())
            .find(|&p| map.kind[p] == TransferKind::Prolong as u8)
            .expect("a prolonged patch");
        let mut bad = map.clone();
        bad.src[copy] += 1;
        caught(&bad, "source is not the same real patch");
        let mut bad = map.clone();
        bad.kind[copy] = TransferKind::Prolong as u8;
        caught(&bad, "source is not the real parent");
        let mut bad = map.clone();
        bad.kind[copy] = TransferKind::Restrict as u8;
        caught(&bad, "sources are not the eight real children");
        let mut bad = map.clone();
        bad.kind[copy] = TransferKind::Fresh as u8;
        caught(&bad, "kind does not fit the role");
        let mut bad = map.clone();
        bad.src[prolong] = -1;
        caught(&bad, "source is not the real parent");
        let mut bad = map.clone();
        bad.kind[prolong] = 9;
        caught(&bad, "kind does not fit the role");
        let ghost = new.ghost_range(2).start as usize;
        let mut bad = map.clone();
        bad.kind[ghost] = TransferKind::Copy as u8;
        caught(&bad, "kind does not fit the role");
        let mut bad = map.clone();
        bad.src[ghost] = 0;
        caught(&bad, "not the same patch in the same role");
        let mut bad = map.clone();
        bad.level_unchanged[2] = true;
        caught(&bad, "marked unchanged but differs");
        let mut bad = map.clone();
        bad.kind.pop();
        caught(&bad, "entries for");
        // A map that belongs to another pair of topologies.
        match check_transfer(&new, &new, &map) {
            Ok(_) => panic!("a foreign map went unnoticed"),
            Err(e) => println!("caught: {e}"),
        }
    }
}
