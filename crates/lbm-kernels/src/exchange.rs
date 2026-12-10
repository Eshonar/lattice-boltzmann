//! What two devices that share a level send each other every step (`docs/DESIGN.md`
//! section 7.2), as element lists for the pack and unpack primitives.
//!
//! Each device holds its own patches and copies of the other device's patches that touch
//! them, in a patch numbering of its own. Per step and direction two things cross:
//!
//! * M of the face cell layer of every owned patch whose face neighbour belongs to the other
//!   device, after phase (a): the other device reads it for its gradients in phase (b);
//! * the F slots that the cells of the owned patches pushed into the copies in phase (b):
//!   they belong to cells of the other device.
//!
//! Flags, the neighbour table and the wall table do not change between regrids; they are
//! set once when a device's part is built. The lists depend on the flags (a value pushed at
//! a solid cell bounces back and does not cross), so they are rebuilt with the parts.

use lbm_core::{
    FLAG_FLUID, FLAG_INACTIVE, MACRO, NBR, NBR_SELF, PATCH_CELLS, PATCH_N, PUSH, Q, cell_index,
    f_index, macro_index, nbr_index,
};

use crate::error::KernelError;
use crate::ffi::NbrIx;
use crate::patchlist::{PatchList, SlotList};

/// One device's part of a level in that device's patch numbering: its own patches and the
/// copies of the other device's patches next to them.
#[derive(Clone, Copy, Debug)]
pub struct PartView<'a> {
    /// Neighbour table `[patch][27]`. Rows of copies are not read.
    pub nbr: &'a [NbrIx],
    /// Flags `[patch][64]`, of the copies as well.
    pub flags: &'a [u8],
    /// True for a copy of a patch that the other device owns.
    pub is_copy: &'a [bool],
    /// Index of the same patch on the other device, `-1` if that device does not hold it.
    pub peer: &'a [NbrIx],
}

impl PartView<'_> {
    pub fn n_patches(&self) -> usize {
        self.is_copy.len()
    }

    fn check(&self) -> Result<(), KernelError> {
        let n = self.n_patches();
        if self.nbr.len() != n * NBR || self.flags.len() != n * PATCH_CELLS || self.peer.len() != n
        {
            return Err(KernelError::invalid(
                "PartView: nbr, flags, is_copy and peer disagree on the patch count",
            ));
        }
        if let Some(i) = self
            .nbr
            .iter()
            .position(|&q| q < -1 || q as i64 >= n as i64)
        {
            return Err(KernelError::invalid(format!(
                "PartView: neighbour entry {} of patch {} is {}",
                i % NBR,
                i / NBR,
                self.nbr[i]
            )));
        }
        Ok(())
    }

    /// The other device's copy slots among the 27 neighbours of owned patch `p`, as a bit
    /// mask over the neighbour slots.
    fn foreign_slots(&self, p: usize) -> u32 {
        let mut mask = 0u32;
        for (s, &q) in self.nbr[p * NBR..(p + 1) * NBR].iter().enumerate() {
            if s != NBR_SELF && q >= 0 && self.is_copy[q as usize] {
                mask |= 1 << s;
            }
        }
        mask
    }

    /// The owned patches with one of their 26 neighbours on the other device (the border
    /// set, stepped first) and the other owned patches (the interior set).
    pub fn border_and_interior(&self) -> Result<(PatchList, PatchList), KernelError> {
        self.check()?;
        let (mut border, mut interior) = (Vec::new(), Vec::new());
        for p in 0..self.n_patches() {
            if self.is_copy[p] {
                continue;
            }
            if self.foreign_slots(p) != 0 {
                border.push(p as u64);
            } else {
                interior.push(p as u64);
            }
        }
        Ok((PatchList::new(border)?, PatchList::new(interior)?))
    }
}

/// The element lists of one direction of the exchange. Entry `i` of a source list and entry
/// `i` of the matching destination list name the same value on the two devices. Both pairs
/// are in increasing order of the destination, which lets the receiver unpack on several
/// threads; when the two devices number the shared patches in the same order, the source
/// lists are increasing as well.
#[derive(Clone, Debug, Default)]
pub struct DirectionLists {
    /// M elements on the sending device (in its owned patches), packed after phase (a).
    pub m_src: SlotList,
    /// The same elements on the receiving device (in its copies).
    pub m_dst: SlotList,
    /// F elements on the sending device, in the buffer that is `F_dst` during phase (b):
    /// slots of the copies that its own cells pushed into.
    pub f_src: SlotList,
    /// The same elements on the receiving device (in its owned patches), in the buffer that
    /// was `F_dst` during phase (b).
    pub f_dst: SlotList,
}

impl DirectionLists {
    /// Bytes this direction moves per step.
    pub fn bytes_per_step(&self) -> u64 {
        self.m_src.bytes() + self.f_src.bytes()
    }
}

/// The cells of the layer of a patch that faces the neighbour in `slot` (a face slot), as a
/// bit mask over the 64 cells.
fn face_layer(axis: usize, plus: bool) -> u64 {
    let fixed = if plus { PATCH_N - 1 } else { 0 };
    let mut mask = 0u64;
    for a in 0..PATCH_N {
        for b in 0..PATCH_N {
            let mut x = [0usize; 3];
            x[axis] = fixed;
            x[(axis + 1) % 3] = a;
            x[(axis + 2) % 3] = b;
            mask |= 1 << cell_index(x[0], x[1], x[2]);
        }
    }
    mask
}

/// What `from` sends to `to` every step. Both views describe the same level; `peer` of one
/// must be the inverse of `peer` of the other, and the flags of a patch must be the same on
/// both devices.
pub fn direction_lists(
    from: &PartView<'_>,
    to: &PartView<'_>,
) -> Result<DirectionLists, KernelError> {
    from.check()?;
    to.check()?;
    // the same patch on the receiving device, which must hold it in the expected role
    let peer_of = |p: usize, as_copy: bool| -> Result<usize, KernelError> {
        let q = from.peer[p];
        if q < 0
            || q as usize >= to.n_patches()
            || to.is_copy[q as usize] != as_copy
            || to.peer[q as usize] != p as NbrIx
        {
            return Err(KernelError::invalid(format!(
                "exchange: patch {p} of the sending device has no matching {} on the receiving device",
                if as_copy { "copy" } else { "owner" }
            )));
        }
        Ok(q as usize)
    };
    let same_flag = |p: usize, q: usize, c: usize| -> Result<u8, KernelError> {
        let f = from.flags[p * PATCH_CELLS + c];
        if to.flags[q * PATCH_CELLS + c] != f {
            return Err(KernelError::invalid(format!(
                "exchange: cell {c} of patch {p} has flag {f} on the sending device and {} on the receiving one",
                to.flags[q * PATCH_CELLS + c]
            )));
        }
        Ok(f)
    };

    // (element on the receiver, element on the sender)
    let mut m_pairs: Vec<(u64, u64)> = Vec::new();
    let mut f_pairs: Vec<(u64, u64)> = Vec::new();
    for p in 0..from.n_patches() {
        if from.is_copy[p] {
            continue;
        }
        let foreign = from.foreign_slots(p);
        if foreign == 0 {
            continue;
        }

        // M: the cell layers that face a patch of the other device
        let mut layer = 0u64;
        for axis in 0..3 {
            for plus in [false, true] {
                let mut d = [0i32; 3];
                d[axis] = if plus { 1 } else { -1 };
                if foreign & (1 << nbr_index(d[0], d[1], d[2])) != 0 {
                    layer |= face_layer(axis, plus);
                }
            }
        }
        if layer != 0 {
            let q = peer_of(p, true)?;
            for k in 0..MACRO {
                for c in 0..PATCH_CELLS {
                    if layer & (1 << c) == 0 || same_flag(p, q, c)? == FLAG_INACTIVE {
                        continue;
                    }
                    m_pairs.push((macro_index(q, k, c) as u64, macro_index(p, k, c) as u64));
                }
            }
        }

        // F: what the fluid cells of this patch push into fluid cells of the copies
        let nbr = &from.nbr[p * NBR..(p + 1) * NBR];
        for c in 0..PATCH_CELLS {
            if from.flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            for (dir, target) in PUSH[c].iter().enumerate().take(Q) {
                let slot = target.nbr as usize;
                if foreign & (1 << slot) == 0 {
                    continue;
                }
                let pn = nbr[slot] as usize;
                let tc = target.cell as usize;
                let qn = peer_of(pn, false)?;
                if same_flag(pn, qn, tc)? != FLAG_FLUID {
                    continue;
                }
                f_pairs.push((f_index(qn, dir, tc) as u64, f_index(pn, dir, tc) as u64));
            }
        }
    }
    m_pairs.sort_unstable();
    f_pairs.sort_unstable();
    let lists = DirectionLists {
        m_src: SlotList::new(m_pairs.iter().map(|p| p.1).collect()),
        m_dst: SlotList::new(m_pairs.iter().map(|p| p.0).collect()),
        f_src: SlotList::new(f_pairs.iter().map(|p| p.1).collect()),
        f_dst: SlotList::new(f_pairs.iter().map(|p| p.0).collect()),
    };
    if !lists.m_dst.is_distinct() || !lists.f_dst.is_distinct() {
        return Err(KernelError::invalid(
            "exchange: two values for one element of the receiving device",
        ));
    }
    Ok(lists)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_layers_have_sixteen_cells_on_the_right_side() {
        for axis in 0..3 {
            for plus in [false, true] {
                let mask = face_layer(axis, plus);
                assert_eq!(mask.count_ones(), 16);
                for c in 0..PATCH_CELLS {
                    let x = lbm_core::cell_coords(c);
                    let on = x[axis] == if plus { PATCH_N - 1 } else { 0 };
                    assert_eq!(mask & (1 << c) != 0, on);
                }
            }
        }
    }
}
