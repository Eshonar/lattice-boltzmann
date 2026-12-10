//! Sets of patches and of buffer elements that do not form a range.
//!
//! A device steps the patches next to another device before the rest (`docs/DESIGN.md`
//! section 7.2). Neither set is contiguous in the level's patch order, and both change when
//! the split point between the devices moves. They are therefore given as index lists: the
//! kernels look the patch up in the list, the buffers stay where they are.

use std::ops::Range;

use crate::error::KernelError;

/// A set of patches of one level: patch indices (64-bit, as in the C ABI) in strictly
/// increasing order, so that no patch appears twice and a pass over the list walks the
/// buffers forwards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatchList {
    patches: Vec<u64>,
}

impl PatchList {
    /// Takes patch indices that are already in strictly increasing order.
    pub fn new(patches: Vec<u64>) -> Result<Self, KernelError> {
        if let Some(i) = patches.windows(2).position(|w| w[0] >= w[1]) {
            return Err(KernelError::invalid(format!(
                "PatchList: entry {} ({}) does not follow entry {} ({}) in increasing order",
                i + 1,
                patches[i + 1],
                i,
                patches[i]
            )));
        }
        Ok(PatchList { patches })
    }

    /// All patches of a range.
    pub fn from_range(range: Range<usize>) -> Result<Self, KernelError> {
        Ok(PatchList {
            patches: (range.start as u64..range.end.max(range.start) as u64).collect(),
        })
    }

    pub fn len(&self) -> usize {
        self.patches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    pub fn as_slice(&self) -> &[u64] {
        &self.patches
    }

    /// One past the largest patch index; 0 for an empty list.
    pub fn bound(&self) -> usize {
        self.patches.last().map_or(0, |&p| p as usize + 1)
    }

    /// The patches of `0..n_patches` that are not in this list.
    pub fn complement(&self, n_patches: usize) -> Result<PatchList, KernelError> {
        if self.bound() > n_patches {
            return Err(KernelError::invalid(format!(
                "PatchList: list reaches patch {}, outside 0..{n_patches}",
                self.bound()
            )));
        }
        let mut rest = Vec::with_capacity(n_patches - self.patches.len());
        let mut next = self.patches.iter().copied().peekable();
        for p in 0..n_patches as u64 {
            if next.peek() == Some(&p) {
                next.next();
            } else {
                rest.push(p);
            }
        }
        Ok(PatchList { patches: rest })
    }
}

/// Element indices into the M buffer or an F buffer of a level, in the order in which the
/// elements are packed into an exchange buffer. M elements are `(patch * 4 + k) * 64 + cell`,
/// F elements `(patch * 27 + q) * 64 + cell`, as in `lbm_core::macro_index` and `f_index`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotList {
    index: Vec<u64>,
    bound: u64,
    distinct: bool,
    increasing: bool,
}

impl SlotList {
    pub fn new(index: Vec<u64>) -> Self {
        let bound = index.iter().max().map_or(0, |&m| m + 1);
        let increasing = index.windows(2).all(|w| w[0] < w[1]);
        let distinct = increasing || {
            let mut sorted = index.clone();
            sorted.sort_unstable();
            sorted.windows(2).all(|w| w[0] < w[1])
        };
        SlotList {
            index,
            bound,
            distinct,
            increasing,
        }
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn as_slice(&self) -> &[u64] {
        &self.index
    }

    /// One past the largest element index; 0 for an empty list.
    pub fn bound(&self) -> u64 {
        self.bound
    }

    /// True if no element appears twice. Unpacking needs that: two values for one element
    /// would race on the device.
    pub fn is_distinct(&self) -> bool {
        self.distinct
    }

    /// True if the elements are in strictly increasing order. The host unpacks such a list
    /// on several threads, because pieces of the list then write disjoint pieces of the
    /// buffer.
    pub fn is_increasing(&self) -> bool {
        self.increasing
    }

    /// Bytes this list moves per use (8 per element).
    pub fn bytes(&self) -> u64 {
        self.index.len() as u64 * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_list_rejects_disorder_and_complements() {
        assert!(PatchList::new(vec![0, 2, 2]).is_err());
        assert!(PatchList::new(vec![3, 1]).is_err());
        let list = PatchList::new(vec![1, 4, 5]).unwrap();
        assert_eq!(list.bound(), 6);
        assert_eq!(list.complement(7).unwrap().as_slice(), &[0, 2, 3, 6]);
        assert!(list.complement(5).is_err());
        assert_eq!(PatchList::from_range(2..5).unwrap().as_slice(), &[2, 3, 4]);
        assert!(PatchList::default().complement(0).unwrap().is_empty());
    }

    #[test]
    fn slot_list_knows_its_bound_and_duplicates() {
        let a = SlotList::new(vec![7, 3, 9]);
        assert_eq!((a.bound(), a.is_distinct(), a.bytes()), (10, true, 24));
        assert!(!a.is_increasing() && SlotList::new(vec![3, 7, 9]).is_increasing());
        assert!(!SlotList::new(vec![7, 3, 7]).is_distinct());
        assert_eq!(SlotList::new(vec![]).bound(), 0);
    }
}
