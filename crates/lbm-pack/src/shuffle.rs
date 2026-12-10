//! Regrouping of the bytes or bits of 64-bit words so that a byte-oriented compressor sees
//! like next to like.

/// How the words of a block are laid out for a general-purpose compressor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// Words as stored, little endian.
    None,
    /// All lowest bytes first, then all second bytes, and so on.
    Bytes,
    /// All lowest bits first (64 bit planes, each packed into bytes).
    Bits,
}

impl Group {
    pub fn id(self) -> u8 {
        match self {
            Group::None => 0,
            Group::Bytes => 1,
            Group::Bits => 2,
        }
    }

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Group::None),
            1 => Some(Group::Bytes),
            2 => Some(Group::Bits),
            _ => None,
        }
    }
}

/// Bytes of `words` in the layout `group`. The result has `8 * words.len()` bytes, except
/// for [`Group::Bits`], which pads every plane to a whole byte.
pub fn group(words: &[u64], group: Group) -> Vec<u8> {
    let n = words.len();
    match group {
        Group::None => {
            let mut out = Vec::with_capacity(n * 8);
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        }
        Group::Bytes => {
            let mut out = vec![0u8; n * 8];
            for (k, plane) in out.chunks_exact_mut(n.max(1)).enumerate().take(8) {
                let shift = 8 * k as u32;
                for (b, w) in plane.iter_mut().zip(words) {
                    *b = (w >> shift) as u8;
                }
            }
            out
        }
        Group::Bits => {
            let plane_len = n.div_ceil(8);
            let mut out = vec![0u8; plane_len * 64];
            for (chunk_index, chunk) in words.chunks(8).enumerate() {
                let mut block = [0u64; 8];
                block[..chunk.len()].copy_from_slice(chunk);
                // Byte `chunk_index` of plane `k` holds bit `k` of the eight words.
                for k in 0..64 {
                    let mut byte = 0u8;
                    for (j, w) in block.iter().enumerate() {
                        byte |= (((w >> k) & 1) as u8) << j;
                    }
                    out[k * plane_len + chunk_index] = byte;
                }
            }
            out
        }
    }
}

/// Inverse of [`group`]: fills `words` from `bytes`. Returns false when the length of
/// `bytes` does not match.
pub fn ungroup(bytes: &[u8], group: Group, words: &mut [u64]) -> bool {
    let n = words.len();
    match group {
        Group::None => {
            if bytes.len() != n * 8 {
                return false;
            }
            for (w, b) in words.iter_mut().zip(bytes.chunks_exact(8)) {
                let mut a = [0u8; 8];
                a.copy_from_slice(b);
                *w = u64::from_le_bytes(a);
            }
        }
        Group::Bytes => {
            if bytes.len() != n * 8 {
                return false;
            }
            words.fill(0);
            for (k, plane) in bytes.chunks_exact(n.max(1)).enumerate().take(8) {
                let shift = 8 * k as u32;
                for (b, w) in plane.iter().zip(words.iter_mut()) {
                    *w |= u64::from(*b) << shift;
                }
            }
        }
        Group::Bits => {
            let plane_len = n.div_ceil(8);
            if bytes.len() != plane_len * 64 {
                return false;
            }
            for (chunk_index, chunk) in words.chunks_mut(8).enumerate() {
                let mut block = [0u64; 8];
                for k in 0..64 {
                    let byte = bytes[k * plane_len + chunk_index];
                    for (j, w) in block.iter_mut().enumerate() {
                        *w |= u64::from((byte >> j) & 1) << k;
                    }
                }
                chunk.copy_from_slice(&block[..chunk.len()]);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_layout_round_trips() {
        for n in [0usize, 1, 7, 8, 9, 1000] {
            let words: Vec<u64> = (0..n as u64)
                .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i << 40))
                .collect();
            for g in [Group::None, Group::Bytes, Group::Bits] {
                let bytes = group(&words, g);
                let mut back = vec![1u64; n];
                assert!(ungroup(&bytes, g, &mut back));
                assert_eq!(back, words, "{g:?} with {n} words");
                assert_eq!(Group::from_id(g.id()), Some(g));
            }
        }
        let mut two = [0u64; 2];
        assert!(!ungroup(&[0u8; 15], Group::Bytes, &mut two));
    }

    #[test]
    fn byte_planes_are_in_order() {
        let bytes = group(
            &[0x0807_0605_0403_0201, 0x1817_1615_1413_1211],
            Group::Bytes,
        );
        assert_eq!(&bytes[..4], &[0x01, 0x11, 0x02, 0x12]);
        assert_eq!(&bytes[14..], &[0x08, 0x18]);
    }
}
