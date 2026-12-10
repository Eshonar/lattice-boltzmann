//! The entropy stage for residuals: the bit length of every residual is Huffman-coded as
//! the difference to the length before it, and the bits below the leading one follow as
//! they are.
//!
//! Cells are visited in storage order and the 27 directions of a cell in the order
//! [`crate::predict::ORDER`]. The length of the rest direction is coded against the rest
//! direction of the cell before, every other one against the direction before it in the
//! same cell. Each of the 27 positions has its own code, so the systematic steps between
//! directions (faces to edges, predicted to unpredicted) cost nothing.

use lbm_core::{PATCH_CELLS, Q};

use crate::bitio::{BitReader, BitWriter, bit_length};
use crate::huffman::{self, Decoder, Encoder};
use crate::predict::{ORDER, PATCH_VALUES};

/// Symbols of one code: length differences `-64..=64`.
const SYMBOLS: usize = 129;
const BIAS: i32 = 64;

/// Calls `visit(position, slot)` for every slot of every cell with data, in coding order.
#[inline]
fn for_each_slot(mask: &[u64], mut visit: impl FnMut(usize, usize)) {
    for (p, &m) in mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        for c in 0..PATCH_CELLS {
            if (m >> c) & 1 == 1 {
                let base = p * PATCH_VALUES + c;
                for (i, &q) in ORDER.iter().enumerate() {
                    visit(i, base + q * PATCH_CELLS);
                }
            }
        }
    }
}

/// Appends the coded residuals of a block to `out`. Residuals of cells outside `mask` are
/// not stored; the decoder sets them to zero.
pub fn encode(res: &[u64], mask: &[u64], out: Vec<u8>) -> Vec<u8> {
    assert_eq!(res.len(), mask.len() * PATCH_VALUES);
    // A block without data has no codes either.
    if mask.iter().all(|m| *m == 0) {
        return out;
    }
    let mut freq = vec![[0u64; SYMBOLS]; Q];
    let mut rest = 0i32;
    let mut prev = 0i32;
    for_each_slot(mask, |i, slot| {
        let n = bit_length(res[slot]) as i32;
        if i == 0 {
            prev = rest;
            rest = n;
        }
        freq[i][(n - prev + BIAS) as usize] += 1;
        prev = n;
    });
    let mut w = BitWriter::new(out);
    let encoders: Vec<Encoder> = freq
        .iter()
        .map(|f| {
            let lengths = huffman::code_lengths(f);
            huffman::put_lengths(&mut w, &lengths);
            Encoder::new(&lengths)
        })
        .collect();
    let mut rest = 0i32;
    let mut prev = 0i32;
    for_each_slot(mask, |i, slot| {
        let z = res[slot];
        let n = bit_length(z) as i32;
        if i == 0 {
            prev = rest;
            rest = n;
        }
        encoders[i].put(&mut w, (n - prev + BIAS) as usize);
        if n > 1 {
            w.put_wide(z & !(1u64 << (n - 1)), n as u32 - 1);
        }
        prev = n;
    });
    w.finish()
}

/// Reads the residuals written by [`encode`]. `None` when the bytes are not a valid stream.
pub fn decode(bytes: &[u8], mask: &[u64], res: &mut [u64]) -> Option<()> {
    if res.len() != mask.len() * PATCH_VALUES {
        return None;
    }
    if mask.iter().all(|m| *m == 0) {
        res.fill(0);
        return bytes.is_empty().then_some(());
    }
    let mut r = BitReader::new(bytes);
    let mut decoders = Vec::with_capacity(Q);
    for _ in 0..Q {
        let lengths = huffman::get_lengths(&mut r, SYMBOLS)?;
        decoders.push(Decoder::new(&lengths)?);
    }
    let mut rest = 0i32;
    for (p, &m) in mask.iter().enumerate() {
        let patch = &mut res[p * PATCH_VALUES..(p + 1) * PATCH_VALUES];
        if m == 0 {
            patch.fill(0);
            continue;
        }
        for c in 0..PATCH_CELLS {
            if (m >> c) & 1 == 0 {
                for q in 0..Q {
                    patch[q * PATCH_CELLS + c] = 0;
                }
                continue;
            }
            let mut prev = rest;
            for (i, &q) in ORDER.iter().enumerate() {
                let n = prev + decoders[i].get(&mut r)? as i32 - BIAS;
                if !(0..=64).contains(&n) {
                    return None;
                }
                patch[q * PATCH_CELLS + c] = match n {
                    0 => 0,
                    1 => 1,
                    _ => (1u64 << (n - 1)) | r.get_wide(n as u32 - 1),
                };
                if i == 0 {
                    rest = n;
                }
                prev = n;
            }
        }
    }
    (!r.overrun()).then_some(())
}

/// What the stage costs for the residuals of a block: `(coded slots, bits of the length
/// codes at their entropy, bits below the leading ones)`.
pub fn estimate(res: &[u64], mask: &[u64]) -> (u64, f64, u64) {
    let mut freq = vec![[0u64; SYMBOLS]; Q];
    let mut rest = 0i32;
    let mut prev = 0i32;
    let mut raw = 0u64;
    let mut count = 0u64;
    for_each_slot(mask, |i, slot| {
        let n = bit_length(res[slot]) as i32;
        if i == 0 {
            prev = rest;
            rest = n;
        }
        freq[i][(n - prev + BIAS) as usize] += 1;
        prev = n;
        raw += (n as u64).saturating_sub(1);
        count += 1;
    });
    let mut bits = 0.0;
    for f in &freq {
        let total: u64 = f.iter().sum();
        for &c in f.iter().filter(|c| **c > 0) {
            bits -= c as f64 * (c as f64 / total as f64).log2();
        }
    }
    (count, bits, raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residuals_of_every_length_round_trip() {
        let patches = 5;
        let mask = [u64::MAX, 0, 0x8000_0000_0000_0001, 0x00ff_00ff_00ff_00ff, 1];
        let mut res = vec![0u64; patches * PATCH_VALUES];
        let mut state = 99u64;
        for_each_slot(&mask, |i, slot| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = (state >> 58) as u32 + (i as u32 % 3) * 20;
            res[slot] = match n {
                0 => 0,
                64.. => state | (1 << 63),
                _ => (state >> (64 - n)) | (1 << (n - 1)),
            };
        });
        res[0] = u64::MAX;
        res[PATCH_CELLS] = 0;
        let bytes = encode(&res, &mask, vec![0xaa, 0xbb]);
        assert_eq!(&bytes[..2], &[0xaa, 0xbb]);
        let mut back = vec![5u64; res.len()];
        assert_eq!(decode(&bytes[2..], &mask, &mut back), Some(()));
        assert!(back == res);
        // A truncated stream is refused, not misread.
        let mut again = vec![0u64; res.len()];
        assert_eq!(decode(&bytes[2..bytes.len() / 2], &mask, &mut again), None);
    }

    #[test]
    fn estimate_matches_the_stream() {
        let mask = [u64::MAX; 4];
        let mut res = vec![0u64; 4 * PATCH_VALUES];
        let mut state = 5u64;
        for (k, v) in res.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = 20 + (state >> 61) as u32 + (k / PATCH_CELLS % 27) as u32 / 9 * 6;
            *v = (state >> (64 - n)) | (1 << (n - 1));
        }
        let (count, code_bits, raw_bits) = estimate(&res, &mask);
        let bytes = encode(&res, &mask, Vec::new());
        let actual = bytes.len() as f64 * 8.0;
        let expect = code_bits + raw_bits as f64;
        println!(
            "{count} slots: estimate {:.0} bits, stream {:.0} bits (limit: within 2 % above)",
            expect, actual
        );
        assert_eq!(count, 4 * PATCH_VALUES as u64);
        assert!(actual >= expect && actual < expect * 1.02);
    }
}
