//! A plain LZ4 block compressor and its decompressor.
//!
//! It exists to estimate what ParaView's `vtkLZ4DataCompressor` would make of the VTK
//! arrays without adding a dependency: the block format is the one that compressor writes,
//! and the match search is the single-probe hash table of the reference implementation at
//! its default level, without its skip acceleration. Sizes should be within a few percent
//! of the reference; the speed of this code says nothing about the reference.

const MIN_MATCH: usize = 4;
const HASH_BITS: u32 = 16;
/// The last match must start at least this many bytes before the end.
const MF_LIMIT: usize = 12;
/// The last bytes are always literals.
const LAST_LITERALS: usize = 5;

fn read32(data: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]])
}

fn hash(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

fn put_length(out: &mut Vec<u8>, mut len: usize) {
    while len >= 255 {
        out.push(255);
        len -= 255;
    }
    out.push(len as u8);
}

/// Compresses `data` into one LZ4 block.
pub fn compress(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::with_capacity(n / 2 + 16);
    let mut table = vec![u32::MAX; 1 << HASH_BITS];
    let mut anchor = 0;
    let mut i = 0;
    let emit = |out: &mut Vec<u8>, literals: &[u8], offset: usize, match_len: usize| {
        let lit = literals.len();
        let ml = match_len.saturating_sub(MIN_MATCH);
        let token = ((lit.min(15) as u8) << 4) | if match_len > 0 { ml.min(15) as u8 } else { 0 };
        out.push(token);
        if lit >= 15 {
            put_length(out, lit - 15);
        }
        out.extend_from_slice(literals);
        if match_len > 0 {
            out.extend_from_slice(&(offset as u16).to_le_bytes());
            if ml >= 15 {
                put_length(out, ml - 15);
            }
        }
    };
    if n >= MF_LIMIT + 1 {
        let match_limit = n - MF_LIMIT;
        while i <= match_limit {
            let h = hash(read32(data, i));
            let candidate = table[h] as usize;
            table[h] = i as u32;
            if candidate != u32::MAX as usize
                && i - candidate <= 0xffff
                && read32(data, candidate) == read32(data, i)
            {
                let mut len = MIN_MATCH;
                let end = n - LAST_LITERALS;
                while i + len < end && data[candidate + len] == data[i + len] {
                    len += 1;
                }
                emit(&mut out, &data[anchor..i], i - candidate, len);
                i += len;
                anchor = i;
            } else {
                i += 1;
            }
        }
    }
    emit(&mut out, &data[anchor..], 0, 0);
    out
}

/// Decompresses one LZ4 block of known decompressed length. `None` for invalid input.
pub fn decompress(block: &[u8], len: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    let read_length = |i: &mut usize, start: usize| -> Option<usize> {
        let mut v = start;
        if start == 15 {
            loop {
                let b = *block.get(*i)?;
                *i += 1;
                v += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        Some(v)
    };
    loop {
        let token = *block.get(i)?;
        i += 1;
        let lit = read_length(&mut i, (token >> 4) as usize)?;
        out.extend_from_slice(block.get(i..i + lit)?);
        i += lit;
        if i == block.len() {
            break;
        }
        let offset = u16::from_le_bytes([*block.get(i)?, *block.get(i + 1)?]) as usize;
        i += 2;
        let ml = read_length(&mut i, (token & 15) as usize)? + MIN_MATCH;
        if offset == 0 || offset > out.len() || out.len() + ml > len {
            return None;
        }
        let start = out.len() - offset;
        for k in 0..ml {
            out.push(out[start + k]);
        }
    }
    (out.len() == len).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_round_trip() {
        let mut cases: Vec<Vec<u8>> = vec![
            Vec::new(),
            vec![7],
            vec![1; 12],
            vec![1; 13],
            vec![0; 100_000],
            (0..70_000u32).map(|i| (i % 251) as u8).collect(),
        ];
        let mut state = 1u64;
        cases.push(
            (0..50_000)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 56) as u8
                })
                .collect(),
        );
        // Voxel connectivity as the VTK writer produces it: runs of similar 32-bit integers.
        cases.push(
            (0..40_000u32)
                .flat_map(|i| (i / 8 * 3 + i % 8).to_le_bytes())
                .collect(),
        );
        for data in &cases {
            let packed = compress(data);
            assert_eq!(
                decompress(&packed, data.len()).as_deref(),
                Some(data.as_slice()),
                "{} bytes",
                data.len()
            );
        }
        let zeros = compress(&cases[4]);
        println!("100000 zero bytes -> {} bytes (limit 500)", zeros.len());
        assert!(zeros.len() < 500);
        assert_eq!(decompress(&zeros[..zeros.len() - 1], 100_000), None);
    }
}
