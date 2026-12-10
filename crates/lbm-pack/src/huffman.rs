//! Canonical Huffman codes with a length limit, for alphabets of up to 256 symbols.
//!
//! Codes are written least significant bit first, so the decoder looks a symbol up with
//! the next [`MAX_LEN`] bits of the stream as the index of a table.

use crate::bitio::{BitReader, BitWriter};

/// Longest code in bits.
pub const MAX_LEN: u32 = 11;

/// Code lengths for the symbol counts `freq`: 0 for a symbol that does not occur, at most
/// [`MAX_LEN`] otherwise. A single occurring symbol gets length 1.
pub fn code_lengths(freq: &[u64]) -> Vec<u8> {
    let n = freq.len();
    let mut lengths = vec![0u8; n];
    let used: Vec<usize> = (0..n).filter(|&s| freq[s] > 0).collect();
    match used.len() {
        0 => return lengths,
        1 => {
            lengths[used[0]] = 1;
            return lengths;
        }
        _ => {}
    }
    let mut weight: Vec<u64> = used.iter().map(|&s| freq[s]).collect();
    loop {
        let depth = tree_depths(&weight);
        if depth.iter().all(|&d| u32::from(d) <= MAX_LEN) {
            for (k, &s) in used.iter().enumerate() {
                lengths[s] = depth[k];
            }
            return lengths;
        }
        // Flatten the distribution and try again: rare symbols get shorter codes.
        let total: u64 = weight.iter().sum();
        let floor = (total >> (MAX_LEN - 1)).max(1);
        for w in &mut weight {
            *w = (*w).max(floor).div_ceil(2).max(1);
        }
    }
}

/// Depth of every leaf of the Huffman tree of `weight` (at least two leaves).
fn tree_depths(weight: &[u64]) -> Vec<u8> {
    let n = weight.len();
    // Nodes 0..n are leaves; parents are appended.
    let mut parent = vec![usize::MAX; 2 * n - 1];
    let mut node_weight: Vec<u64> = weight.to_vec();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (weight[i], i));
    // Two queues: sorted leaves and parents in creation order (their weights increase).
    let mut leaf = 0;
    let mut inner = n;
    let mut next = n;
    let pick = |node_weight: &Vec<u64>, leaf: &mut usize, inner: &mut usize, next: usize| {
        let take_leaf =
            *leaf < n && (*inner >= next || node_weight[order[*leaf]] <= node_weight[*inner]);
        if take_leaf {
            *leaf += 1;
            order[*leaf - 1]
        } else {
            *inner += 1;
            *inner - 1
        }
    };
    while next < 2 * n - 1 {
        let a = pick(&node_weight, &mut leaf, &mut inner, next);
        let b = pick(&node_weight, &mut leaf, &mut inner, next);
        parent[a] = next;
        parent[b] = next;
        node_weight.push(node_weight[a] + node_weight[b]);
        next += 1;
    }
    let mut depth = vec![0u32; 2 * n - 1];
    for i in (0..2 * n - 2).rev() {
        depth[i] = depth[parent[i]] + 1;
    }
    depth[..n].iter().map(|&d| d.min(255) as u8).collect()
}

fn reverse_bits(code: u32, len: u32) -> u32 {
    code.reverse_bits() >> (32 - len)
}

/// Canonical codes of the lengths: `(code, length)` per symbol, the code already
/// bit-reversed for a stream that is read least significant bit first.
fn canonical(lengths: &[u8]) -> Option<Vec<(u16, u8)>> {
    let mut count = [0u32; MAX_LEN as usize + 2];
    for &l in lengths {
        if u32::from(l) > MAX_LEN {
            return None;
        }
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut next = [0u32; MAX_LEN as usize + 2];
    let mut code = 0u32;
    for len in 1..=MAX_LEN as usize {
        code = (code + count[len - 1]) << 1;
        next[len] = code;
    }
    // The lengths must not claim more codes than exist.
    let kraft: u64 = (1..=MAX_LEN as usize)
        .map(|l| u64::from(count[l]) << (MAX_LEN as usize - l))
        .sum();
    if kraft > 1 << MAX_LEN {
        return None;
    }
    let mut out = vec![(0u16, 0u8); lengths.len()];
    for (s, &l) in lengths.iter().enumerate() {
        if l > 0 {
            out[s] = (reverse_bits(next[l as usize], u32::from(l)) as u16, l);
            next[l as usize] += 1;
        }
    }
    Some(out)
}

/// Encoder table of one code.
#[derive(Clone, Debug)]
pub struct Encoder {
    codes: Vec<(u16, u8)>,
}

impl Encoder {
    /// Builds the code of the given lengths (from [`code_lengths`]).
    pub fn new(lengths: &[u8]) -> Self {
        Encoder {
            codes: canonical(lengths).expect("lengths from code_lengths are valid"),
        }
    }

    #[inline]
    pub fn put(&self, w: &mut BitWriter, symbol: usize) {
        let (code, len) = self.codes[symbol];
        debug_assert!(len > 0, "symbol {symbol} has no code");
        w.put(u64::from(code), u32::from(len));
    }

    /// Length of the code of `symbol` in bits.
    pub fn len(&self, symbol: usize) -> u32 {
        u32::from(self.codes[symbol].1)
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }
}

/// Decoder table of one code: `MAX_LEN` bits of the stream select `symbol << 4 | length`.
#[derive(Clone, Debug)]
pub struct Decoder {
    table: Vec<u16>,
}

impl Decoder {
    /// Builds the table; `None` when the lengths are not a prefix code.
    pub fn new(lengths: &[u8]) -> Option<Self> {
        let codes = canonical(lengths)?;
        let mut table = vec![0u16; 1 << MAX_LEN];
        for (s, &(code, len)) in codes.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let step = 1usize << len;
            let mut i = code as usize;
            while i < table.len() {
                table[i] = ((s as u16) << 4) | u16::from(len);
                i += step;
            }
        }
        Some(Decoder { table })
    }

    /// Reads one symbol; `None` when the bits are not a code.
    #[inline]
    pub fn get(&self, r: &mut BitReader<'_>) -> Option<usize> {
        let entry = self.table[r.peek(MAX_LEN) as usize];
        let len = u32::from(entry & 15);
        if len == 0 {
            return None;
        }
        r.consume(len);
        Some((entry >> 4) as usize)
    }
}

/// Writes the code lengths of a table: 4 bits each, runs of zeros shortened.
pub fn put_lengths(w: &mut BitWriter, lengths: &[u8]) {
    let mut s = 0;
    while s < lengths.len() {
        if lengths[s] == 0 {
            let mut run = 1;
            while s + run < lengths.len() && lengths[s + run] == 0 && run < 16 {
                run += 1;
            }
            w.put(0, 4);
            w.put(run as u64 - 1, 4);
            s += run;
        } else {
            w.put(u64::from(lengths[s]), 4);
            s += 1;
        }
    }
}

/// Reads the lengths of a table of `n` symbols written by [`put_lengths`].
pub fn get_lengths(r: &mut BitReader<'_>, n: usize) -> Option<Vec<u8>> {
    let mut lengths = Vec::with_capacity(n);
    while lengths.len() < n {
        let l = r.get(4) as u8;
        if l == 0 {
            let run = r.get(4) as usize + 1;
            if lengths.len() + run > n {
                return None;
            }
            lengths.resize(lengths.len() + run, 0);
        } else {
            lengths.push(l);
        }
    }
    Some(lengths)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(freq: &[u64]) {
        let lengths = code_lengths(freq);
        for (s, &f) in freq.iter().enumerate() {
            assert_eq!(f > 0, lengths[s] > 0);
            assert!(u32::from(lengths[s]) <= MAX_LEN);
        }
        let enc = Encoder::new(&lengths);
        let mut w = BitWriter::new(Vec::new());
        put_lengths(&mut w, &lengths);
        let mut symbols = Vec::new();
        let mut state = 7u64;
        let total: u64 = freq.iter().sum();
        for _ in 0..2000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut t = (state >> 33) % total;
            let s = freq
                .iter()
                .position(|&f| {
                    if t < f {
                        true
                    } else {
                        t -= f;
                        false
                    }
                })
                .unwrap();
            enc.put(&mut w, s);
            symbols.push(s);
        }
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        let read = get_lengths(&mut r, freq.len()).unwrap();
        assert_eq!(read, lengths);
        let dec = Decoder::new(&read).unwrap();
        for s in symbols {
            assert_eq!(dec.get(&mut r), Some(s));
        }
        assert!(!r.overrun());
    }

    #[test]
    fn codes_round_trip() {
        round_trip(&[5, 0, 0, 3, 1, 0, 9, 9, 1000]);
        round_trip(&[1, 1]);
        round_trip(&[0, 0, 7, 0]);
        // Fibonacci weights force the length limit.
        let mut fib = vec![1u64, 1];
        for i in 2..40 {
            let v = fib[i - 1] + fib[i - 2];
            fib.push(v);
        }
        round_trip(&fib);
        let flat = vec![3u64; 129];
        round_trip(&flat);
    }

    #[test]
    fn code_is_close_to_the_entropy() {
        let freq: Vec<u64> = (0..65)
            .map(|i| 1 + 100_000 / (1 + (i as i64 - 30).unsigned_abs().pow(3)))
            .collect();
        let lengths = code_lengths(&freq);
        let total: u64 = freq.iter().sum();
        let entropy: f64 = freq
            .iter()
            .map(|&f| -(f as f64) * (f as f64 / total as f64).log2())
            .sum::<f64>()
            / total as f64;
        let mean: f64 = freq
            .iter()
            .zip(&lengths)
            .map(|(&f, &l)| f as f64 * f64::from(l))
            .sum::<f64>()
            / total as f64;
        println!("entropy {entropy:.4} bits, mean code length {mean:.4} bits (limit: within 0.1)");
        assert!(mean >= entropy && mean < entropy + 0.1);
    }

    #[test]
    fn invalid_lengths_are_refused() {
        assert!(Decoder::new(&[1, 1, 1]).is_none());
        assert!(Decoder::new(&[12]).is_none());
    }
}
