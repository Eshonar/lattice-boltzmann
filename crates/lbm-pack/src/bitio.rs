//! Bit streams, least significant bit first, and variable-length integers.

/// Appends bit fields to a byte vector.
#[derive(Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    /// Bits held in `acc`, at most 7 between calls.
    n: u32,
}

impl BitWriter {
    /// A writer that appends to `buf`.
    pub fn new(buf: Vec<u8>) -> Self {
        BitWriter { buf, acc: 0, n: 0 }
    }

    /// Appends the low `bits` bits of `v`, `bits <= 56`. Higher bits of `v` must be zero.
    #[inline]
    pub fn put(&mut self, v: u64, bits: u32) {
        debug_assert!(bits <= 56 && (bits == 64 || v >> bits == 0));
        self.acc |= v << self.n;
        self.n += bits;
        let bytes = (self.n / 8) as usize;
        let len = self.buf.len();
        self.buf.extend_from_slice(&self.acc.to_le_bytes());
        self.buf.truncate(len + bytes);
        // `bytes` can be 8 only when n was 7 and bits 57 or more, which the limit excludes.
        self.acc >>= bytes * 8;
        self.n -= bytes as u32 * 8;
    }

    /// Appends the low `bits` bits of `v`, `bits <= 64`.
    #[inline]
    pub fn put_wide(&mut self, v: u64, bits: u32) {
        if bits <= 56 {
            self.put(v, bits);
        } else {
            self.put(v & 0xffff_ffff, 32);
            self.put(v >> 32, bits - 32);
        }
    }

    /// Pads the last byte with zero bits and returns the bytes.
    pub fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.buf.push(self.acc as u8);
        }
        self.buf
    }
}

/// Reads bit fields. Reading beyond the end yields zero bits and sets [`BitReader::overrun`].
#[derive(Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
    overrun: bool,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            acc: 0,
            n: 0,
            overrun: false,
        }
    }

    /// Makes at least 56 bits available.
    #[inline]
    fn refill(&mut self) {
        if self.pos + 8 <= self.data.len() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&self.data[self.pos..self.pos + 8]);
            self.acc |= u64::from_le_bytes(b) << self.n;
            let take = (63 - self.n) / 8;
            self.pos += take as usize;
            self.n += take * 8;
        } else {
            while self.n <= 56 {
                let byte = if self.pos < self.data.len() {
                    self.data[self.pos]
                } else {
                    if self.pos >= self.data.len() + 8 {
                        self.overrun = true;
                    }
                    0
                };
                self.pos += 1;
                self.acc |= u64::from(byte) << self.n;
                self.n += 8;
            }
        }
    }

    /// The next `bits` bits without consuming them, `bits <= 56`.
    #[inline]
    pub fn peek(&mut self, bits: u32) -> u64 {
        if self.n < bits {
            self.refill();
        }
        self.acc & ((1u64 << bits) - 1)
    }

    /// Drops `bits` bits that a preceding [`BitReader::peek`] made available.
    #[inline]
    pub fn consume(&mut self, bits: u32) {
        debug_assert!(bits <= self.n);
        self.acc >>= bits;
        self.n -= bits;
    }

    /// Reads `bits` bits, `bits <= 56`.
    #[inline]
    pub fn get(&mut self, bits: u32) -> u64 {
        let v = self.peek(bits);
        self.consume(bits);
        v
    }

    /// Reads `bits` bits, `bits <= 64`.
    #[inline]
    pub fn get_wide(&mut self, bits: u32) -> u64 {
        if bits <= 56 {
            self.get(bits)
        } else {
            let lo = self.get(32);
            lo | (self.get(bits - 32) << 32)
        }
    }

    /// True when more bits were read than the data holds.
    pub fn overrun(&self) -> bool {
        // Bytes consumed beyond the end, not counting those still buffered.
        self.overrun || self.pos.saturating_sub((self.n / 8) as usize) > self.data.len()
    }
}

/// Appends `v` in 7-bit groups, low group first.
pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Reads a variable-length integer at `*pos` and advances it.
pub fn get_varint(data: &[u8], pos: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let byte = *data.get(*pos)?;
        *pos += 1;
        if shift >= 64 {
            return None;
        }
        v |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
    }
}

/// Maps a signed value to an unsigned one with small magnitudes first: 0, -1, 1, -2, ...
#[inline]
pub fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Inverse of [`zigzag`].
#[inline]
pub fn unzigzag(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

/// Number of bits up to and including the highest set bit; 0 for 0.
#[inline]
pub fn bit_length(v: u64) -> u32 {
    64 - v.leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_of_every_width_round_trip() {
        let mut w = BitWriter::new(Vec::new());
        let mut expect = Vec::new();
        let mut state = 0x1234_5678_9abc_def0u64;
        for i in 0..5000u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = i % 65;
            let v = if bits == 64 {
                state
            } else {
                state & ((1u64 << bits) - 1)
            };
            w.put_wide(v, bits);
            expect.push((v, bits));
        }
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        for (v, bits) in expect {
            assert_eq!(r.get_wide(bits), v, "width {bits}");
        }
        assert!(!r.overrun());
    }

    #[test]
    fn reading_past_the_end_is_reported() {
        let bytes = [0xffu8; 3];
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.get(24), 0xff_ffff);
        assert!(!r.overrun());
        for _ in 0..40 {
            r.get(32);
        }
        assert!(r.overrun());
    }

    #[test]
    fn varint_and_zigzag_round_trip() {
        let mut out = Vec::new();
        let values = [0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX];
        for v in values {
            put_varint(&mut out, v);
        }
        let mut pos = 0;
        for v in values {
            assert_eq!(get_varint(&out, &mut pos), Some(v));
        }
        assert_eq!(get_varint(&out, &mut pos), None);
        for v in [0i64, 1, -1, 2, -2, i64::MAX, i64::MIN] {
            assert_eq!(unzigzag(zigzag(v)), v);
        }
        assert_eq!(zigzag(-1), 1);
        assert_eq!(bit_length(0), 0);
        assert_eq!(bit_length(u64::MAX), 64);
    }
}
