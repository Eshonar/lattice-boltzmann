//! Topology bytes for checkpoints.
//!
//! Layout (little endian), format version 2:
//!
//! | bytes | content |
//! | --- | --- |
//! | 8 | magic `LBMMESH\0` |
//! | 4 | format version |
//! | 12 | level-0 box `n0` (3 x u32) |
//! | 4 | periodic flags (3 x u8) and one zero byte |
//! | 4 | number of levels `L` |
//! | 16 L | per level: real, ghost, covered patch counts, number of absent positions (u32 each) |
//! | 8 P | Morton code of every patch in index order |
//! | 8 A | Morton code of every absent position, level by level |
//! | 8 | FNV-1a 64 of all preceding bytes |
//!
//! Version 1 has no absent positions: 12 bytes per level and no second list. It is still
//! read.
//!
//! The patch list is stored in full although the real patches and the absent positions
//! determine the rest. The reader regenerates the ghost and covered layers and refuses the
//! file when the result differs from the stored list, because the field buffers of the
//! checkpoint are indexed by it.

use crate::error::MeshError;
use crate::key::Domain;
use crate::topology::Topology;

const MAGIC: [u8; 8] = *b"LBMMESH\0";

/// Format version written by [`Topology::to_bytes`]. [`Topology::from_bytes`] also reads the
/// versions down to 1.
pub const FORMAT_VERSION: u32 = 2;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], MeshError> {
        if self.bytes.len() - self.at < n {
            return Err(MeshError::Format(format!(
                "truncated: {} bytes needed at offset {}, {} left",
                n,
                self.at,
                self.bytes.len() - self.at
            )));
        }
        let s = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, MeshError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

impl Topology {
    /// Serialises the topology for a checkpoint.
    pub fn to_bytes(&self) -> Vec<u8> {
        let nl = self.num_levels();
        let n_holes: usize = self.holes.iter().map(|h| h.len()).sum();
        let mut out = Vec::with_capacity(32 + 16 * nl + 8 * (self.num_patches() + n_holes) + 8);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        for n in self.domain.n0 {
            out.extend_from_slice(&n.to_le_bytes());
        }
        for p in self.domain.periodic {
            out.push(p as u8);
        }
        out.push(0);
        out.extend_from_slice(&(nl as u32).to_le_bytes());
        for (l, r) in self.ranges.iter().enumerate() {
            for k in 0..3 {
                out.extend_from_slice(&(r[k + 1] - r[k]).to_le_bytes());
            }
            out.extend_from_slice(&(self.hole_codes(l).len() as u32).to_le_bytes());
        }
        for m in self.morton.iter().chain(self.holes.iter().flatten()) {
            out.extend_from_slice(&m.to_le_bytes());
        }
        let sum = fnv1a(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    /// Restores a topology written by [`Topology::to_bytes`]. Patch indices are identical to
    /// those of the topology that was saved.
    pub fn from_bytes(bytes: &[u8]) -> Result<Topology, MeshError> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(8)? != MAGIC {
            return Err(MeshError::Format("not a topology (bad magic)".into()));
        }
        let version = r.u32()?;
        if version == 0 || version > FORMAT_VERSION {
            return Err(MeshError::Version {
                found: version,
                supported: FORMAT_VERSION,
            });
        }
        // The magic and the version were read, so at least 12 bytes exist.
        let body = &bytes[..bytes.len() - 8];
        let tail = &bytes[bytes.len() - 8..];
        let stored = u64::from_le_bytes([
            tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
        ]);
        let n0 = [r.u32()?, r.u32()?, r.u32()?];
        let flags = r.take(4)?;
        if flags[..3].iter().any(|&f| f > 1) || flags[3] != 0 {
            return Err(MeshError::Format("bad periodic flags".into()));
        }
        let periodic = [flags[0] == 1, flags[1] == 1, flags[2] == 1];
        let nl = r.u32()? as usize;
        if nl == 0 || nl > 64 {
            return Err(MeshError::Format(format!("bad level count {nl}")));
        }
        let mut counts = Vec::with_capacity(nl);
        let mut n_absent = Vec::with_capacity(nl);
        let mut total = 0u64;
        let mut total_absent = 0u64;
        for _ in 0..nl {
            let c = [r.u32()?, r.u32()?, r.u32()?];
            total += c.iter().map(|&v| v as u64).sum::<u64>();
            counts.push(c);
            let a = if version >= 2 { r.u32()? } else { 0 };
            total_absent += a as u64;
            n_absent.push(a as usize);
        }
        let expect_len = r.at as u64 + 8 * (total + total_absent) + 8;
        if bytes.len() as u64 != expect_len {
            return Err(MeshError::Format(format!(
                "length {} does not match the header ({} expected)",
                bytes.len(),
                expect_len
            )));
        }
        if fnv1a(body) != stored {
            return Err(MeshError::Format("checksum mismatch".into()));
        }
        let mut codes = |n: usize| -> Result<Vec<u64>, MeshError> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let s = r.take(8)?;
                out.push(u64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]));
            }
            Ok(out)
        };
        let morton = codes(total as usize)?;
        let mut holes = Vec::with_capacity(nl);
        for &n in &n_absent {
            holes.push(codes(n)?);
        }
        while holes.last().is_some_and(|h| h.is_empty()) {
            holes.pop();
        }

        let domain = Domain::new(n0, periodic)
            .map_err(|e| MeshError::Format(format!("stored box is invalid: {e}")))?;
        let mut leaves: Vec<Vec<u64>> = Vec::with_capacity(nl);
        let mut ranges: Vec<[u32; 4]> = Vec::with_capacity(nl);
        let mut at = 0u32;
        for c in &counts {
            let r = [at, at + c[0], at + c[0] + c[1], at + c[0] + c[1] + c[2]];
            leaves.push(morton[r[0] as usize..r[1] as usize].to_vec());
            ranges.push(r);
            at = r[3];
        }
        let topo = Topology::from_sorted(domain, &leaves, &holes)
            .map_err(|e| MeshError::Format(format!("stored leaves are not a valid mesh: {e}")))?;
        if topo.ranges != ranges || topo.morton != morton {
            return Err(MeshError::Format(
                "stored ghost or covered patches differ from the layers this build generates"
                    .into(),
            ));
        }
        Ok(topo)
    }
}
