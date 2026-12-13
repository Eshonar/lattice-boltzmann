//! The row sections of a pool checkpoint (`amr_pool.md` 14.54), raw or compressed (C-D85):
//! the distributions through the predictive coder of `lbm-pack`
//! (`docs/reports/compression.md`) with the neighbours of every patch on its level, A, E and
//! r through its zlib stage on byte-grouped words. A compressed section `<name>.pack` holds
//! the packed stream of `lbm-pack` (whose blocks carry their own checksums) as bytes.

use std::collections::HashMap;

use lbm_core::{PATCH_CELLS, Q};
use lbm_io::checkpoint::{SectionReader, SectionWriter};
use lbm_io::{CheckpointReader, CheckpointWriter, Dtype};
use lbm_mesh::{morton_decode, morton_encode};
use lbm_pack::{Group, Kind, Method, Neighbours, Options, PATCH_VALUES, PackError, Reader, Writer};

use crate::error::SimError;

/// Patches of a block of the distributions; 64 patches are 0.88 MB, the size the study
/// recommends (`docs/reports/compression.md` 1, 3.3).
const F_BLOCK: usize = 64;

/// The words of A, E or r are coded in units of the size of a patch of distributions
/// ([`PATCH_VALUES`] words, 13,824 bytes), this many to a block.
const WORD_BLOCK: usize = 64;

/// Bytes of one unit of words.
const UNIT_BYTES: usize = PATCH_VALUES * 8;

/// Units handed to the coder at once: blocks for every thread.
const WORD_RUN: usize = WORD_BLOCK * 64;

// The coder's patch is the pool's patch.
const _: () = assert!(PATCH_VALUES == Q * PATCH_CELLS);

/// The name of the compressed form of section `name`.
pub(super) fn packed_name(name: &str) -> String {
    format!("{name}.pack")
}

fn pack_error(name: &str, e: PackError) -> SimError {
    SimError::Invalid(format!("checkpoint section `{name}`: {e}"))
}

/// The options of the distributions: differences of order up to 4 across the patches of a
/// block chosen per block, the correction across directions, then the length coder.
fn f_options() -> Options {
    Options::new(Method::adaptive(4), F_BLOCK)
}

/// The options of A, E and r: zlib level 1 on the bytes of the words grouped by place.
fn word_options() -> Options {
    Options::new(Method::deflate(1, Group::Bytes), WORD_BLOCK)
}

/// The neighbour rows the coder reads (`docs/spec/layout.md`): for every stored patch the
/// stored patches of its level at -x, -y and -z, numbered in the order of the file, -1 where
/// there is none (the coder reads no other entry).
pub(super) struct BackNeighbours {
    at: HashMap<(u8, u64), u32>,
    level: Vec<u8>,
    key: Vec<u64>,
}

impl BackNeighbours {
    /// From the level and Morton key of every stored patch, in the order of the file.
    pub(super) fn new(level: Vec<u8>, key: Vec<u64>) -> Self {
        let at = level
            .iter()
            .zip(&key)
            .enumerate()
            .map(|(i, (&l, &k))| ((l, k), i as u32))
            .collect();
        BackNeighbours { at, level, key }
    }

    /// The rows of the stored patches `first..first + n`.
    fn rows(&self, first: usize, n: usize) -> Vec<i32> {
        // the slots of the offsets (-1, 0, 0), (0, -1, 0) and (0, 0, -1):
        // (dx + 1) + 3 (dy + 1) + 9 (dz + 1)
        const SLOT: [usize; 3] = [12, 10, 4];
        let mut rows = vec![-1i32; n * 27];
        for (j, row) in rows.as_chunks_mut::<27>().0.iter_mut().enumerate() {
            let p = first + j;
            let c = morton_decode(self.key[p]);
            for (axis, &slot) in SLOT.iter().enumerate() {
                if c[axis] == 0 {
                    continue;
                }
                let mut b = c;
                b[axis] -= 1;
                if let Some(&i) = self.at.get(&(self.level[p], morton_encode(b))) {
                    row[slot] = i as i32;
                }
            }
        }
        rows
    }
}

// ------------------------------------------------------------------ the distributions

/// Where the distributions of the stored patches go, a run of whole patches at a time.
pub(super) enum FSink<'a> {
    Raw(SectionWriter<'a>),
    Packed {
        coder: Writer<SectionWriter<'a>>,
        nbr: BackNeighbours,
        done: usize,
    },
}

impl<'a> FSink<'a> {
    /// Section `name` of `patches` patches, or its compressed form with the neighbours of
    /// `packed`, coded as fixed-point numbers (its flag) or as fp64.
    pub(super) fn open(
        writer: &'a mut CheckpointWriter,
        name: &str,
        patches: usize,
        packed: Option<(BackNeighbours, bool)>,
    ) -> Result<Self, SimError> {
        Ok(match packed {
            None => FSink::Raw(writer.begin(name, Dtype::U64, (patches * PATCH_VALUES) as u64)?),
            Some((nbr, int)) => {
                let name = packed_name(name);
                let section = writer.begin_stream(&name, Dtype::U8)?;
                let kind = if int { Kind::Fixed } else { Kind::Fp64 };
                let coder =
                    Writer::new(section, kind, f_options()).map_err(|e| pack_error(&name, e))?;
                FSink::Packed {
                    coder,
                    nbr,
                    done: 0,
                }
            }
        })
    }

    /// The next stored patches: [`PATCH_VALUES`] slots for each.
    pub(super) fn write(&mut self, f: &[u64]) -> Result<(), SimError> {
        match self {
            FSink::Raw(s) => Ok(s.write(f)?),
            FSink::Packed { coder, nbr, done } => {
                let n = f.len() / PATCH_VALUES;
                let rows = nbr.rows(*done, n);
                coder
                    .write(
                        f,
                        Some(Neighbours {
                            rows: &rows,
                            first: *done,
                        }),
                    )
                    .map_err(|e| pack_error("pool/f.pack", e))?;
                *done += n;
                Ok(())
            }
        }
    }

    pub(super) fn finish(self) -> Result<(), SimError> {
        match self {
            FSink::Raw(s) => Ok(s.finish()?),
            FSink::Packed { coder, .. } => {
                let section = coder.finish().map_err(|e| pack_error("pool/f.pack", e))?;
                Ok(section.finish()?)
            }
        }
    }
}

/// The distributions of the stored patches read back, any number of whole patches at a
/// time.
pub(super) enum FSource<'a> {
    Raw(SectionReader<'a>),
    Packed {
        coder: Reader<SectionReader<'a>>,
        /// A block that did not fit the last destination, and how much of it was handed out.
        carry: Vec<u64>,
        taken: usize,
    },
}

impl<'a> FSource<'a> {
    /// Section `name` of `patches` patches, or its compressed form when the file has that.
    pub(super) fn open(
        reader: &'a mut CheckpointReader,
        name: &str,
        patches: usize,
    ) -> Result<Self, SimError> {
        let packed = packed_name(name);
        if reader.has_section(&packed) {
            let section = reader.stream(&packed)?;
            let coder = Reader::new(section).map_err(|e| pack_error(&packed, e))?;
            return Ok(FSource::Packed {
                coder,
                carry: Vec::new(),
                taken: 0,
            });
        }
        let count = reader.section(name)?.count;
        if count != (patches * PATCH_VALUES) as u64 {
            return Err(SimError::Invalid(format!(
                "checkpoint section `{name}` holds {count} values, not those of {patches} patches"
            )));
        }
        Ok(FSource::Raw(reader.stream(name)?))
    }

    /// Fills `f` (whole patches) with the next stored patches.
    pub(super) fn fill(&mut self, f: &mut [u64]) -> Result<(), SimError> {
        let (coder, carry, taken) = match self {
            FSource::Raw(s) => return Ok(s.read(f)?),
            FSource::Packed {
                coder,
                carry,
                taken,
            } => (coder, carry, taken),
        };
        let from_carry = (carry.len() - *taken).min(f.len());
        f[..from_carry].copy_from_slice(&carry[*taken..*taken + from_carry]);
        *taken += from_carry;
        let mut pos = from_carry;
        while pos < f.len() {
            let room = &mut f[pos..];
            let filled = if room.len() >= coder.block_patches() * PATCH_VALUES {
                coder.read(room).map_err(|e| pack_error("pool/f.pack", e))? * PATCH_VALUES
            } else {
                // the next block may be larger than the room: through the carry
                carry.resize(coder.block_patches() * PATCH_VALUES, 0);
                let got = coder
                    .read(carry)
                    .map_err(|e| pack_error("pool/f.pack", e))?;
                carry.truncate(got * PATCH_VALUES);
                let n = carry.len().min(room.len());
                room[..n].copy_from_slice(&carry[..n]);
                *taken = n;
                n
            };
            if filled == 0 {
                return Err(SimError::Invalid(
                    "checkpoint section `pool/f.pack` ends before the file's patches".into(),
                ));
            }
            pos += filled;
        }
        Ok(())
    }

    /// Checks that the section ends with the file's patches.
    pub(super) fn finish(self) -> Result<(), SimError> {
        match self {
            FSource::Raw(s) => Ok(s.finish()?),
            FSource::Packed {
                mut coder,
                carry,
                taken,
            } => {
                let mut rest = vec![0u64; coder.block_patches() * PATCH_VALUES];
                let more = coder
                    .read(&mut rest)
                    .map_err(|e| pack_error("pool/f.pack", e))?;
                if taken < carry.len() || more != 0 {
                    return Err(SimError::Invalid(
                        "checkpoint section `pool/f.pack` holds more patches than the file lists"
                            .into(),
                    ));
                }
                Ok(coder.into_inner().finish()?)
            }
        }
    }
}

// ------------------------------------------------------------------ A, E and r

/// Where the bytes of A, E or r of the stored patches go.
pub(super) enum WordSink<'a> {
    Raw(SectionWriter<'a>),
    /// Whole units go to the coder; the last unit is padded with zeros (the reader knows the
    /// length from the patch list).
    Packed {
        name: String,
        coder: Writer<SectionWriter<'a>>,
        pending: Vec<u8>,
    },
}

impl<'a> WordSink<'a> {
    /// Section `name` of `count` elements of `dtype`, or its compressed form.
    pub(super) fn open(
        writer: &'a mut CheckpointWriter,
        name: &str,
        dtype: Dtype,
        count: u64,
        packed: bool,
    ) -> Result<Self, SimError> {
        if !packed {
            return Ok(WordSink::Raw(writer.begin(name, dtype, count)?));
        }
        let name = packed_name(name);
        let section = writer.begin_stream(&name, Dtype::U8)?;
        let coder =
            Writer::new(section, Kind::Fixed, word_options()).map_err(|e| pack_error(&name, e))?;
        Ok(WordSink::Packed {
            name,
            coder,
            pending: Vec::new(),
        })
    }

    pub(super) fn write(&mut self, bytes: &[u8]) -> Result<(), SimError> {
        match self {
            WordSink::Raw(s) => Ok(s.write_bytes(bytes)?),
            WordSink::Packed {
                name,
                coder,
                pending,
            } => {
                pending.extend_from_slice(bytes);
                if pending.len() >= WORD_RUN * UNIT_BYTES {
                    let whole = pending.len() / UNIT_BYTES * UNIT_BYTES;
                    code_units(name, coder, pending, whole)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn finish(self) -> Result<(), SimError> {
        match self {
            WordSink::Raw(s) => Ok(s.finish()?),
            WordSink::Packed {
                name,
                mut coder,
                mut pending,
            } => {
                if !pending.is_empty() {
                    let padded = pending.len().div_ceil(UNIT_BYTES) * UNIT_BYTES;
                    pending.resize(padded, 0);
                    code_units(&name, &mut coder, &mut pending, padded)?;
                }
                let section = coder.finish().map_err(|e| pack_error(&name, e))?;
                Ok(section.finish()?)
            }
        }
    }
}

/// Codes the first `bytes` bytes of `pending` (whole units) and drops them.
fn code_units(
    name: &str,
    coder: &mut Writer<SectionWriter<'_>>,
    pending: &mut Vec<u8>,
    bytes: usize,
) -> Result<(), SimError> {
    let words: Vec<u64> = pending[..bytes]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| u64::from_le_bytes(b))
        .collect();
    coder.write(&words, None).map_err(|e| pack_error(name, e))?;
    pending.drain(..bytes);
    Ok(())
}

/// The bytes of A, E or r of the stored patches read back.
pub(super) enum WordSource<'a> {
    Raw(SectionReader<'a>),
    Packed {
        name: String,
        coder: Reader<SectionReader<'a>>,
        units: Vec<u64>,
        /// Bytes of `units` already handed out.
        taken: usize,
    },
}

impl<'a> WordSource<'a> {
    /// Section `name` of `count` elements of `dtype`, or its compressed form when the file
    /// has that.
    pub(super) fn open(
        reader: &'a mut CheckpointReader,
        name: &str,
        dtype: Dtype,
        count: u64,
    ) -> Result<Self, SimError> {
        let packed = packed_name(name);
        if reader.has_section(&packed) {
            let section = reader.stream(&packed)?;
            let coder = Reader::new(section).map_err(|e| pack_error(&packed, e))?;
            return Ok(WordSource::Packed {
                name: packed,
                coder,
                units: Vec::new(),
                taken: 0,
            });
        }
        let info = reader.section(name)?;
        if info.dtype != dtype || info.count != count {
            return Err(SimError::Invalid(format!(
                "checkpoint section `{name}` holds {} values of {:?}, the file's patches {count} of {dtype:?}",
                info.count, info.dtype
            )));
        }
        Ok(WordSource::Raw(reader.stream(name)?))
    }

    /// Fills `out` with the next bytes.
    pub(super) fn fill(&mut self, out: &mut [u8]) -> Result<(), SimError> {
        let (name, coder, units, taken) = match self {
            WordSource::Raw(s) => return Ok(s.read_chunk(out)?),
            WordSource::Packed {
                name,
                coder,
                units,
                taken,
            } => (name, coder, units, taken),
        };
        let mut pos = 0;
        while pos < out.len() {
            let have: &[u8] = bytemuck::cast_slice(units);
            if *taken == have.len() {
                units.resize(WORD_RUN * PATCH_VALUES, 0);
                let got = coder.read(units).map_err(|e| pack_error(name, e))?;
                units.truncate(got * PATCH_VALUES);
                *taken = 0;
                if got == 0 {
                    return Err(SimError::Invalid(format!(
                        "checkpoint section `{name}` ends before the file's patches"
                    )));
                }
                continue;
            }
            let n = (have.len() - *taken).min(out.len() - pos);
            out[pos..pos + n].copy_from_slice(&have[*taken..*taken + n]);
            *taken += n;
            pos += n;
        }
        Ok(())
    }

    /// Checks that only the zeros of the padding are left.
    pub(super) fn finish(self) -> Result<(), SimError> {
        match self {
            WordSource::Raw(s) => Ok(s.finish()?),
            WordSource::Packed {
                name,
                mut coder,
                units,
                taken,
            } => {
                let have: &[u8] = bytemuck::cast_slice(&units);
                let padding =
                    have.len() - taken < UNIT_BYTES && have[taken..].iter().all(|&b| b == 0);
                let mut rest = vec![0u64; coder.block_patches() * PATCH_VALUES];
                let more = coder.read(&mut rest).map_err(|e| pack_error(&name, e))?;
                if !padding || more != 0 {
                    return Err(SimError::Invalid(format!(
                        "checkpoint section `{name}` holds more than the file's patches"
                    )));
                }
                Ok(coder.into_inner().finish()?)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u64, n: usize) -> Vec<u64> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            })
            .collect()
    }

    /// Patches on two levels in a row: smooth values with some noise, so that both the
    /// prediction and the fall-back paths of the coder run.
    fn patches(n: usize) -> (Vec<u8>, Vec<u64>, Vec<u64>) {
        let level: Vec<u8> = (0..n).map(|p| u8::from(p >= n / 2)).collect();
        let key: Vec<u64> = (0..n).map(|p| (p % (n / 2)) as u64).collect();
        let jitter = noise(7, n * PATCH_VALUES);
        let f = (0..n * PATCH_VALUES)
            .map(|i| {
                (1u64 << 58)
                    .wrapping_add((i as u64 % 977) << 30)
                    .wrapping_add(jitter[i] >> 40)
            })
            .collect();
        (level, key, f)
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("lbm_pool_pack_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch directory");
        dir
    }

    #[test]
    fn neighbour_rows_name_the_stored_patches_behind() {
        // keys 0..8 of level 0: the cube 2x2x2; patch 7 (1, 1, 1) has 6, 5 and 3 behind it
        let nbr = BackNeighbours::new(vec![0; 8], (0..8).collect());
        let rows = nbr.rows(7, 1);
        assert_eq!((rows[12], rows[10], rows[4]), (6, 5, 3));
        assert_eq!(rows.iter().filter(|&&r| r >= 0).count(), 3);
        // without patch 5 (a ghost, not stored) its place is empty
        let nbr = BackNeighbours::new(vec![0; 7], vec![0, 1, 2, 3, 4, 6, 7]);
        let rows = nbr.rows(6, 1);
        assert_eq!((rows[12], rows[10], rows[4]), (5, -1, 3));
    }

    /// Writes the rows through the sinks into a checkpoint, reads them back through the
    /// sources in pieces of other sizes than the coder's blocks, and returns the bytes of
    /// the file.
    fn round_trip(packed: bool, int: bool, n: usize, pieces: &[usize]) -> u64 {
        let dir = scratch(&format!("rt_{packed}_{int}_{}", pieces[0]));
        let path = dir.join("t.chk");
        let (level, key, f) = patches(n);
        let a: Vec<f64> = (0..n * PATCH_CELLS)
            .map(|i| 1.0 + (i % 64) as f64 * 1e-3)
            .collect();
        let r: Vec<u32> = noise(3, n * PATCH_CELLS)
            .iter()
            .map(|&v| (v >> 40) as u32 & 0xff)
            .collect();
        let mut w = CheckpointWriter::create(&path, 1, 0.0, serde_json::json!({})).unwrap();
        {
            let nbr = packed.then(|| (BackNeighbours::new(level.clone(), key.clone()), int));
            let mut s = FSink::open(&mut w, "pool/f", n, nbr).unwrap();
            for part in f.chunks(pieces[0] * PATCH_VALUES) {
                s.write(part).unwrap();
            }
            s.finish().unwrap();
        }
        for (name, dtype, bytes) in [
            ("pool/a", Dtype::F64, bytemuck::cast_slice::<f64, u8>(&a)),
            ("pool/r", Dtype::U32, bytemuck::cast_slice::<u32, u8>(&r)),
        ] {
            let mut s =
                WordSink::open(&mut w, name, dtype, (n * PATCH_CELLS) as u64, packed).unwrap();
            for part in bytes.chunks(999) {
                s.write(part).unwrap();
            }
            s.finish().unwrap();
        }
        let bytes = w.finish().unwrap().bytes;
        let mut rd = CheckpointReader::open(&path).unwrap();
        assert_eq!(rd.has_section("pool/f.pack"), packed);
        let mut back = vec![0u64; f.len()];
        {
            let mut s = FSource::open(&mut rd, "pool/f", n).unwrap();
            let mut at = 0;
            for &p in pieces.iter().cycle() {
                if at == back.len() {
                    break;
                }
                let end = (at + p * PATCH_VALUES).min(back.len());
                s.fill(&mut back[at..end]).unwrap();
                at = end;
            }
            s.finish().unwrap();
        }
        assert!(back == f);
        let mut a_back = vec![0f64; a.len()];
        let mut s = WordSource::open(&mut rd, "pool/a", Dtype::F64, a.len() as u64).unwrap();
        for part in bytemuck::cast_slice_mut::<f64, u8>(&mut a_back).chunks_mut(5000) {
            s.fill(part).unwrap();
        }
        s.finish().unwrap();
        assert!(
            a_back
                .iter()
                .zip(&a)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        let mut r_back = vec![0u32; r.len()];
        let mut s = WordSource::open(&mut rd, "pool/r", Dtype::U32, r.len() as u64).unwrap();
        s.fill(bytemuck::cast_slice_mut(&mut r_back)).unwrap();
        s.finish().unwrap();
        assert_eq!(r_back, r);
        drop(rd);
        let _ = std::fs::remove_dir_all(&dir);
        bytes
    }

    #[test]
    fn rows_come_back_bit_for_bit_raw_and_packed() {
        // pieces smaller than a block, across blocks, and ragged ends
        for pieces in [&[1usize][..], &[63, 2, 100], &[300]] {
            let raw = round_trip(false, true, 150, pieces);
            let packed = round_trip(true, true, 150, pieces);
            assert!(packed < raw, "{packed} >= {raw}");
            round_trip(true, false, 150, pieces);
        }
    }

    #[test]
    fn a_short_or_long_packed_section_is_refused() {
        let dir = scratch("len");
        let path = dir.join("t.chk");
        let (level, key, f) = patches(10);
        let mut w = CheckpointWriter::create(&path, 1, 0.0, serde_json::json!({})).unwrap();
        let mut s = FSink::open(
            &mut w,
            "pool/f",
            10,
            Some((BackNeighbours::new(level, key), true)),
        )
        .unwrap();
        s.write(&f).unwrap();
        s.finish().unwrap();
        w.finish().unwrap();
        let mut rd = CheckpointReader::open(&path).unwrap();
        // a patch list of 11 patches
        let mut s = FSource::open(&mut rd, "pool/f", 11).unwrap();
        assert!(s.fill(&mut vec![0u64; 11 * PATCH_VALUES]).is_err());
        drop(s);
        // or of 9
        let mut s = FSource::open(&mut rd, "pool/f", 9).unwrap();
        s.fill(&mut vec![0u64; 9 * PATCH_VALUES]).unwrap();
        assert!(s.finish().is_err());
        drop(rd);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
