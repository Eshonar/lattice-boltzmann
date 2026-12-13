//! A distribution buffer as a stream of independent blocks of patches.
//!
//! The stream is written front to back without seeking and without knowing its length in
//! advance, a run of patches at a time, so the writer never holds more than the blocks it
//! is working on. Every integer is little endian.
//!
//! ```text
//! stream:  header, block frames, end frame
//!
//! header        8  magic "LBMPACK1"
//!               1  number format: 0 fp64, 1 fixed point
//!               3  reserved, 0
//!               4  largest number of patches in a block (u32)
//!
//! block frame   4  payload length in bytes (u32), not 0xFFFFFFFF
//!               4  CRC-32 of the payload
//!               4  patches in the block (u32)
//!               4  CRC-32 of the 12 bytes before
//!                  payload
//!
//! end frame     4  0xFFFFFFFF
//!               4  number of blocks (u32)
//!               8  patches in the stream (u64)
//! ```
//!
//! A block holds a run of consecutive patches and carries everything needed to decode it:
//! the method, which of its patches are neighbours, and which cells hold data. A damaged
//! payload leaves the other blocks readable.
//!
//! ```text
//! payload:  u8 flags   bit 0 transform, bit 1 correction across directions,
//!                      bit 2 neighbour table present, bits 4..6 stage
//!           u8 stage parameter (zlib level * 4 + grouping), 0 otherwise
//!           with a transform:
//!             u8 order x, u8 order y, u8 order z
//!             neighbour table: 3 variable-length integers per patch (0 none, else distance back)
//!             cell masks: per patch one byte 0 (no data), 1 (all cells), 2 (8 mask bytes follow)
//!           output of the stage
//! ```

use std::io::{Read, Write};

use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};
use rayon::prelude::*;
use thiserror::Error;

use crate::bitio::{get_varint, put_varint};
use crate::entropy;
use crate::predict::{self, Kind, Layout, MAX_ORDER, NONE, PATCH_VALUES, Predictor};
use crate::shuffle::{self, Group};

/// First eight bytes of a packed stream.
pub const MAGIC: [u8; 8] = *b"LBMPACK1";
const HEADER_LEN: usize = 16;
const FRAME_LEN: usize = 16;
const END_MARK: u32 = u32::MAX;
/// Upper limit of `block_patches`: 2^16 patches are 906 MB.
pub const MAX_BLOCK_PATCHES: usize = 1 << 16;

/// How the order of the backward differences is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The same order along x, y, z in every block.
    Fixed([u8; 3]),
    /// Per block the order `1..=max` (the same along the three axes) with the shortest
    /// residuals. Costs one transform per candidate when writing.
    Best(u8),
    /// As [`Order::Best`], but the candidates are compared on the first eighth of the
    /// block only (at least 16 patches).
    Sampled(u8),
}

/// The transform applied before the entropy stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transform {
    pub order: Order,
    /// Correct 17 directions from the errors of the other 10.
    pub cross: bool,
    /// Predict across patch borders inside a block (needs the neighbour table).
    pub neighbours: bool,
}

/// What turns the words of a block into bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Words as they are.
    Store,
    /// zlib at `level` (1 to 9) on the regrouped words.
    Deflate { level: u32, group: Group },
    /// Huffman-coded bit lengths and raw low bits ([`crate::entropy`]). Needs a transform.
    Lengths,
}

/// A compression method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Method {
    pub transform: Option<Transform>,
    pub stage: Stage,
}

impl Method {
    /// No transform, zlib on the stored words.
    pub const fn deflate(level: u32, group: Group) -> Self {
        Method {
            transform: None,
            stage: Stage::Deflate { level, group },
        }
    }

    /// Differences of order `order` across patches, correction across directions, and the
    /// length coder.
    pub const fn predictive(order: u8) -> Self {
        Method::with_order(Order::Fixed([order; 3]))
    }

    /// As [`Method::predictive`] with the order chosen per block: the method this study
    /// recommends for `max = 4`.
    pub const fn adaptive(max: u8) -> Self {
        Method::with_order(Order::Sampled(max))
    }

    const fn with_order(order: Order) -> Self {
        Method {
            transform: Some(Transform {
                order,
                cross: true,
                neighbours: true,
            }),
            stage: Stage::Lengths,
        }
    }
}

/// Method and block size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub method: Method,
    /// Patches per block; a patch is 13,824 bytes.
    pub block_patches: usize,
}

impl Options {
    pub const fn new(method: Method, block_patches: usize) -> Self {
        Options {
            method,
            block_patches,
        }
    }
}

/// Errors from packing and unpacking.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PackError {
    #[error("the buffer holds {0} slots, which is not a whole number of patches (1728 slots each)")]
    NotPatches(usize),
    #[error("the neighbour table has {got} entries, {expected} are needed (27 per patch)")]
    NeighbourTable { expected: usize, got: usize },
    #[error("invalid option: {0}")]
    BadOption(&'static str),
    #[error("not a packed stream (wrong magic bytes or truncated header)")]
    NotPacked,
    #[error("the packed stream ends early or its frames are damaged after block {blocks}")]
    Truncated { blocks: usize },
    #[error("the packed stream holds {stored} patches, the destination has room for {requested}")]
    Length { stored: u64, requested: u64 },
    #[error("block {block} is damaged: checksum mismatch")]
    Checksum { block: usize },
    #[error("block {block} cannot be decoded: {reason}")]
    Corrupt { block: usize, reason: &'static str },
    #[error("input or output failed: {message}")]
    Io {
        kind: std::io::ErrorKind,
        message: String,
    },
}

impl From<std::io::Error> for PackError {
    fn from(e: std::io::Error) -> Self {
        PackError::Io {
            kind: e.kind(),
            message: e.to_string(),
        }
    }
}

fn check(options: &Options) -> Result<(), PackError> {
    if options.block_patches == 0 || options.block_patches > MAX_BLOCK_PATCHES {
        return Err(PackError::BadOption(
            "block_patches must be between 1 and 65536",
        ));
    }
    match options.method.stage {
        Stage::Deflate { level, .. } if !(1..=9).contains(&level) => {
            return Err(PackError::BadOption("zlib level must be 1 to 9"));
        }
        Stage::Lengths if options.method.transform.is_none() => {
            return Err(PackError::BadOption("the length coder needs a transform"));
        }
        _ => {}
    }
    if let Some(t) = options.method.transform {
        let ok = match t.order {
            Order::Fixed(o) => o.iter().all(|k| *k <= MAX_ORDER),
            Order::Best(max) | Order::Sampled(max) => (1..=MAX_ORDER).contains(&max),
        };
        if !ok {
            return Err(PackError::BadOption("orders must be 0 to 4"));
        }
    }
    Ok(())
}

fn deflate(bytes: &[u8], level: u32, out: &mut Vec<u8>) {
    let mut z = Compress::new(Compression::new(level), true);
    out.reserve(bytes.len() / 2 + 64);
    loop {
        let consumed = z.total_in() as usize;
        match z.compress_vec(&bytes[consumed..], out, FlushCompress::Finish) {
            Ok(Status::StreamEnd) => break,
            Ok(_) => out.reserve(out.capacity().max(4096)),
            Err(_) => unreachable!("deflate of an in-memory buffer does not fail"),
        }
    }
}

fn inflate(bytes: &[u8], len: usize) -> Option<Vec<u8>> {
    let mut z = Decompress::new(true);
    let mut out = Vec::with_capacity(len);
    loop {
        let consumed = z.total_in() as usize;
        let produced = out.len();
        match z.decompress_vec(&bytes[consumed..], &mut out, FlushDecompress::Finish) {
            Ok(Status::StreamEnd) => break,
            // No progress means the stream is cut short or longer than announced.
            Ok(_) if z.total_in() as usize > consumed || out.len() > produced => continue,
            _ => return None,
        }
    }
    (out.len() == len).then_some(out)
}

fn stage_id(stage: Stage) -> (u8, u8) {
    match stage {
        Stage::Store => (0, 0),
        Stage::Deflate { level, group } => (1, (level as u8) << 2 | group.id()),
        Stage::Lengths => (2, 0),
    }
}

/// Packs one block: `f` holds a run of patches, `back` says which of them are neighbours
/// ([`Layout::back_from_rows`] or [`Layout::isolated`]). The result is the payload of a
/// block frame. `method` must have passed the checks of [`Writer::new`].
pub fn pack_block(kind: Kind, method: Method, f: &[u64], back: Vec<[u32; 3]>) -> Vec<u8> {
    let (stage, parameter) = stage_id(method.stage);
    let mut out = Vec::with_capacity(f.len() * 5);
    let mut residuals = Vec::new();
    let mut layout = None;
    let mut flags = stage << 4;
    if let Some(t) = method.transform {
        let l = Layout::from_data(f, back);
        residuals = vec![0u64; f.len()];
        let order = match t.order {
            Order::Fixed(order) => {
                predict::forward(
                    kind,
                    Predictor {
                        order,
                        cross: t.cross,
                    },
                    &l,
                    f,
                    &mut residuals,
                );
                order
            }
            Order::Best(max) | Order::Sampled(max) => {
                // The patches before any point of a block form a block themselves, so
                // the head of the block can stand for the whole.
                let sample = match t.order {
                    Order::Sampled(_) => l.patches().div_ceil(8).max(l.patches().min(16)),
                    _ => l.patches(),
                };
                let head = Layout {
                    back: l.back[..sample].to_vec(),
                    mask: l.mask[..sample].to_vec(),
                };
                let slots = sample * PATCH_VALUES;
                let mut best = (u64::MAX, 1u8);
                let mut trial = vec![0u64; slots];
                for k in 1..=max {
                    let pred = Predictor {
                        order: [k; 3],
                        cross: t.cross,
                    };
                    predict::forward(kind, pred, &head, &f[..slots], &mut trial);
                    let cost = predict::length_sum(&trial);
                    if cost < best.0 {
                        best = (cost, k);
                        if sample == l.patches() {
                            std::mem::swap(&mut residuals, &mut trial);
                        }
                    }
                }
                let order = [best.1; 3];
                if sample != l.patches() {
                    let pred = Predictor {
                        order,
                        cross: t.cross,
                    };
                    predict::forward(kind, pred, &l, f, &mut residuals);
                }
                order
            }
        };
        flags |= 1 | (u8::from(t.cross) << 1) | (u8::from(t.neighbours) << 2);
        out.extend_from_slice(&[flags, parameter]);
        out.extend_from_slice(&order);
        if t.neighbours {
            for (p, b) in l.back.iter().enumerate() {
                for &g in b {
                    put_varint(&mut out, if g == NONE { 0 } else { (p as u32 - g) as u64 });
                }
            }
        }
        for &m in &l.mask {
            match m {
                0 => out.push(0),
                u64::MAX => out.push(1),
                _ => {
                    out.push(2);
                    out.extend_from_slice(&m.to_le_bytes());
                }
            }
        }
        layout = Some(l);
    } else {
        out.extend_from_slice(&[flags, parameter]);
    }
    let words: &[u64] = if layout.is_some() { &residuals } else { f };
    match method.stage {
        Stage::Store => out.extend_from_slice(&shuffle::group(words, Group::None)),
        Stage::Deflate { level, group } => deflate(&shuffle::group(words, group), level, &mut out),
        Stage::Lengths => {
            let l = layout
                .as_ref()
                .expect("checked: the length coder has a transform");
            out = entropy::encode(words, &l.mask, out);
        }
    }
    out
}

/// Unpacks the payload of one block into `f`, which must have the size of the block.
pub fn unpack_block(kind: Kind, bytes: &[u8], f: &mut [u64]) -> Result<(), &'static str> {
    let patches = f.len() / PATCH_VALUES;
    if bytes.len() < 2 {
        return Err("too short");
    }
    let (flags, parameter) = (bytes[0], bytes[1]);
    let mut pos = 2;
    let mut layout = None;
    let mut pred = Predictor {
        order: [0; 3],
        cross: false,
    };
    if flags & 1 == 1 {
        let order = bytes.get(pos..pos + 3).ok_or("too short")?;
        pred = Predictor {
            order: [order[0], order[1], order[2]],
            cross: flags & 2 != 0,
        };
        if pred.order.iter().any(|k| *k > MAX_ORDER) {
            return Err("order out of range");
        }
        pos += 3;
        let mut back = Layout::isolated(patches);
        if flags & 4 != 0 {
            for (p, b) in back.iter_mut().enumerate() {
                for g in b.iter_mut() {
                    let d = get_varint(bytes, &mut pos).ok_or("neighbour table")?;
                    if d > p as u64 {
                        return Err("neighbour table");
                    }
                    *g = if d == 0 { NONE } else { (p as u64 - d) as u32 };
                }
            }
        }
        let mut mask = Vec::with_capacity(patches);
        for _ in 0..patches {
            let state = *bytes.get(pos).ok_or("cell masks")?;
            pos += 1;
            mask.push(match state {
                0 => 0,
                1 => u64::MAX,
                2 => {
                    let m = bytes.get(pos..pos + 8).ok_or("cell masks")?;
                    pos += 8;
                    let mut a = [0u8; 8];
                    a.copy_from_slice(m);
                    u64::from_le_bytes(a)
                }
                _ => return Err("cell masks"),
            });
        }
        layout = Some(Layout { back, mask });
    }
    let payload = &bytes[pos..];
    let mut residuals = Vec::new();
    let words: &mut [u64] = if layout.is_some() {
        residuals = vec![0u64; f.len()];
        &mut residuals
    } else {
        &mut *f
    };
    match flags >> 4 {
        0 => {
            if !shuffle::ungroup(payload, Group::None, words) {
                return Err("stored length");
            }
        }
        1 => {
            let group = Group::from_id(parameter & 3).ok_or("grouping")?;
            let len = match group {
                Group::Bits => words.len().div_ceil(8) * 64,
                _ => words.len() * 8,
            };
            let raw = inflate(payload, len).ok_or("zlib stream")?;
            if !shuffle::ungroup(&raw, group, words) {
                return Err("zlib length");
            }
        }
        2 => {
            let l = layout.as_ref().ok_or("length coder without a transform")?;
            entropy::decode(payload, &l.mask, words).ok_or("length-coded stream")?;
        }
        _ => return Err("unknown stage"),
    }
    if let Some(l) = &layout {
        predict::inverse(kind, pred, l, &residuals, f);
    }
    Ok(())
}

/// The neighbour table rows of a run of patches.
#[derive(Clone, Copy, Debug)]
pub struct Neighbours<'a> {
    /// 27 entries per patch of the run, in the numbering of the whole level
    /// (`docs/spec/layout.md`), negative for "none".
    pub rows: &'a [i32],
    /// Number of the first patch of the run in that numbering.
    pub first: usize,
}

fn le32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn block_frame(payload: &[u8], patches: usize) -> [u8; FRAME_LEN] {
    let mut frame = [0u8; FRAME_LEN];
    frame[0..4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    frame[4..8].copy_from_slice(&crc32fast::hash(payload).to_le_bytes());
    frame[8..12].copy_from_slice(&(patches as u32).to_le_bytes());
    let check = crc32fast::hash(&frame[..12]);
    frame[12..16].copy_from_slice(&check.to_le_bytes());
    frame
}

/// What a 16-byte frame says.
enum Frame {
    Block {
        len: usize,
        crc: u32,
        patches: usize,
    },
    End {
        blocks: u32,
        patches: u64,
    },
}

fn parse_frame(frame: &[u8]) -> Option<Frame> {
    if le32(frame) == END_MARK {
        let mut eight = [0u8; 8];
        eight.copy_from_slice(&frame[8..16]);
        return Some(Frame::End {
            blocks: le32(&frame[4..]),
            patches: u64::from_le_bytes(eight),
        });
    }
    (crc32fast::hash(&frame[..12]) == le32(&frame[12..])).then(|| Frame::Block {
        len: le32(frame) as usize,
        crc: le32(&frame[4..]),
        patches: le32(&frame[8..]) as usize,
    })
}

/// Writes a packed stream a run of patches at a time.
///
/// The memory in use during [`Writer::write`] is the working memory of the blocks of the
/// run, which are packed in parallel on the current rayon pool, plus their packed bytes.
/// A caller with a memory limit passes runs of (threads) blocks and chooses the block
/// size to fit.
pub struct Writer<W: Write> {
    out: W,
    kind: Kind,
    options: Options,
    blocks: u32,
    patches: u64,
    bytes: u64,
}

impl<W: Write> Writer<W> {
    /// Checks the options and writes the stream header.
    pub fn new(mut out: W, kind: Kind, options: Options) -> Result<Self, PackError> {
        check(&options)?;
        let mut header = [0u8; HEADER_LEN];
        header[..8].copy_from_slice(&MAGIC);
        header[8] = u8::from(kind == Kind::Fixed);
        header[12..].copy_from_slice(&(options.block_patches as u32).to_le_bytes());
        out.write_all(&header)?;
        Ok(Writer {
            out,
            kind,
            options,
            blocks: 0,
            patches: 0,
            bytes: HEADER_LEN as u64,
        })
    }

    /// Packs the next run of patches (`f` holds 1728 slots per patch) and writes its
    /// blocks. Blocks do not reach across runs. Without `nbr`, or with a method that does
    /// not ask for neighbours, every patch is coded on its own.
    pub fn write(&mut self, f: &[u64], nbr: Option<Neighbours<'_>>) -> Result<(), PackError> {
        if !f.len().is_multiple_of(PATCH_VALUES) {
            return Err(PackError::NotPatches(f.len()));
        }
        let patches = f.len() / PATCH_VALUES;
        if let Some(nbr) = nbr
            && nbr.rows.len() != patches * 27
        {
            return Err(PackError::NeighbourTable {
                expected: patches * 27,
                got: nbr.rows.len(),
            });
        }
        let per_block = self.options.block_patches;
        let (kind, method) = (self.kind, self.options.method);
        let use_nbr = method.transform.is_some_and(|t| t.neighbours);
        let blocks: Vec<Vec<u8>> = f
            .par_chunks(per_block * PATCH_VALUES)
            .enumerate()
            .map(|(b, chunk)| {
                let count = chunk.len() / PATCH_VALUES;
                let start = b * per_block;
                let back = match nbr {
                    Some(nbr) if use_nbr => Layout::back_from_rows(
                        &nbr.rows[start * 27..(start + count) * 27],
                        nbr.first + start,
                    ),
                    _ => Layout::isolated(count),
                };
                pack_block(kind, method, chunk, back)
            })
            .collect();
        for (b, payload) in blocks.iter().enumerate() {
            let count = (patches - b * per_block).min(per_block);
            self.out.write_all(&block_frame(payload, count))?;
            self.out.write_all(payload)?;
            self.bytes += (FRAME_LEN + payload.len()) as u64;
        }
        self.blocks += blocks.len() as u32;
        self.patches += patches as u64;
        Ok(())
    }

    /// Bytes written so far.
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// Writes the end frame and returns the output.
    pub fn finish(mut self) -> Result<W, PackError> {
        let mut frame = [0u8; FRAME_LEN];
        frame[0..4].copy_from_slice(&END_MARK.to_le_bytes());
        frame[4..8].copy_from_slice(&self.blocks.to_le_bytes());
        frame[8..16].copy_from_slice(&self.patches.to_le_bytes());
        self.out.write_all(&frame)?;
        Ok(self.out)
    }
}

/// Reads a packed stream a run of patches at a time.
pub struct Reader<R: Read> {
    input: R,
    kind: Kind,
    block_patches: usize,
    /// A block frame that was read but whose block did not fit the last destination.
    pending: Option<(usize, u32, usize)>,
    blocks: usize,
    patches: u64,
    done: bool,
}

impl<R: Read> Reader<R> {
    /// Reads the stream header.
    pub fn new(mut input: R) -> Result<Self, PackError> {
        let mut header = [0u8; HEADER_LEN];
        input
            .read_exact(&mut header)
            .map_err(|_| PackError::NotPacked)?;
        let (kind, block_patches) = parse_header(&header)?;
        Ok(Reader {
            input,
            kind,
            block_patches,
            pending: None,
            blocks: 0,
            patches: 0,
            done: false,
        })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Largest number of patches in a block: the smallest destination [`Reader::read`]
    /// always accepts.
    pub fn block_patches(&self) -> usize {
        self.block_patches
    }

    /// The input, positioned after the last frame read (after the end frame once
    /// [`Reader::read`] has returned 0).
    pub fn into_inner(self) -> R {
        self.input
    }

    /// Fills the front of `f` with the next blocks, as many whole blocks as fit, unpacking
    /// them in parallel on the current rayon pool. Returns the number of patches filled;
    /// 0 at the end of the stream, after the end frame has been checked.
    pub fn read(&mut self, f: &mut [u64]) -> Result<usize, PackError> {
        let room = f.len() / PATCH_VALUES;
        let mut wave: Vec<(Vec<u8>, u32, usize)> = Vec::new();
        let mut filled = 0;
        while !self.done {
            let (len, crc, patches) = match self.pending.take() {
                Some(frame) => frame,
                None => {
                    let mut frame = [0u8; FRAME_LEN];
                    let truncated = PackError::Truncated {
                        blocks: self.blocks + wave.len(),
                    };
                    self.input.read_exact(&mut frame).map_err(|_| truncated)?;
                    match parse_frame(&frame) {
                        Some(Frame::Block { len, crc, patches }) => (len, crc, patches),
                        Some(Frame::End { blocks, patches }) => {
                            let seen = (self.blocks + wave.len()) as u64;
                            if u64::from(blocks) != seen || patches != self.patches + filled as u64
                            {
                                return Err(PackError::Truncated {
                                    blocks: seen as usize,
                                });
                            }
                            self.done = true;
                            break;
                        }
                        None => {
                            return Err(PackError::Truncated {
                                blocks: self.blocks + wave.len(),
                            });
                        }
                    }
                }
            };
            if patches == 0 || patches > self.block_patches {
                return Err(PackError::Truncated {
                    blocks: self.blocks + wave.len(),
                });
            }
            if filled + patches > room {
                self.pending = Some((len, crc, patches));
                if wave.is_empty() {
                    return Err(PackError::Length {
                        stored: patches as u64,
                        requested: room as u64,
                    });
                }
                break;
            }
            let mut payload = vec![0u8; len];
            let truncated = PackError::Truncated {
                blocks: self.blocks + wave.len(),
            };
            self.input.read_exact(&mut payload).map_err(|_| truncated)?;
            wave.push((payload, crc, patches));
            filled += patches;
        }
        let first_block = self.blocks;
        let kind = self.kind;
        let mut parts = Vec::with_capacity(wave.len());
        let mut rest = &mut f[..filled * PATCH_VALUES];
        for (_, _, patches) in &wave {
            let (part, tail) = rest.split_at_mut(patches * PATCH_VALUES);
            parts.push(part);
            rest = tail;
        }
        let failed = parts
            .into_par_iter()
            .zip(wave.par_iter())
            .enumerate()
            .filter_map(|(b, (part, (payload, crc, _)))| {
                check_and_unpack(kind, first_block + b, payload, *crc, part).err()
            })
            .min_by_key(|e| match e {
                PackError::Checksum { block } | PackError::Corrupt { block, .. } => *block,
                _ => 0,
            });
        self.blocks += wave.len();
        self.patches += filled as u64;
        match failed {
            Some(e) => Err(e),
            None => Ok(filled),
        }
    }
}

fn parse_header(header: &[u8]) -> Result<(Kind, usize), PackError> {
    if header.len() < HEADER_LEN || header[..8] != MAGIC {
        return Err(PackError::NotPacked);
    }
    let kind = match header[8] {
        0 => Kind::Fp64,
        1 => Kind::Fixed,
        _ => return Err(PackError::NotPacked),
    };
    let block_patches = le32(&header[12..]) as usize;
    if block_patches == 0 || block_patches > MAX_BLOCK_PATCHES {
        return Err(PackError::NotPacked);
    }
    Ok((kind, block_patches))
}

fn check_and_unpack(
    kind: Kind,
    block: usize,
    payload: &[u8],
    crc: u32,
    f: &mut [u64],
) -> Result<(), PackError> {
    if crc32fast::hash(payload) != crc {
        return Err(PackError::Checksum { block });
    }
    unpack_block(kind, payload, f).map_err(|reason| PackError::Corrupt { block, reason })
}

/// Packs the whole distribution buffer `f` of a level (`P * 27 * 64` slots in the layout
/// of `docs/spec/layout.md`) in memory. `nbr` is the neighbour table of the level
/// (`P * 27` entries). All blocks are packed at once on the current rayon pool; use
/// [`Writer`] to bound the memory.
pub fn pack(
    f: &[u64],
    kind: Kind,
    nbr: Option<&[i32]>,
    options: &Options,
) -> Result<Vec<u8>, PackError> {
    let mut writer = Writer::new(Vec::new(), kind, *options)?;
    writer.write(f, nbr.map(|rows| Neighbours { rows, first: 0 }))?;
    writer.finish()
}

/// One block of a packed stream held in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    /// Position of the payload in the packed bytes.
    pub at: usize,
    /// Length of the payload in bytes.
    pub len: usize,
    pub crc: u32,
    /// Number of the first patch of the block in the stream.
    pub first_patch: usize,
    pub patches: usize,
}

/// What the frames of a packed stream say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    pub kind: Kind,
    pub patches: u64,
    /// Largest number of patches in a block.
    pub block_patches: usize,
    pub blocks: Vec<BlockInfo>,
}

/// Walks the frames of a packed stream held in memory and checks them.
pub fn info(packed: &[u8]) -> Result<Info, PackError> {
    let (kind, block_patches) = parse_header(packed)?;
    let mut blocks = Vec::new();
    let mut at = HEADER_LEN;
    let mut first_patch = 0;
    loop {
        let truncated = PackError::Truncated {
            blocks: blocks.len(),
        };
        let frame = packed.get(at..at + FRAME_LEN).ok_or(truncated)?;
        let truncated = PackError::Truncated {
            blocks: blocks.len(),
        };
        at += FRAME_LEN;
        match parse_frame(frame).ok_or(truncated)? {
            Frame::End {
                blocks: count,
                patches,
            } => {
                if count as usize != blocks.len()
                    || patches != first_patch as u64
                    || at != packed.len()
                {
                    return Err(PackError::Truncated {
                        blocks: blocks.len(),
                    });
                }
                break;
            }
            Frame::Block { len, crc, patches } => {
                if patches == 0 || patches > block_patches || packed.len() - at < len {
                    return Err(PackError::Truncated {
                        blocks: blocks.len(),
                    });
                }
                blocks.push(BlockInfo {
                    at,
                    len,
                    crc,
                    first_patch,
                    patches,
                });
                at += len;
                first_patch += patches;
            }
        }
    }
    Ok(Info {
        kind,
        patches: first_patch as u64,
        block_patches,
        blocks,
    })
}

/// Unpacks a stream held in memory into `f` and returns the number format and the blocks
/// that could not be decoded; their slots are left as they were. The frames must be
/// intact.
pub fn unpack_lenient(packed: &[u8], f: &mut [u64]) -> Result<(Kind, Vec<PackError>), PackError> {
    let info = info(packed)?;
    if f.len() as u64 != info.patches * PATCH_VALUES as u64 {
        return Err(PackError::Length {
            stored: info.patches,
            requested: (f.len() / PATCH_VALUES) as u64,
        });
    }
    let mut parts = Vec::with_capacity(info.blocks.len());
    let mut rest = f;
    for block in &info.blocks {
        let (part, tail) = rest.split_at_mut(block.patches * PATCH_VALUES);
        parts.push(part);
        rest = tail;
    }
    let errors: Vec<PackError> = parts
        .into_par_iter()
        .zip(info.blocks.par_iter())
        .enumerate()
        .filter_map(|(b, (part, block))| {
            let payload = &packed[block.at..block.at + block.len];
            check_and_unpack(info.kind, b, payload, block.crc, part).err()
        })
        .collect();
    Ok((info.kind, errors))
}

/// Unpacks a stream held in memory into `f`; fails on the first damaged block.
pub fn unpack_into(packed: &[u8], f: &mut [u64]) -> Result<Kind, PackError> {
    let (kind, mut errors) = unpack_lenient(packed, f)?;
    match errors.is_empty() {
        true => Ok(kind),
        false => Err(errors.swap_remove(0)),
    }
}

/// Unpacks a stream held in memory into a new vector.
pub fn unpack(packed: &[u8]) -> Result<(Kind, Vec<u64>), PackError> {
    let info = info(packed)?;
    let mut f = vec![0u64; info.patches as usize * PATCH_VALUES];
    let kind = unpack_into(packed, &mut f)?;
    Ok((kind, f))
}
