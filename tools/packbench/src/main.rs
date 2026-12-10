//! Compression ratio and speed of general-purpose compressors on a checkpoint file.
//!
//! The file is cut into independent blocks. Each block is compressed as stored and
//! with the bytes of its 64-bit words grouped by position (all lowest bytes first, and
//! so on). Speeds are for one thread and for all threads working on separate blocks;
//! the grouping is part of the timed work. Every result is decompressed and compared
//! with the input before it is printed.
//!
//! Usage: packbench <file> [block MiB, default 4] [names, `|` between] [levels, `|` between]
//! A name or level list that is left out or empty selects everything; the level of lz4 is `-`.

use rayon::prelude::*;
use std::io::{Read, Write};
use std::time::Instant;

#[derive(Clone, Copy)]
enum Codec {
    Lz4,
    Zlib(u32),
    Zstd(i32),
    /// zstd with long-distance matching and a 128 MiB window.
    ZstdLong(i32),
    Lzma(u32),
    /// LZMA with the literal coder set for 8-byte words (lc 0, lp 3, pb 3).
    LzmaWords(u32),
}

impl Codec {
    fn name(self) -> (&'static str, String) {
        match self {
            Codec::Lz4 => ("lz4", "-".into()),
            Codec::Zlib(l) => ("zlib", l.to_string()),
            Codec::Zstd(l) => ("zstd", l.to_string()),
            Codec::ZstdLong(l) => ("zstd, long-distance", l.to_string()),
            Codec::Lzma(l) => ("lzma", l.to_string()),
            Codec::LzmaWords(l) => ("lzma, 8-byte literals", l.to_string()),
        }
    }

    fn compress(self, data: &[u8]) -> Vec<u8> {
        match self {
            Codec::Lz4 => lz4_flex::block::compress(data),
            Codec::Zlib(level) => {
                let mut enc = flate2::write::ZlibEncoder::new(
                    Vec::with_capacity(data.len() / 2),
                    flate2::Compression::new(level),
                );
                enc.write_all(data).unwrap();
                enc.finish().unwrap()
            }
            Codec::Zstd(level) => zstd::bulk::compress(data, level).unwrap(),
            Codec::ZstdLong(level) => {
                use zstd::zstd_safe::CParameter;
                let mut enc = zstd::bulk::Compressor::new(level).unwrap();
                enc.set_parameter(CParameter::EnableLongDistanceMatching(true))
                    .unwrap();
                enc.set_parameter(CParameter::WindowLog(27)).unwrap();
                enc.compress(data).unwrap()
            }
            Codec::Lzma(level) => {
                let mut enc = xz2::write::XzEncoder::new(Vec::with_capacity(data.len() / 2), level);
                enc.write_all(data).unwrap();
                enc.finish().unwrap()
            }
            Codec::LzmaWords(level) => {
                let mut options = xz2::stream::LzmaOptions::new_preset(level).unwrap();
                options
                    .literal_context_bits(0)
                    .literal_position_bits(3)
                    .position_bits(3);
                let mut filters = xz2::stream::Filters::new();
                filters.lzma2(&options);
                let stream =
                    xz2::stream::Stream::new_stream_encoder(&filters, xz2::stream::Check::Crc32)
                        .unwrap();
                let mut enc =
                    xz2::write::XzEncoder::new_stream(Vec::with_capacity(data.len() / 2), stream);
                enc.write_all(data).unwrap();
                enc.finish().unwrap()
            }
        }
    }

    fn decompress(self, packed: &[u8], len: usize) -> Vec<u8> {
        match self {
            Codec::Lz4 => lz4_flex::block::decompress(packed, len).unwrap(),
            Codec::Zlib(_) => {
                let mut out = Vec::with_capacity(len);
                flate2::read::ZlibDecoder::new(packed)
                    .read_to_end(&mut out)
                    .unwrap();
                out
            }
            Codec::Zstd(_) | Codec::ZstdLong(_) => zstd::bulk::decompress(packed, len).unwrap(),
            Codec::Lzma(_) | Codec::LzmaWords(_) => {
                let mut out = Vec::with_capacity(len);
                xz2::read::XzDecoder::new(packed)
                    .read_to_end(&mut out)
                    .unwrap();
                out
            }
        }
    }
}

fn group(block: &[u8]) -> Vec<u8> {
    let n = block.len() / 8;
    let mut out = vec![0u8; block.len()];
    for k in 0..8 {
        for (i, b) in out[k * n..(k + 1) * n].iter_mut().enumerate() {
            *b = block[8 * i + k];
        }
    }
    out[8 * n..].copy_from_slice(&block[8 * n..]);
    out
}

fn ungroup(planes: &[u8]) -> Vec<u8> {
    let n = planes.len() / 8;
    let mut out = vec![0u8; planes.len()];
    for k in 0..8 {
        for (i, b) in planes[k * n..(k + 1) * n].iter().enumerate() {
            out[8 * i + k] = *b;
        }
    }
    out[8 * n..].copy_from_slice(&planes[8 * n..]);
    out
}

fn pack(codec: Codec, grouped: bool, block: &[u8]) -> Vec<u8> {
    if grouped {
        codec.compress(&group(block))
    } else {
        codec.compress(block)
    }
}

fn unpack(codec: Codec, grouped: bool, packed: &[u8], len: usize) -> Vec<u8> {
    let out = codec.decompress(packed, len);
    if grouped { ungroup(&out) } else { out }
}

/// Shortest of up to three runs; slow runs are not repeated.
fn timed<T>(mut work: impl FnMut() -> T) -> (T, f64) {
    let t = Instant::now();
    let mut result = work();
    let mut best = t.elapsed().as_secs_f64();
    let mut spent = best;
    for _ in 0..2 {
        if spent > 6.0 {
            break;
        }
        let t = Instant::now();
        result = work();
        let dt = t.elapsed().as_secs_f64();
        spent += dt;
        best = best.min(dt);
    }
    (result, best)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: packbench <file> [block MiB] [codec filter]");
    let block_mib: usize = args
        .next()
        .map_or(4, |s| s.parse().expect("block size in MiB"));
    let names = args.next().unwrap_or_default();
    let levels = args.next().unwrap_or_default();
    let chosen =
        |list: &str, value: &str| list.is_empty() || list.split('|').any(|item| item == value);
    let raw = std::fs::read(&path).expect("read");
    let mb = raw.len() as f64 / 1e6;
    let blocks: Vec<&[u8]> = raw.chunks(block_mib << 20).collect();
    println!(
        "{path}: {mb:.1} MB, {} blocks of {block_mib} MiB, {} threads",
        blocks.len(),
        rayon::current_num_threads()
    );
    println!(
        "| transform | compressor | level | ratio | size MB | pack 1 thread MB/s | pack all threads MB/s | unpack 1 thread MB/s | unpack all threads MB/s |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let codecs = [
        Codec::Lz4,
        Codec::Zlib(1),
        Codec::Zlib(3),
        Codec::Zlib(6),
        Codec::Zlib(9),
        Codec::Zstd(1),
        Codec::Zstd(3),
        Codec::Zstd(9),
        Codec::Zstd(19),
        Codec::Zstd(22),
        Codec::ZstdLong(3),
        Codec::ZstdLong(19),
        Codec::Lzma(1),
        Codec::Lzma(3),
        Codec::Lzma(6),
        Codec::LzmaWords(6),
    ];
    for grouped in [false, true] {
        for codec in codecs {
            let (name, level) = codec.name();
            let family = name.split(',').next().unwrap();
            if !chosen(&names, family)
                || !chosen(&levels, &level)
                || (grouped && matches!(codec, Codec::LzmaWords(_)))
            {
                continue;
            }
            // With one block the parallel passes would repeat the serial ones.
            let one_block = blocks.len() == 1;
            let (packed, pack_one) = timed(|| {
                blocks
                    .iter()
                    .map(|b| pack(codec, grouped, b))
                    .collect::<Vec<_>>()
            });
            let pack_all = if one_block {
                pack_one
            } else {
                let (packed_all, t) = timed(|| {
                    blocks
                        .par_iter()
                        .map(|b| pack(codec, grouped, b))
                        .collect::<Vec<_>>()
                });
                assert!(packed == packed_all, "parallel result differs");
                t
            };
            let (back, unpack_one) = timed(|| {
                packed
                    .iter()
                    .zip(&blocks)
                    .map(|(p, b)| unpack(codec, grouped, p, b.len()))
                    .collect::<Vec<_>>()
            });
            let unpack_all = if one_block {
                unpack_one
            } else {
                let (back_all, t) = timed(|| {
                    packed
                        .par_iter()
                        .zip(&blocks)
                        .map(|(p, b)| unpack(codec, grouped, p, b.len()))
                        .collect::<Vec<_>>()
                });
                assert!(back_all == back, "parallel round trip differs");
                t
            };
            assert!(
                back.iter().zip(&blocks).all(|(a, b)| a.as_slice() == *b),
                "round trip failed"
            );
            let size: usize = packed.iter().map(Vec::len).sum();
            println!(
                "| {} | {name} | {level} | {:.2} | {:.1} | {:.0} | {:.0} | {:.0} | {:.0} |",
                if grouped {
                    "bytes grouped"
                } else {
                    "as stored"
                },
                raw.len() as f64 / size as f64,
                size as f64 / 1e6,
                mb / pack_one,
                mb / pack_all,
                mb / unpack_one,
                mb / unpack_all,
            );
        }
    }
}
