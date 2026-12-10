//! Lossless compression of the distribution buffers: the study behind
//! `docs/reports/compression.md` and a prototype of the method it recommends.
//!
//! A buffer in the layout of `docs/spec/layout.md` (`F[patch][direction][cell]`, 8-byte
//! slots, fp64 or 64-bit fixed point) is cut into independent blocks of patches. Each
//! block goes through an exactly invertible transform and an entropy stage:
//!
//! | Module | Content |
//! | --- | --- |
//! | [`predict`] | the transform: backward differences of order 0 to 4 inside patches or across them, and the correction across the 27 directions of a cell |
//! | [`entropy`] | Huffman-coded bit lengths with raw low bits |
//! | [`shuffle`] | byte and bit grouping of 64-bit words for a general-purpose compressor |
//! | [`frame`] | the block container, parallel packing and unpacking, checksums |
//! | [`lz4`] | an LZ4 block coder, to estimate that compressor for the VTK output |
//! | [`bitio`], [`huffman`] | bit streams and length-limited canonical codes |
//!
//! The packed bytes depend on the values only: every integer in them is written little
//! endian, and the predictions use wrapping 64-bit integer arithmetic and three IEEE
//! operations that are exact or correctly rounded on every conforming machine
//! (multiplication by a power of two, rounding to an integer, integer to double). The
//! number of threads does not change them either.
//!
//! ```
//! use lbm_pack::{Kind, Method, Options, pack, unpack};
//! let f = vec![0x3f50_0000_0000_0000u64; 2 * 1728];
//! let packed = pack(&f, Kind::Fp64, None, &Options::new(Method::adaptive(4), 64)).unwrap();
//! assert_eq!(unpack(&packed).unwrap(), (Kind::Fp64, f));
//! ```

// Loops over directions and axes index several arrays at once.
#![allow(clippy::needless_range_loop)]

pub mod bitio;
pub mod entropy;
pub mod frame;
pub mod huffman;
pub mod lz4;
pub mod predict;
pub mod shuffle;

pub use frame::{
    BlockInfo, Info, Method, Neighbours, Options, Order, PackError, Reader, Stage, Transform,
    Writer, info, pack, pack_block, unpack, unpack_block, unpack_into, unpack_lenient,
};
pub use predict::{Kind, Layout, PATCH_VALUES, Predictor};
pub use shuffle::Group;
