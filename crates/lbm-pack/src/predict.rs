//! The transform: every value is predicted from cells before it and from other directions
//! of its own cell, and replaced by what the prediction missed.
//!
//! All predictions are computed in wrapping 64-bit integer arithmetic on a lattice of
//! `2^-62`, so every machine and every later version of this code gets the same bits.
//!
//! * Fixed point: the stored integers are the lattice values. The residual is the
//!   difference between value and prediction.
//! * fp64: the lattice value of `x` is `round(x * 2^62)` (ties to even, saturating), which
//!   is exact IEEE arithmetic. The prediction is converted back to fp64 (integer to
//!   double, then an exact scaling), and the residual is the distance between the two
//!   bit patterns in the order of the real numbers. No floating-point addition or
//!   multiplication of two data values is involved.
//!
//! The spatial prediction is the tensor product of backward differences of order up to 4
//! per axis: with `X` the lattice values, `A1 = Dx X`, `A2 = Dy A1`, the prediction of a
//! cell is `px + py + pz`, where `px` extrapolates `X` along x, `py` extrapolates `A1`
//! along y and `pz` extrapolates `A2` along z. Order 1 on every axis is the
//! three-dimensional Lorenzo predictor. The cells behind a patch border are taken from the
//! neighbour patch when it lies earlier in the same block, so a block is decoded without
//! anything outside it. The order of an axis drops where the stencil would touch a cell
//! that holds no data (all 27 slots zero: solid or inactive cells) or leave the block.
//!
//! The correction across directions takes the spatial prediction errors of the rest, the
//! six face and three edge directions of the cell (in lattice units, divided by the
//! lattice weight) as a polynomial of total degree two in the lattice velocity, which is
//! what a change of density, velocity and stress produces, and predicts the errors of the
//! other 17 directions from it.

use lbm_core::{C, PATCH_CELLS, Q};

use crate::bitio::{unzigzag, zigzag};

/// Slots of one patch: 27 directions times 64 cells.
pub const PATCH_VALUES: usize = Q * PATCH_CELLS;
/// Largest order of the backward differences.
pub const MAX_ORDER: u8 = 4;
/// "No patch" in [`Layout::back`].
pub const NONE: u32 = u32::MAX;

const TWO62: f64 = 4_611_686_018_427_387_904.0;
const INV_TWO62: f64 = 1.0 / TWO62;
const STRIDE: [usize; 3] = [1, 4, 16];

/// Number format of the slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// IEEE double.
    Fp64,
    /// Two's complement integer; the binary point does not matter to the coder.
    Fixed,
}

/// What the transform does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Predictor {
    /// Order of the backward differences along x, y and z, each `0..=4`.
    pub order: [u8; 3],
    /// Correct the prediction of 17 directions from the errors of the other 10.
    pub cross: bool,
}

/// Where the patches of a block lie relative to each other and which cells hold data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// `back[p][a]`: index in the block of the patch next to `p` towards minus along axis
    /// `a`, or [`NONE`]. It must be smaller than `p`.
    pub back: Vec<[u32; 3]>,
    /// Bit `c` is set when cell `c` of the patch has a non-zero slot.
    pub mask: Vec<u64>,
}

impl Layout {
    /// Layout of the block `f` with the given neighbours; the masks are taken from the
    /// data.
    pub fn from_data(f: &[u64], back: Vec<[u32; 3]>) -> Self {
        assert_eq!(f.len(), back.len() * PATCH_VALUES);
        let mask = f
            .chunks_exact(PATCH_VALUES)
            .map(|patch| {
                let mut any = [0u64; PATCH_CELLS];
                for row in patch.chunks_exact(PATCH_CELLS) {
                    for (a, v) in any.iter_mut().zip(row) {
                        *a |= *v;
                    }
                }
                any.iter()
                    .enumerate()
                    .fold(0u64, |m, (c, a)| m | (u64::from(*a != 0) << c))
            })
            .collect();
        Layout { back, mask }
    }

    /// Neighbours of a block of patches that know nothing of each other.
    pub fn isolated(patches: usize) -> Vec<[u32; 3]> {
        vec![[NONE; 3]; patches]
    }

    /// Neighbours of a block from the rows of its patches in the 27-slot neighbour table
    /// of `docs/spec/layout.md`; `first` is the number of the first patch of the block in
    /// the numbering the rows use. Only neighbours inside the block and before the patch
    /// count.
    pub fn back_from_rows(rows: &[i32], first: usize) -> Vec<[u32; 3]> {
        // Slots of the offsets (-1, 0, 0), (0, -1, 0) and (0, 0, -1).
        const SLOT: [usize; 3] = [12, 10, 4];
        rows.chunks_exact(27)
            .enumerate()
            .map(|(p, row)| {
                SLOT.map(|slot| {
                    let g = i64::from(row[slot]) - first as i64;
                    if g >= 0 && g < p as i64 {
                        g as u32
                    } else {
                        NONE
                    }
                })
            })
            .collect()
    }

    pub fn patches(&self) -> usize {
        self.mask.len()
    }

    /// True when every `back` entry points to an earlier patch of the block.
    pub fn is_valid(&self) -> bool {
        self.back.len() == self.mask.len()
            && self
                .back
                .iter()
                .enumerate()
                .all(|(p, b)| b.iter().all(|&g| g == NONE || (g as usize) < p))
    }
}

/// Lattice value of an fp64 number: `round(x * 2^62)`, saturating; 0 for NaN.
#[inline]
pub fn to_lattice(x: f64) -> i64 {
    (x * TWO62).round_ties_even() as i64
}

/// The fp64 number nearest to the lattice value `p`.
#[inline]
pub fn from_lattice(p: i64) -> f64 {
    p as f64 * INV_TWO62
}

/// Maps the bits of a double to an integer that increases with the number.
#[inline]
pub fn ordered(bits: u64) -> u64 {
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1 << 63)
    }
}

/// Inverse of [`ordered`].
#[inline]
pub fn unordered(m: u64) -> u64 {
    if m >> 63 == 1 { m & !(1 << 63) } else { !m }
}

/// Directions whose spatial prediction is used as it is: rest, six faces, and the edge
/// `(+, +)` of each coordinate plane.
pub const FREE: [usize; 10] = [13, 12, 14, 10, 16, 4, 22, 17, 23, 25];

/// All directions in coding order: [`FREE`], then the other 17 in increasing order.
pub const ORDER: [usize; Q] = {
    let mut order = [0usize; Q];
    let mut n = 0;
    while n < FREE.len() {
        order[n] = FREE[n];
        n += 1;
    }
    let mut q = 0;
    while q < Q {
        let mut free = false;
        let mut k = 0;
        while k < FREE.len() {
            if FREE[k] == q {
                free = true;
            }
            k += 1;
        }
        if !free {
            order[n] = q;
            n += 1;
        }
        q += 1;
    }
    order
};

/// The second-degree polynomial through the errors of the free directions.
struct Cross {
    g0: i64,
    /// `face[a][s]`: error of the face direction along axis `a`, `s = 0` for minus, in
    /// units of the rest weight.
    face: [[i64; 2]; 3],
    /// Mixed coefficients of the planes xy, xz, yz.
    mixed: [i64; 3],
}

impl Cross {
    #[inline]
    fn new(e: &[i64; Q]) -> Self {
        let g0 = e[13];
        let f = |q: usize| e[q].wrapping_mul(4);
        let face = [[f(12), f(14)], [f(10), f(16)], [f(4), f(22)]];
        let m = |q: usize, a: usize, b: usize| {
            e[q].wrapping_mul(16)
                .wrapping_sub(face[a][1])
                .wrapping_sub(face[b][1])
                .wrapping_add(g0)
        };
        Cross {
            g0,
            face,
            mixed: [m(17, 0, 1), m(23, 0, 2), m(25, 1, 2)],
        }
    }

    /// Predicted error of direction `q`, zero for the free directions.
    #[inline]
    fn correction(&self, q: usize) -> i64 {
        let c = C[q];
        let nonzero = (c[0] != 0) as u32 + (c[1] != 0) as u32 + (c[2] != 0) as u32;
        if nonzero < 2 || q == 17 || q == 23 || q == 25 {
            return 0;
        }
        let mut g = self.g0;
        for a in 0..3 {
            if c[a] != 0 {
                g = g.wrapping_add(self.face[a][(c[a] > 0) as usize].wrapping_sub(self.g0));
            }
        }
        const PLANES: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        for (k, &(a, b)) in PLANES.iter().enumerate() {
            match c[a] * c[b] {
                1 => g = g.wrapping_add(self.mixed[k]),
                -1 => g = g.wrapping_sub(self.mixed[k]),
                _ => {}
            }
        }
        // Back to the weight of the direction: divide by 4 per non-zero component,
        // rounding to nearest.
        let shift = 2 * nonzero;
        g.wrapping_add(1 << (shift - 1)) >> shift
    }
}

/// Stencil of one cell: per axis the order and the positions (slot index of direction 0)
/// of the cells behind it.
struct Stencil {
    ord: [usize; 3],
    at: [[usize; 4]; 3],
}

#[inline]
fn stencil(layout: &Layout, order: [u8; 3], p: usize, c: usize) -> Stencil {
    let coord = [c & 3, (c >> 2) & 3, c >> 4];
    let mut st = Stencil {
        ord: [0; 3],
        at: [[0; 4]; 3],
    };
    for a in 0..3 {
        let nb = layout.back[p][a];
        for j in 1..=order[a] as usize {
            let (pp, cc) = if coord[a] >= j {
                (p, c - j * STRIDE[a])
            } else if nb != NONE {
                (nb as usize, c + (4 - j) * STRIDE[a])
            } else {
                break;
            };
            if (layout.mask[pp] >> cc) & 1 == 0 {
                break;
            }
            st.at[a][j - 1] = pp * PATCH_VALUES + cc;
            st.ord[a] = j;
        }
    }
    st
}

/// Extrapolation of order `o` from the values `o` cells back.
#[inline]
fn extrapolate(v: &[i64], at: &[usize; 4], o: usize, q64: usize) -> i64 {
    match o {
        0 => 0,
        1 => v[at[0] + q64],
        2 => v[at[0] + q64].wrapping_mul(2).wrapping_sub(v[at[1] + q64]),
        3 => v[at[0] + q64]
            .wrapping_sub(v[at[1] + q64])
            .wrapping_mul(3)
            .wrapping_add(v[at[2] + q64]),
        _ => v[at[0] + q64]
            .wrapping_add(v[at[2] + q64])
            .wrapping_mul(4)
            .wrapping_sub(v[at[1] + q64].wrapping_mul(6))
            .wrapping_sub(v[at[3] + q64]),
    }
}

#[inline]
fn residual(kind: Kind, bits: u64, x: i64, p: i64) -> u64 {
    match kind {
        Kind::Fixed => zigzag(x.wrapping_sub(p)),
        Kind::Fp64 => {
            let pf = from_lattice(p).to_bits();
            zigzag(ordered(bits).wrapping_sub(ordered(pf)) as i64)
        }
    }
}

/// Bits and lattice value of the slot with residual `z` and prediction `p`.
#[inline]
fn restore(kind: Kind, z: u64, p: i64) -> (u64, i64) {
    match kind {
        Kind::Fixed => {
            let x = p.wrapping_add(unzigzag(z));
            (x as u64, x)
        }
        Kind::Fp64 => {
            let pf = from_lattice(p).to_bits();
            let bits = unordered(ordered(pf).wrapping_add(unzigzag(z) as u64));
            (bits, to_lattice(f64::from_bits(bits)))
        }
    }
}

/// Replaces the slots `f` of a block by residuals in the same layout. Slots of cells
/// without data get residual 0. `layout` must come from [`Layout::from_data`] on `f`.
pub fn forward(kind: Kind, pred: Predictor, layout: &Layout, f: &[u64], res: &mut [u64]) {
    assert!(layout.is_valid() && pred.order.iter().all(|o| *o <= MAX_ORDER));
    assert_eq!(f.len(), layout.patches() * PATCH_VALUES);
    assert_eq!(res.len(), f.len());
    let converted: Vec<i64>;
    let x: &[i64] = match kind {
        Kind::Fixed => bytemuck::cast_slice(f),
        Kind::Fp64 => {
            converted = f.iter().map(|b| to_lattice(f64::from_bits(*b))).collect();
            &converted
        }
    };
    let spatial = pred.order != [0; 3];
    let mut a1 = vec![0i64; if spatial { f.len() } else { 0 }];
    let mut a2 = vec![0i64; if spatial { f.len() } else { 0 }];
    for p in 0..layout.patches() {
        let mask = layout.mask[p];
        for c in 0..PATCH_CELLS {
            let base = p * PATCH_VALUES + c;
            if (mask >> c) & 1 == 0 {
                for q in 0..Q {
                    res[base + q * PATCH_CELLS] = 0;
                }
                continue;
            }
            let mut pr = [0i64; Q];
            let mut e = [0i64; Q];
            if spatial {
                let st = stencil(layout, pred.order, p, c);
                for q in 0..Q {
                    let o = q * PATCH_CELLS;
                    let xv = x[base + o];
                    let px = extrapolate(x, &st.at[0], st.ord[0], o);
                    let b1 = xv.wrapping_sub(px);
                    a1[base + o] = b1;
                    let py = extrapolate(&a1, &st.at[1], st.ord[1], o);
                    let b2 = b1.wrapping_sub(py);
                    a2[base + o] = b2;
                    let pz = extrapolate(&a2, &st.at[2], st.ord[2], o);
                    pr[q] = px.wrapping_add(py).wrapping_add(pz);
                    e[q] = b2.wrapping_sub(pz);
                }
            } else {
                for q in 0..Q {
                    e[q] = x[base + q * PATCH_CELLS];
                }
            }
            if pred.cross {
                let cross = Cross::new(&e);
                for q in 0..Q {
                    let o = q * PATCH_CELLS;
                    let p_final = pr[q].wrapping_add(cross.correction(q));
                    res[base + o] = residual(kind, f[base + o], x[base + o], p_final);
                }
            } else {
                for q in 0..Q {
                    let o = q * PATCH_CELLS;
                    res[base + o] = residual(kind, f[base + o], x[base + o], pr[q]);
                }
            }
        }
    }
}

/// Inverse of [`forward`]: fills `f` from the residuals.
pub fn inverse(kind: Kind, pred: Predictor, layout: &Layout, res: &[u64], f: &mut [u64]) {
    assert!(layout.is_valid() && pred.order.iter().all(|o| *o <= MAX_ORDER));
    assert_eq!(res.len(), layout.patches() * PATCH_VALUES);
    assert_eq!(res.len(), f.len());
    match kind {
        Kind::Fixed => inverse_impl(kind, pred, layout, res, bytemuck::cast_slice_mut(f), None),
        Kind::Fp64 => {
            let mut x = vec![0i64; f.len()];
            inverse_impl(kind, pred, layout, res, &mut x, Some(f));
        }
    }
}

/// `x` receives the lattice values; for fp64 the bits go to `out`.
fn inverse_impl(
    kind: Kind,
    pred: Predictor,
    layout: &Layout,
    res: &[u64],
    x: &mut [i64],
    mut out: Option<&mut [u64]>,
) {
    let spatial = pred.order != [0; 3];
    let mut a1 = vec![0i64; if spatial { res.len() } else { 0 }];
    let mut a2 = vec![0i64; if spatial { res.len() } else { 0 }];
    for p in 0..layout.patches() {
        let mask = layout.mask[p];
        for c in 0..PATCH_CELLS {
            let base = p * PATCH_VALUES + c;
            if (mask >> c) & 1 == 0 {
                for q in 0..Q {
                    x[base + q * PATCH_CELLS] = 0;
                    if let Some(out) = out.as_deref_mut() {
                        out[base + q * PATCH_CELLS] = 0;
                    }
                }
                continue;
            }
            let mut px = [0i64; Q];
            let mut py = [0i64; Q];
            let mut pr = [0i64; Q];
            if spatial {
                let st = stencil(layout, pred.order, p, c);
                for q in 0..Q {
                    let o = q * PATCH_CELLS;
                    px[q] = extrapolate(x, &st.at[0], st.ord[0], o);
                    py[q] = extrapolate(&a1, &st.at[1], st.ord[1], o);
                    let pz = extrapolate(&a2, &st.at[2], st.ord[2], o);
                    pr[q] = px[q].wrapping_add(py[q]).wrapping_add(pz);
                }
            }
            let mut e = [0i64; Q];
            let mut put = |q: usize, p_final: i64, x: &mut [i64]| -> i64 {
                let o = q * PATCH_CELLS;
                let (bits, xv) = restore(kind, res[base + o], p_final);
                x[base + o] = xv;
                if let Some(out) = out.as_deref_mut() {
                    out[base + o] = bits;
                }
                xv
            };
            if pred.cross {
                for &q in &FREE {
                    e[q] = put(q, pr[q], x).wrapping_sub(pr[q]);
                }
                let cross = Cross::new(&e);
                for &q in &ORDER[FREE.len()..] {
                    put(q, pr[q].wrapping_add(cross.correction(q)), x);
                }
            } else {
                for q in 0..Q {
                    put(q, pr[q], x);
                }
            }
            if spatial {
                for q in 0..Q {
                    let o = q * PATCH_CELLS;
                    let b1 = x[base + o].wrapping_sub(px[q]);
                    a1[base + o] = b1;
                    a2[base + o] = b1.wrapping_sub(py[q]);
                }
            }
        }
    }
}

/// Sum of the bit lengths of the residuals: what they cost before the lengths themselves
/// are coded. Used to choose the order of a block.
pub fn length_sum(res: &[u64]) -> u64 {
    res.iter()
        .map(|z| u64::from(crate::bitio::bit_length(*z)))
        .sum()
}

/// Checks the tables of this module against the lattice.
#[cfg(test)]
mod tests {
    use super::*;
    use lbm_core::dir_index;

    fn splitmix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn coding_order_is_a_permutation_starting_with_the_free_directions() {
        let mut seen = [false; Q];
        for &q in &ORDER {
            assert!(!seen[q]);
            seen[q] = true;
        }
        assert_eq!(&ORDER[..10], &FREE);
        assert_eq!(FREE[0], dir_index(0, 0, 0));
        assert_eq!(FREE[7], dir_index(1, 1, 0));
        assert_eq!(FREE[8], dir_index(1, 0, 1));
        assert_eq!(FREE[9], dir_index(0, 1, 1));
    }

    #[test]
    fn ordered_map_is_monotonic_and_invertible() {
        let values = [
            f64::NEG_INFINITY,
            -1.0,
            -1e-300,
            -0.0,
            0.0,
            5e-324,
            1e-300,
            1.0,
            f64::INFINITY,
        ];
        for w in values.windows(2) {
            assert!(
                ordered(w[0].to_bits()) < ordered(w[1].to_bits()),
                "{} {}",
                w[0],
                w[1]
            );
        }
        for i in 0..1000u64 {
            let b = splitmix(i);
            assert_eq!(unordered(ordered(b)), b);
        }
    }

    /// A change of density, velocity and stress of a cell gives errors that the correction
    /// across directions predicts exactly.
    #[test]
    fn second_degree_errors_are_predicted_exactly() {
        // g(c) = g0 + A.c + B.c^2 + C_ab c_a c_b with integer coefficients; the error of a
        // direction is g(c) times its weight class factor 1, 1/4, 1/16, 1/64, so g carries
        // a factor 64.
        let (g0, a, b, m) = (
            64 * 7,
            [64 * 3, -64 * 5, 64 * 11],
            [64 * 2, 64 * 9, -64 * 4],
            [64 * 6, -64, 64 * 13],
        );
        let mut e = [0i64; Q];
        for q in 0..Q {
            let c = C[q].map(i64::from);
            let g = g0
                + a[0] * c[0]
                + a[1] * c[1]
                + a[2] * c[2]
                + b[0] * c[0] * c[0]
                + b[1] * c[1] * c[1]
                + b[2] * c[2] * c[2]
                + m[0] * c[0] * c[1]
                + m[1] * c[0] * c[2]
                + m[2] * c[1] * c[2];
            let nonzero = c.iter().filter(|v| **v != 0).count() as u32;
            e[q] = g >> (2 * nonzero);
        }
        let cross = Cross::new(&e);
        for q in 0..Q {
            let expect = if FREE.contains(&q) { 0 } else { e[q] };
            assert_eq!(cross.correction(q), expect, "direction {q}");
        }
    }

    fn random_block(patches: usize, kind: Kind, seed: u64) -> (Vec<u64>, Vec<[u32; 3]>) {
        let mut f = vec![0u64; patches * PATCH_VALUES];
        for (i, v) in f.iter_mut().enumerate() {
            let r = splitmix(seed ^ i as u64);
            let cell = i % PATCH_CELLS;
            let patch = i / PATCH_VALUES;
            // Smooth part plus noise, with some empty cells and whole empty patches.
            let empty = patch % 5 == 3 || (patch % 3 == 1 && cell % 7 == 2);
            if empty {
                continue;
            }
            let smooth = ((patch * 64 + cell) as f64 * 0.01).sin() * 1e-3;
            let noise = (r >> 40) as f64 * 1e-18;
            *v = match kind {
                Kind::Fp64 => (smooth + noise).to_bits(),
                Kind::Fixed => to_lattice(smooth + noise) as u64,
            };
        }
        // Extreme values.
        if patches > 0 {
            let special = match kind {
                Kind::Fp64 => [
                    f64::NAN.to_bits(),
                    f64::INFINITY.to_bits(),
                    (-0.0f64).to_bits(),
                    1,
                    u64::MAX,
                ],
                Kind::Fixed => [i64::MIN as u64, i64::MAX as u64, u64::MAX, 1, 0],
            };
            for (k, s) in special.iter().enumerate() {
                f[k * 97] = *s;
            }
        }
        let back = (0..patches)
            .map(|p| {
                [1usize, 2, 4].map(|d| {
                    if p >= d && (p + d) % 3 != 0 {
                        (p - d) as u32
                    } else {
                        NONE
                    }
                })
            })
            .collect();
        (f, back)
    }

    #[test]
    fn transform_round_trips_for_every_order() {
        for kind in [Kind::Fp64, Kind::Fixed] {
            let (f, back) = random_block(9, kind, 42);
            let layout = Layout::from_data(&f, back);
            for cross in [false, true] {
                for order in [
                    [0u8; 3],
                    [1, 0, 0],
                    [1, 1, 1],
                    [2, 2, 2],
                    [3, 3, 3],
                    [4, 4, 4],
                    [4, 1, 3],
                ] {
                    let pred = Predictor { order, cross };
                    let mut res = vec![0u64; f.len()];
                    forward(kind, pred, &layout, &f, &mut res);
                    let mut back = vec![7u64; f.len()];
                    inverse(kind, pred, &layout, &res, &mut back);
                    assert!(back == f, "{kind:?} order {order:?} cross {cross}");
                }
            }
        }
    }

    #[test]
    fn a_polynomial_field_is_predicted_exactly_inside_a_patch_pair() {
        // Two patches side by side along x, values cubic in x and quadratic in y, z.
        let mut f = vec![0u64; 2 * PATCH_VALUES];
        for p in 0..2 {
            for c in 0..PATCH_CELLS {
                let (x, y, z) = (
                    (c & 3) as i64 + 4 * p as i64,
                    ((c >> 2) & 3) as i64,
                    (c >> 4) as i64,
                );
                for q in 0..Q {
                    let v = 1000 + q as i64 + x * x * x - 3 * x * y + y * y * z + 5 * z * z;
                    f[p * PATCH_VALUES + q * PATCH_CELLS + c] = v as u64;
                }
            }
        }
        let layout = Layout::from_data(&f, vec![[NONE; 3], [0, NONE, NONE]]);
        let mut res = vec![0u64; f.len()];
        forward(
            Kind::Fixed,
            Predictor {
                order: [4, 4, 4],
                cross: false,
            },
            &layout,
            &f,
            &mut res,
        );
        // Cells whose stencil has full order along x (x >= 4) and order 3 along y and z.
        for c in 0..PATCH_CELLS {
            if (c >> 2) & 3 == 3 && c >> 4 == 3 {
                for q in 0..Q {
                    assert_eq!(res[PATCH_VALUES + q * PATCH_CELLS + c], 0, "cell {c}");
                }
            }
        }
    }

    #[test]
    fn neighbours_come_from_the_table() {
        // Three patches in a row along x; the table of the middle one names both.
        let mut nbr = vec![-1i32; 3 * 27];
        nbr[27 + 12] = 0;
        nbr[27 + 14] = 2;
        nbr[2 * 27 + 12] = 1;
        nbr[12] = 2; // periodic wrap: a later patch, not usable
        assert_eq!(
            Layout::back_from_rows(&nbr, 0),
            vec![[NONE; 3], [0, NONE, NONE], [1, NONE, NONE]]
        );
        // In a block that starts at patch 1 the first patch has nothing behind it.
        assert_eq!(
            Layout::back_from_rows(&nbr[27..], 1),
            vec![[NONE; 3], [0, NONE, NONE]]
        );
    }
}
