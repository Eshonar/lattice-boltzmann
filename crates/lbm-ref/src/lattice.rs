//! D3Q27 constants as exact rationals, rounded once into the working number type.
//!
//! `lbm_core` provides the velocity set and `f64` weights. The ground-truth type needs the
//! weights and the transform constants to its own precision, so they are rebuilt here from
//! their rational values.

use lbm_core::{C, Q};

use crate::real::Real;

/// A rational number `(numerator, denominator)`.
type Ratio = (i64, i64);

/// One-dimensional weights for the velocities -1, 0, +1.
const W1: [Ratio; 3] = [(1, 6), (2, 3), (1, 6)];

/// One-dimensional rest-state central moments of order 0, 1, 2: `g = [1, 0, 1/3]`.
const G1: [Ratio; 3] = [(1, 1), (0, 1), (1, 3)];

const fn mul(a: Ratio, b: Ratio) -> Ratio {
    (a.0 * b.0, a.1 * b.1)
}

/// Index of the moment of order `(a, b, c)` in x, y, z, and equally of the population with
/// velocity indices `(a, b, c)`: `a + 3 b + 9 c`.
pub const fn mi(a: usize, b: usize, c: usize) -> usize {
    a + 3 * b + 9 * c
}

/// `LINES[axis][line]`: the three array positions transformed together in the pass along
/// `axis` (section 6 of the collision spec).
pub const LINES: [[[usize; 3]; 9]; 3] = {
    let mut t = [[[0usize; 3]; 9]; 3];
    let mut v = 0;
    while v < 3 {
        let mut u = 0;
        while u < 3 {
            let mut i = 0;
            while i < 3 {
                // x pass: line (b, c) = (u, v); y pass: (i, c) = (u, v); z pass: (i, j) = (u, v)
                t[0][u + 3 * v][i] = mi(i, u, v);
                t[1][u + 3 * v][i] = mi(u, i, v);
                t[2][u + 3 * v][i] = mi(u, v, i);
                i += 1;
            }
            u += 1;
        }
        v += 1;
    }
    t
};

/// The constant `K` of each line in [`LINES`].
const LINE_K: [[Ratio; 9]; 3] = {
    let mut t = [[(0, 1); 9]; 3];
    let mut v = 0;
    while v < 3 {
        let mut u = 0;
        while u < 3 {
            t[0][u + 3 * v] = mul(G1[u], G1[v]);
            t[1][u + 3 * v] = mul(W1[u], G1[v]);
            t[2][u + 3 * v] = mul(W1[u], W1[v]);
            u += 1;
        }
        v += 1;
    }
    t
};

/// Weight of direction `q` as a rational.
const fn weight(q: usize) -> Ratio {
    mul(
        mul(W1[(C[q][0] + 1) as usize], W1[(C[q][1] + 1) as usize]),
        W1[(C[q][2] + 1) as usize],
    )
}

/// Lattice constants in the number type `R`.
#[derive(Clone, Debug)]
pub struct Lattice<R> {
    /// Weights `w_q`.
    pub w: [R; Q],
    /// One-dimensional weights `[1/6, 2/3, 1/6]`.
    pub w1: [R; 3],
    /// Transform constants `K`, indexed like [`LINES`].
    pub k: [[R; 9]; 3],
    /// 1/2.
    pub half: R,
    /// 1/3.
    pub third: R,
    /// 2/3.
    pub two_thirds: R,
    /// 4/3.
    pub four_thirds: R,
    /// 1/9.
    pub ninth: R,
    /// 2/9.
    pub two_ninths: R,
    /// 1/27.
    pub one_27th: R,
}

impl<R: Real> Lattice<R> {
    /// Builds the constants.
    pub fn new() -> Self {
        let r = |(n, d): Ratio| R::from_ratio(n, d);
        let mut w = [R::zero(); Q];
        for (q, wq) in w.iter_mut().enumerate() {
            *wq = r(weight(q));
        }
        Lattice {
            w,
            w1: W1.map(r),
            k: LINE_K.map(|pass| pass.map(r)),
            half: R::from_ratio(1, 2),
            third: R::from_ratio(1, 3),
            two_thirds: R::from_ratio(2, 3),
            four_thirds: R::from_ratio(4, 3),
            ninth: R::from_ratio(1, 9),
            two_ninths: R::from_ratio(2, 9),
            one_27th: R::from_ratio(1, 27),
        }
    }
}

impl<R: Real> Default for Lattice<R> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_match_lbm_core() {
        let lat = Lattice::<f64>::new();
        assert_eq!(lat.w, lbm_core::W);
    }

    #[test]
    fn lines_cover_every_position_once_per_pass() {
        for pass in LINES {
            let mut seen = [false; Q];
            for line in pass {
                for p in line {
                    assert!(!seen[p]);
                    seen[p] = true;
                }
            }
            assert!(seen.iter().all(|&s| s));
        }
        // After the three inverse passes the array index is the direction number.
        for (q, c) in C.iter().enumerate() {
            assert_eq!(
                mi(
                    (c[0] + 1) as usize,
                    (c[1] + 1) as usize,
                    (c[2] + 1) as usize
                ),
                q
            );
        }
    }
}
