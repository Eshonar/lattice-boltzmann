//! Weighted least-squares fit of a polynomial to scattered values, evaluated at the origin.
//!
//! The moving-least-squares interpolant at a target is the constant term of the polynomial
//! fitted to the neighbours with weights that fall to zero at the edge of the support. The
//! fit is solved by Householder QR with column pivoting, and columns that the neighbours do
//! not determine (all points in a plane, on a line, too few points) are dropped, so the
//! same code serves three-dimensional, planar and degenerate point sets.

/// Number of basis functions of a polynomial of the given degree in three variables.
pub const fn basis_len(degree: u8) -> usize {
    match degree {
        0 => 1,
        1 => 4,
        _ => 10,
    }
}

/// Relative size of a diagonal entry of `R` below which a column counts as undetermined.
const RANK_TOLERANCE: f64 = 1e-7;

/// Compactly supported weight of Wendland (C2): 1 at `q = 0`, 0 for `q >= 1`.
pub fn wendland(q: f64) -> f64 {
    if q >= 1.0 {
        0.0
    } else {
        let t = 1.0 - q;
        let t2 = t * t;
        t2 * t2 * (4.0 * q + 1.0)
    }
}

/// Working storage of [`Fit::solve`], reused between targets.
#[derive(Default)]
pub struct Fit {
    /// Weighted basis matrix, row-major `rows x cols`.
    a: Vec<f64>,
    /// Weighted right-hand sides, row-major `rows x values`.
    b: Vec<f64>,
    rows: usize,
    cols: usize,
    values: usize,
}

impl Fit {
    /// Starts a fit of a polynomial of `degree` to tuples of `values` numbers.
    pub fn begin(&mut self, degree: u8, values: usize) {
        self.a.clear();
        self.b.clear();
        self.rows = 0;
        self.cols = basis_len(degree);
        self.values = values;
    }

    /// Adds a point at position `xi` (relative to the evaluation point, scaled so that the
    /// support has radius about 1) with weight `w` and the given values.
    pub fn push(&mut self, xi: &[f64; 3], w: f64, values: &[f64]) {
        debug_assert_eq!(values.len(), self.values);
        let s = w.sqrt();
        let [x, y, z] = *xi;
        let basis = [1.0, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z];
        self.a.extend(basis[..self.cols].iter().map(|v| s * v));
        self.b.extend(values.iter().map(|v| s * v));
        self.rows += 1;
    }

    /// Number of points added.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Solves the fit and writes the value of each fitted polynomial at the origin to
    /// `out`. Returns the number of basis functions the points determined, or 0 when there
    /// are no points with positive weight (`out` is then left unchanged).
    pub fn solve(&mut self, out: &mut [f64]) -> usize {
        let (m, n, nv) = (self.rows, self.cols, self.values);
        debug_assert_eq!(out.len(), nv);
        let a = &mut self.a;
        let b = &mut self.b;
        let mut perm = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut norm2 = [0.0f64; 10];
        for r in 0..m {
            for c in 0..n {
                norm2[c] += a[r * n + c] * a[r * n + c];
            }
        }
        if norm2[0] <= 0.0 {
            return 0;
        }
        let mut diag = [0.0f64; 10];
        let mut rank = 0;
        let steps = n.min(m);
        for k in 0..steps {
            // The constant column is always the first pivot; after it, the largest.
            let mut pivot = k;
            if k > 0 {
                for c in k + 1..n {
                    if norm2[c] > norm2[pivot] {
                        pivot = c;
                    }
                }
            }
            if pivot != k {
                for r in 0..m {
                    a.swap(r * n + k, r * n + pivot);
                }
                perm.swap(k, pivot);
                norm2.swap(k, pivot);
            }
            // Householder vector of column k below the diagonal.
            let mut alpha = 0.0;
            for r in k..m {
                alpha += a[r * n + k] * a[r * n + k];
            }
            let alpha = alpha.sqrt();
            if k > 0 && alpha <= RANK_TOLERANCE * diag[0].abs() {
                break;
            }
            if alpha == 0.0 {
                break;
            }
            let akk = a[k * n + k];
            let beta = if akk >= 0.0 { -alpha } else { alpha };
            let v0 = akk - beta;
            // v = (v0, a[k+1.., k]); H = I - 2 v v^T / (v^T v), v^T v = -2 beta v0
            let scale = 1.0 / (-beta * v0);
            for c in k + 1..n {
                let mut dot = v0 * a[k * n + c];
                for r in k + 1..m {
                    dot += a[r * n + k] * a[r * n + c];
                }
                let f = dot * scale;
                a[k * n + c] -= f * v0;
                for r in k + 1..m {
                    a[r * n + c] -= f * a[r * n + k];
                }
            }
            for c in 0..nv {
                let mut dot = v0 * b[k * nv + c];
                for r in k + 1..m {
                    dot += a[r * n + k] * b[r * nv + c];
                }
                let f = dot * scale;
                b[k * nv + c] -= f * v0;
                for r in k + 1..m {
                    b[r * nv + c] -= f * a[r * n + k];
                }
            }
            diag[k] = beta;
            rank = k + 1;
            // Norms of the remaining columns without their part along row k.
            for c in k + 1..n {
                norm2[c] = 0.0;
                for r in k + 1..m {
                    norm2[c] += a[r * n + c] * a[r * n + c];
                }
            }
        }
        // Back substitution on the leading rank x rank triangle; dropped columns get zero.
        let mut coef = [0.0f64; 10];
        for (v, value) in out.iter_mut().enumerate() {
            for k in (0..rank).rev() {
                let mut s = b[k * nv + v];
                for c in k + 1..rank {
                    s -= a[k * n + c] * coef[c];
                }
                coef[k] = s / diag[k];
            }
            // The constant column was never moved from position 0.
            debug_assert_eq!(perm[0], 0);
            *value = coef[0];
        }
        rank
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            2.0 * (((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64) - 1.0
        }
    }

    fn quadratic(p: &[f64; 3]) -> f64 {
        let [x, y, z] = *p;
        0.7 - 0.3 * x + 0.2 * y + 0.9 * z + 0.4 * x * x - 0.6 * y * y + 0.1 * z * z + 0.5 * x * y
            - 0.2 * x * z
            + 0.3 * y * z
    }

    #[test]
    fn quadratics_are_reproduced_from_scattered_points() {
        let mut rng = Rng(3);
        let mut fit = Fit::default();
        let center = [0.3, -0.2, 0.1];
        fit.begin(2, 2);
        for _ in 0..30 {
            let xi = [rng.uniform(), rng.uniform(), rng.uniform()];
            let p = [center[0] + xi[0], center[1] + xi[1], center[2] + xi[2]];
            let r = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt() / 1.8;
            fit.push(
                &xi,
                wendland(r),
                &[quadratic(&p), 2.0 * quadratic(&p) - 1.0],
            );
        }
        let mut out = [0.0; 2];
        let rank = fit.solve(&mut out);
        let want = quadratic(&center);
        println!(
            "rank {rank}, error {:.2e} and {:.2e} (tolerance 1e-13)",
            (out[0] - want).abs(),
            (out[1] - (2.0 * want - 1.0)).abs()
        );
        assert_eq!(rank, 10);
        assert!((out[0] - want).abs() < 1e-13);
        assert!((out[1] - (2.0 * want - 1.0)).abs() < 1e-13);
    }

    #[test]
    fn points_in_a_plane_or_on_a_line_drop_the_undetermined_columns() {
        let mut rng = Rng(5);
        let mut fit = Fit::default();
        // In the plane z = 0.4 the fit sees a quadratic in x and y only.
        fit.begin(2, 1);
        for _ in 0..30 {
            let xi = [rng.uniform(), rng.uniform(), 0.4];
            fit.push(&xi, 1.0, &[quadratic(&[xi[0], xi[1], 0.0])]);
        }
        let mut out = [0.0];
        let rank = fit.solve(&mut out);
        println!("plane: rank {rank}, error {:.2e}", (out[0] - 0.7).abs());
        assert_eq!(rank, 6);
        assert!((out[0] - 0.7).abs() < 1e-12);
        // On a line along x: a parabola.
        fit.begin(2, 1);
        for _ in 0..12 {
            let x = rng.uniform();
            fit.push(&[x, 0.25, -0.5], 1.0, &[1.0 + 2.0 * x - 3.0 * x * x]);
        }
        let rank = fit.solve(&mut out);
        println!("line: rank {rank}, error {:.2e}", (out[0] - 1.0).abs());
        assert_eq!(rank, 3);
        assert!((out[0] - 1.0).abs() < 1e-12);
        // One point: its value.
        fit.begin(2, 1);
        fit.push(&[0.3, 0.1, 0.2], 0.5, &[4.25]);
        assert_eq!(fit.solve(&mut out), 1);
        assert!((out[0] - 4.25).abs() < 1e-14);
        // No weight at all.
        fit.begin(1, 1);
        fit.push(&[0.3, 0.1, 0.2], 0.0, &[4.25]);
        assert_eq!(fit.solve(&mut out), 0);
    }

    #[test]
    fn degree_zero_is_the_weighted_mean() {
        let mut fit = Fit::default();
        fit.begin(0, 1);
        fit.push(&[0.1, 0.0, 0.0], 1.0, &[2.0]);
        fit.push(&[0.5, 0.0, 0.0], 3.0, &[6.0]);
        let mut out = [0.0];
        assert_eq!(fit.solve(&mut out), 1);
        assert!((out[0] - 5.0).abs() < 1e-14);
    }
}
