//! Small dense complex linear algebra: eigenvalues of a general matrix by Hessenberg
//! reduction and the shifted QR iteration, and one eigenvector by inverse iteration.
//!
//! Written here because the workspace has no linear algebra dependency. The matrices of the
//! stability analysis have a few hundred to a thousand rows.

// The algorithms are stated with row and column indices, as in the textbooks.
#![allow(clippy::needless_range_loop)]

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl C64 {
    /// Zero.
    pub const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
    /// One.
    pub const ONE: C64 = C64 { re: 1.0, im: 0.0 };

    /// `re + i im`.
    pub const fn new(re: f64, im: f64) -> Self {
        C64 { re, im }
    }

    /// `exp(i phase)`.
    pub fn cis(phase: f64) -> Self {
        C64::new(phase.cos(), phase.sin())
    }

    /// Modulus.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Squared modulus.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Argument in `(-pi, pi]`.
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// Complex conjugate.
    pub fn conj(self) -> Self {
        C64::new(self.re, -self.im)
    }

    /// Product with a real number.
    pub fn scale(self, s: f64) -> Self {
        C64::new(self.re * s, self.im * s)
    }

    /// Principal square root.
    pub fn sqrt(self) -> Self {
        let r = self.abs();
        if r == 0.0 {
            return C64::ZERO;
        }
        let re = ((r + self.re) * 0.5).max(0.0).sqrt();
        let im = ((r - self.re) * 0.5).max(0.0).sqrt();
        C64::new(re, if self.im < 0.0 { -im } else { im })
    }
}

impl Add for C64 {
    type Output = C64;
    fn add(self, o: C64) -> C64 {
        C64::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for C64 {
    type Output = C64;
    fn sub(self, o: C64) -> C64 {
        C64::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for C64 {
    type Output = C64;
    fn mul(self, o: C64) -> C64 {
        C64::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Div for C64 {
    type Output = C64;
    fn div(self, o: C64) -> C64 {
        let d = o.norm_sqr();
        C64::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

impl Neg for C64 {
    type Output = C64;
    fn neg(self) -> C64 {
        C64::new(-self.re, -self.im)
    }
}

/// A square complex matrix in row-major order.
#[derive(Clone, Debug)]
pub struct CMat {
    n: usize,
    a: Vec<C64>,
}

impl CMat {
    /// The zero matrix of order `n`.
    pub fn zeros(n: usize) -> Self {
        CMat {
            n,
            a: vec![C64::ZERO; n * n],
        }
    }

    /// Order of the matrix.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Element `(i, j)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> C64 {
        self.a[i * self.n + j]
    }

    /// Mutable element `(i, j)`.
    #[inline]
    pub fn at(&mut self, i: usize, j: usize) -> &mut C64 {
        &mut self.a[i * self.n + j]
    }

    /// `A x`.
    pub fn apply(&self, x: &[C64]) -> Vec<C64> {
        (0..self.n)
            .map(|i| {
                let row = &self.a[i * self.n..(i + 1) * self.n];
                row.iter()
                    .zip(x)
                    .fold(C64::ZERO, |acc, (a, b)| acc + *a * *b)
            })
            .collect()
    }
}

/// Reduces `h` to upper Hessenberg form by Householder reflections (a similarity
/// transformation, so the eigenvalues are kept).
fn hessenberg(h: &mut CMat) {
    let n = h.n;
    if n < 3 {
        return;
    }
    let mut v = vec![C64::ZERO; n];
    for k in 0..n - 2 {
        let mut norm = 0.0;
        for i in k + 1..n {
            norm += h.get(i, k).norm_sqr();
        }
        let norm = norm.sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = h.get(k + 1, k);
        let phase = if x0.abs() == 0.0 {
            C64::ONE
        } else {
            x0.scale(1.0 / x0.abs())
        };
        let alpha = -phase.scale(norm);
        let mut vnorm = 0.0;
        for i in k + 1..n {
            v[i] = h.get(i, k);
            if i == k + 1 {
                v[i] = v[i] - alpha;
            }
            vnorm += v[i].norm_sqr();
        }
        let vnorm = vnorm.sqrt();
        if vnorm == 0.0 {
            continue;
        }
        for item in v.iter_mut().take(n).skip(k + 1) {
            *item = item.scale(1.0 / vnorm);
        }
        // A <- (I - 2 v v^H) A
        for j in k..n {
            let mut s = C64::ZERO;
            for i in k + 1..n {
                s = s + v[i].conj() * h.get(i, j);
            }
            let s = s.scale(2.0);
            for i in k + 1..n {
                let t = h.get(i, j) - v[i] * s;
                *h.at(i, j) = t;
            }
        }
        // A <- A (I - 2 v v^H)
        for i in 0..n {
            let mut s = C64::ZERO;
            for j in k + 1..n {
                s = s + h.get(i, j) * v[j];
            }
            let s = s.scale(2.0);
            for j in k + 1..n {
                let t = h.get(i, j) - s * v[j].conj();
                *h.at(i, j) = t;
            }
        }
        for i in k + 2..n {
            *h.at(i, k) = C64::ZERO;
        }
    }
}

/// All eigenvalues of a general complex matrix, in no particular order.
///
/// Returns `None` when the QR iteration does not converge (it did for every matrix of the
/// investigation).
pub fn eigenvalues(a: &CMat) -> Option<Vec<C64>> {
    let n = a.n;
    let mut h = a.clone();
    hessenberg(&mut h);
    let mut eig = vec![C64::ZERO; n];
    if n == 0 {
        return Some(eig);
    }
    let mut norm = 0.0f64;
    for v in &h.a {
        norm = norm.max(v.abs());
    }
    let eps = f64::EPSILON;
    let mut hi = n - 1;
    let mut iter = 0usize;
    let mut rot: Vec<(f64, C64)> = vec![(1.0, C64::ZERO); n];
    loop {
        // Find the active block l..=hi.
        let mut l = hi;
        while l > 0 {
            // Relative to the neighbouring diagonal, with a floor relative to the whole
            // matrix: the collision maps 17 of the 27 values of a cell to zero, so the
            // matrices here have large defective clusters at zero on which a purely
            // relative test never fires. The floor is a backward error of `eps |A|`.
            let scale = h.get(l - 1, l - 1).abs() + h.get(l, l).abs() + norm;
            if h.get(l, l - 1).abs() <= eps * scale {
                *h.at(l, l - 1) = C64::ZERO;
                break;
            }
            l -= 1;
        }
        if l == hi {
            eig[hi] = h.get(hi, hi);
            if hi == 0 {
                break;
            }
            hi -= 1;
            iter = 0;
            continue;
        }
        iter += 1;
        if iter > 400 {
            return None;
        }
        // Wilkinson shift: the eigenvalue of the trailing 2 x 2 block nearest to its last
        // diagonal element. Every tenth iteration an exceptional shift breaks cycles.
        let (p, q, r, s) = (
            h.get(hi - 1, hi - 1),
            h.get(hi - 1, hi),
            h.get(hi, hi - 1),
            h.get(hi, hi),
        );
        let mu = if iter.is_multiple_of(10) {
            s + C64::new(h.get(hi, hi - 1).abs(), 0.0)
        } else {
            let half_diff = (p - s).scale(0.5);
            let disc = (half_diff * half_diff + q * r).sqrt();
            let mean = (p + s).scale(0.5);
            let (e1, e2) = (mean + disc, mean - disc);
            if (e1 - s).abs() < (e2 - s).abs() {
                e1
            } else {
                e2
            }
        };
        // One explicit QR step on the active block: H - mu = Q R, H <- R Q + mu.
        for i in l..=hi {
            let t = h.get(i, i) - mu;
            *h.at(i, i) = t;
        }
        for k in l..hi {
            let (x, y) = (h.get(k, k), h.get(k + 1, k));
            let nrm = (x.norm_sqr() + y.norm_sqr()).sqrt();
            let (c, sn) = if nrm == 0.0 {
                (1.0, C64::ZERO)
            } else if x.abs() == 0.0 {
                (0.0, y.conj().scale(1.0 / nrm))
            } else {
                // [c, sn; -conj(sn), c] [x; y] = [r; 0] with c real.
                let c = x.abs() / nrm;
                let ph = x.scale(1.0 / x.abs());
                (c, (ph * y.conj()).scale(1.0 / nrm))
            };
            rot[k] = (c, sn);
            for j in k..=hi {
                let (a1, a2) = (h.get(k, j), h.get(k + 1, j));
                *h.at(k, j) = a1.scale(c) + sn * a2;
                *h.at(k + 1, j) = a2.scale(c) - sn.conj() * a1;
            }
        }
        for k in l..hi {
            let (c, sn) = rot[k];
            let top = (k + 2).min(hi);
            for i in l..=top {
                let (a1, a2) = (h.get(i, k), h.get(i, k + 1));
                *h.at(i, k) = a1.scale(c) + a2 * sn.conj();
                *h.at(i, k + 1) = a2.scale(c) - a1 * sn;
            }
        }
        for i in l..=hi {
            let t = h.get(i, i) + mu;
            *h.at(i, i) = t;
        }
    }
    Some(eig)
}

/// LU decomposition with partial pivoting, in place. Returns the row permutation.
fn lu(a: &mut CMat) -> Vec<usize> {
    let n = a.n;
    let mut perm: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut best = k;
        let mut big = a.get(k, k).abs();
        for i in k + 1..n {
            let v = a.get(i, k).abs();
            if v > big {
                big = v;
                best = i;
            }
        }
        if best != k {
            for j in 0..n {
                let t = a.get(k, j);
                *a.at(k, j) = a.get(best, j);
                *a.at(best, j) = t;
            }
            perm.swap(k, best);
        }
        let mut pivot = a.get(k, k);
        if pivot.abs() == 0.0 {
            // A singular shifted matrix is what inverse iteration wants; nudge the pivot.
            pivot = C64::new(1e-300, 0.0);
            *a.at(k, k) = pivot;
        }
        for i in k + 1..n {
            let m = a.get(i, k) / pivot;
            if m.abs() == 0.0 {
                continue;
            }
            *a.at(i, k) = m;
            for j in k + 1..n {
                let t = a.get(i, j) - m * a.get(k, j);
                *a.at(i, j) = t;
            }
        }
    }
    perm
}

fn lu_solve(lu: &CMat, perm: &[usize], b: &[C64]) -> Vec<C64> {
    let n = lu.n;
    let mut x: Vec<C64> = perm.iter().map(|&p| b[p]).collect();
    for i in 0..n {
        let mut s = x[i];
        for j in 0..i {
            s = s - lu.get(i, j) * x[j];
        }
        x[i] = s;
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in i + 1..n {
            s = s - lu.get(i, j) * x[j];
        }
        x[i] = s / lu.get(i, i);
    }
    x
}

/// The eigenvector of `a` for the eigenvalue nearest to `lambda`, by inverse iteration,
/// normalised to unit Euclidean norm. Returns the vector and the residual
/// `|A x - lambda' x|` with `lambda'` the Rayleigh quotient, which is also returned.
pub fn eigenvector(a: &CMat, lambda: C64) -> (Vec<C64>, C64, f64) {
    let n = a.n;
    let mut m = a.clone();
    // Shift slightly off the eigenvalue so the factorisation stays regular.
    let shift = lambda + C64::new(1e-10 * (1.0 + lambda.abs()), 0.0);
    for i in 0..n {
        let t = m.get(i, i) - shift;
        *m.at(i, i) = t;
    }
    let perm = lu(&mut m);
    let mut x: Vec<C64> = (0..n)
        .map(|i| C64::new(1.0 + (i as f64 * 0.37).sin(), (i as f64 * 0.91).cos()))
        .collect();
    let normalise = |x: &mut Vec<C64>| {
        let s = x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        for v in x.iter_mut() {
            *v = v.scale(1.0 / s);
        }
    };
    normalise(&mut x);
    for _ in 0..4 {
        x = lu_solve(&m, &perm, &x);
        normalise(&mut x);
    }
    let ax = a.apply(&x);
    let rq = x
        .iter()
        .zip(&ax)
        .fold(C64::ZERO, |acc, (xi, axi)| acc + xi.conj() * *axi);
    let res = ax
        .iter()
        .zip(&x)
        .map(|(axi, xi)| (*axi - rq * *xi).norm_sqr())
        .sum::<f64>()
        .sqrt();
    (x, rq, res)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    /// Eigenvalues of `S D S^-1` are the diagonal of `D`: build it from a random `S` and
    /// compare.
    #[test]
    fn eigenvalues_of_a_similarity_transform_of_a_diagonal_matrix() {
        let n = 60;
        let mut seed = 7;
        let d: Vec<C64> = (0..n)
            .map(|_| C64::new(rng(&mut seed), rng(&mut seed)))
            .collect();
        let mut s = CMat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                *s.at(i, j) = C64::new(rng(&mut seed), rng(&mut seed));
            }
            let t = s.get(i, i) + C64::new(4.0, 0.0);
            *s.at(i, i) = t;
        }
        // A = S D S^-1  <=>  A S = S D: solve column by column with the LU of S^T.
        let mut st = CMat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                *st.at(i, j) = s.get(j, i);
            }
        }
        let mut f = st.clone();
        let perm = lu(&mut f);
        let mut a = CMat::zeros(n);
        for i in 0..n {
            // row i of A solves S^T a_i = (S D)^T row i
            let rhs: Vec<C64> = (0..n).map(|j| s.get(i, j) * d[j]).collect();
            let row = lu_solve(&f, &perm, &rhs);
            for j in 0..n {
                *a.at(i, j) = row[j];
            }
        }
        let got = eigenvalues(&a).expect("converges");
        let mut worst = 0.0f64;
        for want in &d {
            let near = got
                .iter()
                .map(|g| (*g - *want).abs())
                .fold(f64::INFINITY, f64::min);
            worst = worst.max(near);
        }
        println!(
            "largest distance of an exact eigenvalue to the computed set: {worst:.2e} (limit 1e-10)"
        );
        assert!(worst < 1e-10);

        let target = d[3];
        let (x, rq, res) = eigenvector(&a, target);
        println!(
            "inverse iteration: |rayleigh - target| = {:.2e}, residual = {res:.2e} (limits 1e-9)",
            (rq - target).abs()
        );
        assert!((rq - target).abs() < 1e-9 && res < 1e-9);
        assert_eq!(x.len(), n);
    }

    #[test]
    fn complex_arithmetic() {
        let z = C64::new(3.0, -4.0);
        assert_eq!(z.abs(), 5.0);
        let r = z.sqrt();
        assert!(((r * r) - z).abs() < 1e-14);
        assert!(((z / z) - C64::ONE).abs() < 1e-15);
        assert!((C64::cis(std::f64::consts::PI) + C64::ONE).abs() < 1e-15);
    }
}
