//! Linear stability of a state that is invariant under translation along periodic axes.
//!
//! The step is linearised by central differences around the state. Because the state and
//! the step are invariant under translation along the chosen axes, the linear map is a
//! convolution along them: a disturbance in one column answers in the columns at offsets
//! -2 to +2 (gradient stencil plus streaming). For a disturbance `g exp(i k x)` the step
//! acts on `g` as the matrix `L(k) = sum_d L_d exp(-i k d)`, whose eigenvalues are the
//! amplification factors per step of the modes with that wavenumber.

use lbm_core::Q;

use crate::linalg::{C64, CMat, eigenvalues, eigenvector};
use crate::sim::Stepper;

/// The blocks `L_d` of a linearised step.
pub struct Linearised {
    /// Axes along which the state is translation invariant.
    pub axes: Vec<usize>,
    /// Dimensions of the unit: the box with the Bloch axes collapsed to one cell.
    pub unit_dims: [usize; 3],
    /// Order of the matrices: cells of the unit times 27.
    pub order: usize,
    /// `(offset per Bloch axis, row-major real matrix of order `order`)`.
    blocks: Vec<(Vec<i32>, Vec<f64>)>,
    /// `max |step(state) - state|`: zero to rounding when the state is a fixed point.
    pub residual: f64,
    /// Largest response found outside the offsets -2..=2 (must be zero).
    pub leak: f64,
}

/// Linearises one step of `sim` around its current state. Every axis in `axes` must be
/// periodic with at least 5 cells and the state must not vary along it. The state of `sim`
/// is restored afterwards.
pub fn linearise<S: Stepper>(sim: &mut S, axes: &[usize], eps: f64) -> Linearised {
    let dims = sim.dims();
    for &a in axes {
        assert!(dims[a] >= 5, "a Bloch axis needs at least 5 cells");
    }
    let base: Vec<[f64; Q]> = sim.pops().to_vec();
    let index = |p: [usize; 3]| p[0] + dims[0] * (p[1] + dims[1] * p[2]);

    sim.advance();
    let mut residual = 0.0f64;
    for (a, b) in sim.pops().iter().zip(&base) {
        for q in 0..Q {
            residual = residual.max((a[q] - b[q]).abs());
        }
    }

    let mut unit_dims = dims;
    for &a in axes {
        unit_dims[a] = 1;
    }
    let unit_cells = unit_dims[0] * unit_dims[1] * unit_dims[2];
    let order = unit_cells * Q;
    // Position of unit cell `u` in the column at Bloch coordinates `col`.
    let place = |u: usize, col: &[usize]| -> usize {
        let mut p = [
            u % unit_dims[0],
            (u / unit_dims[0]) % unit_dims[1],
            u / (unit_dims[0] * unit_dims[1]),
        ];
        for (k, &a) in axes.iter().enumerate() {
            p[a] = col[k];
        }
        index(p)
    };

    let n_off = 5usize.pow(axes.len() as u32);
    let offset = |o: usize| -> Vec<i32> {
        (0..axes.len())
            .map(|k| ((o / 5usize.pow(k as u32)) % 5) as i32 - 2)
            .collect()
    };
    let mut blocks: Vec<(Vec<i32>, Vec<f64>)> = (0..n_off)
        .map(|o| (offset(o), vec![0.0; order * order]))
        .collect();
    let origin: Vec<usize> = axes.iter().map(|_| 2).collect();
    let mut leak = 0.0f64;
    let mut plus = base.clone();
    for u in 0..unit_cells {
        let cell = place(u, &origin);
        for q in 0..Q {
            let col = u * Q + q;
            sim.pops_mut().copy_from_slice(&base);
            sim.pops_mut()[cell][q] += eps;
            sim.advance();
            plus.copy_from_slice(sim.pops());
            sim.pops_mut().copy_from_slice(&base);
            sim.pops_mut()[cell][q] -= eps;
            sim.advance();
            let minus = sim.pops();
            let mut seen = 0.0f64;
            for (d, block) in blocks.iter_mut() {
                let at: Vec<usize> = d.iter().map(|v| (2 + v) as usize).collect();
                for v in 0..unit_cells {
                    let c = place(v, &at);
                    for r in 0..Q {
                        let val = (plus[c][r] - minus[c][r]) / (2.0 * eps);
                        block[(v * Q + r) * order + col] = val;
                        seen = seen.max(val.abs());
                    }
                }
            }
            let mut all = 0.0f64;
            for (a, b) in plus.iter().zip(minus) {
                for r in 0..Q {
                    all = all.max(((a[r] - b[r]) / (2.0 * eps)).abs());
                }
            }
            if all > seen {
                leak = leak.max(all);
            }
        }
    }
    sim.pops_mut().copy_from_slice(&base);
    Linearised {
        axes: axes.to_vec(),
        unit_dims,
        order,
        blocks,
        residual,
        leak,
    }
}

/// One mode: amplification factor per step and, when requested, its shape.
#[derive(Clone, Debug)]
pub struct Mode {
    /// Amplification factor per step.
    pub lambda: C64,
    /// The eigenvector: 27 values per unit cell.
    pub shape: Vec<C64>,
}

impl Mode {
    /// Growth rate per step, `ln |lambda|`.
    pub fn rate(&self) -> f64 {
        self.lambda.abs().ln()
    }
}

impl Linearised {
    /// The matrix `L(k)` for the wavenumbers `k` (radians per cell, one per Bloch axis).
    pub fn symbol(&self, k: &[f64]) -> CMat {
        assert_eq!(k.len(), self.axes.len());
        let n = self.order;
        let mut m = CMat::zeros(n);
        for (d, block) in &self.blocks {
            let phase: f64 = d.iter().zip(k).map(|(d, k)| -f64::from(*d) * k).sum();
            let e = C64::cis(phase);
            for i in 0..n {
                for j in 0..n {
                    let v = block[i * n + j];
                    if v != 0.0 {
                        let t = m.get(i, j) + e.scale(v);
                        *m.at(i, j) = t;
                    }
                }
            }
        }
        m
    }

    /// All amplification factors at wavenumber `k`, sorted by decreasing modulus.
    pub fn spectrum(&self, k: &[f64]) -> Vec<C64> {
        let mut e = eigenvalues(&self.symbol(k)).expect("QR iteration converges");
        e.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
        e
    }

    /// The amplification factor of largest modulus at wavenumber `k`.
    pub fn leading(&self, k: &[f64]) -> C64 {
        self.spectrum(k)[0]
    }

    /// The mode whose amplification factor is nearest to `lambda` at wavenumber `k`.
    pub fn mode(&self, k: &[f64], lambda: C64) -> Mode {
        let (shape, rq, _) = eigenvector(&self.symbol(k), lambda);
        Mode { lambda: rq, shape }
    }
}

/// Moments of the shape of a mode in one unit cell: density, momentum and the six second
/// moments (xx, yy, zz, xy, xz, yz) of the population disturbance.
pub fn cell_moments(shape: &[C64], cell: usize) -> (C64, [C64; 3], [C64; 6]) {
    use lbm_core::C;
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    let f = &shape[cell * Q..(cell + 1) * Q];
    let mut rho = C64::ZERO;
    let mut j = [C64::ZERO; 3];
    let mut p = [C64::ZERO; 6];
    for q in 0..Q {
        rho = rho + f[q];
        for a in 0..3 {
            j[a] = j[a] + f[q].scale(f64::from(C[q][a]));
        }
        for (k, (a, b)) in PAIRS.iter().enumerate() {
            p[k] = p[k] + f[q].scale(f64::from(C[q][*a] * C[q][*b]));
        }
    }
    (rho, j, p)
}
