//! Linear stability of a uniform state (proposal section 9).
//!
//! The step of [`CompSim`] is linearised around a uniform equilibrium by central differences:
//! one cell of a periodic box with five cells per active axis is disturbed in each of its
//! unknowns (27 populations, the entropy variable when the entropy equation runs, and with
//! the total energy everywhere the stored energy), and
//! the answer of the cells at offsets -2..2 gives the blocks `L_d`. A disturbance
//! `g exp(i k x)` is multiplied per step by `L(k) = sum_d L_d exp(-i k d)`; the largest
//! modulus of its eigenvalues over a grid of wavenumbers is the amplification factor.
//!
//! Clipping of the semi-Lagrangian step is switched off for the linearisation: it is not
//! differentiable at a uniform state and can only reduce an amplitude.

use lbm_core::Q;
use lbm_stab::linalg::{C64, CMat, eigenvalues};

use crate::params::{CompParams, EnergyScheme};
use crate::sim::CompSim;
use crate::thermo::{energy_to_f64, energy_to_fix};

/// The linearised step.
pub struct LinearStep {
    /// Number of unknowns per cell.
    pub order: usize,
    /// Active axes (more than one cell).
    pub axes: [bool; 3],
    /// `(offset, row-major matrix)`.
    blocks: Vec<([i32; 3], Vec<f64>)>,
    /// `max |step(state) - state|` of the base state.
    pub residual: f64,
}

/// Result of a wavenumber scan.
#[derive(Clone, Copy, Debug)]
pub struct Growth {
    /// Largest `|lambda|` found.
    pub max_abs: f64,
    /// Wavenumber where it was found.
    pub k: [f64; 3],
}

/// Which unknowns a cell has besides its 27 populations.
#[derive(Clone, Copy)]
struct Unknowns {
    /// The entropy variable.
    entropy: bool,
    /// The stored total energy (spec 6.4).
    energy: bool,
}

impl Unknowns {
    fn order(self) -> usize {
        Q + usize::from(self.entropy) + usize::from(self.energy)
    }
}

fn state_of(sim: &mut CompSim, un: Unknowns) -> Vec<f64> {
    let mut v = Vec::with_capacity(sim.cells() * un.order());
    let (f, a) = (sim.populations().to_vec(), sim.entropy().to_vec());
    let e = sim.energy_state_mut().to_vec();
    for i in 0..f.len() {
        v.extend_from_slice(&f[i]);
        if un.entropy {
            v.push(a[i]);
        }
        if un.energy {
            v.push(energy_to_f64(e[i]));
        }
    }
    v
}

fn set_state(sim: &mut CompSim, v: &[f64], un: Unknowns) {
    let order = un.order();
    let cells = sim.cells();
    for i in 0..cells {
        let mut cell = [0.0; Q];
        cell.copy_from_slice(&v[i * order..i * order + Q]);
        sim.populations_mut()[i] = cell;
        let mut k = i * order + Q;
        if un.entropy {
            sim.entropy_mut()[i] = v[k];
            k += 1;
        }
        if un.energy {
            sim.energy_state_mut()[i] = energy_to_fix(v[k]);
        }
    }
}

/// Linearises one step around the uniform state `(rho, u, theta)`. `dims` gives the active
/// axes: 1 (inactive) or 5 cells.
pub fn linearise(
    par: &CompParams,
    dims: [usize; 3],
    rho: f64,
    u: [f64; 3],
    theta: f64,
) -> LinearStep {
    let mut par = *par;
    par.clip = false;
    let un = Unknowns {
        entropy: par.entropy && par.gamma != 1.0,
        // the dual scheme keeps no energy in a uniform state (the sensor is zero)
        energy: par.energy == EnergyScheme::Total && par.gamma != 1.0,
    };
    let order = un.order();
    for &n in &dims {
        assert!(n == 1 || n == 5, "use 1 or 5 cells per axis");
    }
    let mut sim = CompSim::new(dims[0], dims[1], dims[2], par);
    sim.set_state(|_, _, _| (rho, u, theta));
    if un.energy {
        // one step writes the stored energies
        sim.step();
    }
    let base = state_of(&mut sim, un);
    sim.step();
    let after = state_of(&mut sim, un);
    let residual = base
        .iter()
        .zip(&after)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let center = [dims[0] / 2, dims[1] / 2, dims[2] / 2];
    let ci = sim.index(center[0], center[1], center[2]);
    let cells = sim.cells();
    // blocks indexed by cell of the box (offset = cell - center)
    let mut cols: Vec<Vec<f64>> = vec![vec![0.0; order * order]; cells];
    for j in 0..order {
        let scale = if j < Q { 1.0 } else { theta.abs().max(1.0) };
        // 1e-6: the round-off of the difference is the machine precision over this step and
        // reaches the moduli of the conserved sums at k = 0, which are exactly 1 (report 4.1)
        let eps = 1e-6 * scale;
        let mut plus = base.clone();
        plus[ci * order + j] += eps;
        let mut minus = base.clone();
        minus[ci * order + j] -= eps;
        set_state(&mut sim, &plus, un);
        sim.step();
        let rp = state_of(&mut sim, un);
        set_state(&mut sim, &minus, un);
        sim.step();
        let rm = state_of(&mut sim, un);
        for (c, block) in cols.iter_mut().enumerate() {
            for i in 0..order {
                block[i * order + j] = (rp[c * order + i] - rm[c * order + i]) / (2.0 * eps);
            }
        }
    }
    let mut blocks = Vec::new();
    for (c, block) in cols.into_iter().enumerate() {
        if block.iter().all(|&v| v.abs() < 1e-14) {
            continue;
        }
        let xyz = sim.coords(c);
        let d = [0, 1, 2].map(|a| xyz[a] as i32 - center[a] as i32);
        blocks.push((d, block));
    }
    LinearStep {
        order,
        axes: dims.map(|n| n > 1),
        blocks,
        residual,
    }
}

impl LinearStep {
    /// `L(k)`.
    pub fn symbol(&self, k: [f64; 3]) -> CMat {
        let n = self.order;
        let mut m = CMat::zeros(n);
        for (d, block) in &self.blocks {
            let phase = -(k[0] * f64::from(d[0]) + k[1] * f64::from(d[1]) + k[2] * f64::from(d[2]));
            let e = C64::new(phase.cos(), phase.sin());
            for i in 0..n {
                for j in 0..n {
                    let v = block[i * n + j];
                    if v != 0.0 {
                        *m.at(i, j) = m.get(i, j) + e.scale(v);
                    }
                }
            }
        }
        m
    }

    /// Largest eigenvalue modulus of `L(k)`.
    pub fn amplification(&self, k: [f64; 3]) -> f64 {
        eigenvalues(&self.symbol(k))
            .map(|ev| ev.iter().fold(0.0f64, |m, z| m.max(z.abs())))
            .unwrap_or(f64::INFINITY)
    }

    /// Scan of `m` wavenumbers per active axis in `[0, 2 pi)`.
    pub fn scan(&self, m: usize) -> Growth {
        let ks: Vec<f64> = (0..m)
            .map(|i| 2.0 * std::f64::consts::PI * i as f64 / m as f64)
            .collect();
        let range = |a: usize| if self.axes[a] { ks.clone() } else { vec![0.0] };
        let mut best = Growth {
            max_abs: 0.0,
            k: [0.0; 3],
        };
        for &kz in &range(2) {
            for &ky in &range(1) {
                for &kx in &range(0) {
                    let g = self.amplification([kx, ky, kz]);
                    if g > best.max_abs {
                        best = Growth {
                            max_abs: g,
                            k: [kx, ky, kz],
                        };
                    }
                }
            }
        }
        best
    }
}
