//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::f64::consts::PI;

use lbm_init::reconstruct::{self, Model, Rates};
use lbm_init::{Target, Topology};
use lbm_ref::{Params, Sim};

pub mod files;

pub const CS: f64 = 0.577_350_269_189_625_8; // 1 / sqrt(3)

/// Collision parameters of air (`r_zeta = 0.6`) without the subgrid model.
pub fn params(nu: f64, sigma: f64) -> Params<f64> {
    Params {
        c_wale: 0.0,
        sigma,
        ..Params::new(nu, 0.6)
    }
}

/// Relaxation rates the collision uses for `par` when the subgrid viscosity is zero.
pub fn rates_of(par: &Params<f64>) -> Rates {
    Rates::new(par.nu, par.bulk_ratio, par.omega2, 0.0)
}

/// The reconstruction model that matches the collision parameters of a simulator.
pub fn model_of(par: &Params<f64>) -> Model {
    Model {
        nu: par.nu,
        bulk_ratio: par.bulk_ratio,
        omega2: par.omega2,
        c_wale: par.c_wale,
        accel: [0.0; 3],
    }
}

/// The macroscopic values of `flow` at the cell centres of `target` (an `n`-cell box).
pub fn flow_macros(flow: Flow, n: usize, target: &Target) -> Vec<[f64; 4]> {
    (0..target.len())
        .map(|i| {
            let c = target.center(i);
            let (rho, u) = flow.state(n, [c[0] / target.dx, c[1] / target.dx, c[2] / target.dx]);
            [rho - 1.0, u[0], u[1], u[2]]
        })
        .collect()
}

/// A simulator whose populations are rebuilt from the given macroscopic values, with the
/// reconstruction or with the equilibrium only.
pub fn sim_from_macros(
    n: [usize; 3],
    mac: &[[f64; 4]],
    par: Params<f64>,
    equilibrium_only: bool,
) -> Sim<f64> {
    let mut sim = Sim::<f64>::new(n[0], n[1], n[2], par).unwrap();
    let target = box_target(&sim);
    let topo = target.topology().unwrap();
    let f = reconstruct::field(&target, &topo, mac, &model_of(&par), equilibrium_only);
    sim.populations_mut().copy_from_slice(&f);
    sim
}

/// The periodic box of a simulator as a target with unit cells.
pub fn box_target(sim: &Sim<f64>) -> Target {
    Target::dense_box(sim.dims(), [0.0; 3], 1.0, [true; 3])
}

/// Density and velocity of a smooth periodic flow at the cell centre `(x, y, z)` (cell
/// units) of an `n`-cell box.
#[derive(Clone, Copy, Debug)]
pub enum Flow {
    /// Two-dimensional Taylor-Green vortex of amplitude `u0` on the uniform flow `base`.
    TaylorGreen { u0: f64, base: [f64; 3] },
    /// Three-dimensional Taylor-Green vortex of amplitude `u0` on the uniform flow `base`.
    TaylorGreen3d { u0: f64, base: [f64; 3] },
    /// Shear wave `u_y = eps sin(k x)` on the uniform flow `base`.
    Shear { eps: f64, base: [f64; 3] },
    /// Shear wave along the space diagonal, `u = base + eps (1, -2, 1) sin(k (x + y + z))`:
    /// an exact solution with every component of the velocity gradient.
    Oblique { eps: f64, base: [f64; 3] },
    /// Right-running plane sound wave along x of density amplitude `eps` on the flow `base`.
    Sound { eps: f64, base: [f64; 3] },
}

impl Flow {
    pub fn state(&self, n: usize, p: [f64; 3]) -> (f64, [f64; 3]) {
        let k = 2.0 * PI / n as f64;
        let (x, y, z) = (k * p[0], k * p[1], k * p[2]);
        match *self {
            Flow::TaylorGreen { u0, base } => {
                let pr = 0.25 * u0 * u0 * ((2.0 * x).cos() + (2.0 * y).cos());
                (
                    1.0 + 3.0 * pr,
                    [
                        base[0] + u0 * x.sin() * y.cos(),
                        base[1] - u0 * x.cos() * y.sin(),
                        base[2],
                    ],
                )
            }
            Flow::TaylorGreen3d { u0, base } => {
                let pr =
                    u0 * u0 / 16.0 * ((2.0 * x).cos() + (2.0 * y).cos()) * ((2.0 * z).cos() + 2.0);
                (
                    1.0 + 3.0 * pr,
                    [
                        base[0] + u0 * x.sin() * y.cos() * z.cos(),
                        base[1] - u0 * x.cos() * y.sin() * z.cos(),
                        base[2],
                    ],
                )
            }
            Flow::Shear { eps, base } => (1.0, [base[0], base[1] + eps * x.sin(), base[2]]),
            Flow::Oblique { eps, base } => {
                let s = eps * (x + y + z).sin();
                (1.0, [base[0] + s, base[1] - 2.0 * s, base[2] + s])
            }
            Flow::Sound { eps, base } => {
                let s = eps * x.sin();
                (1.0 + s, [base[0] + CS * s, base[1], base[2]])
            }
        }
    }
}

/// A simulator holding the equilibrium of `flow` at the cell centres.
pub fn sim_from_flow(n: [usize; 3], flow: Flow, par: Params<f64>) -> Sim<f64> {
    let mut sim = Sim::<f64>::new(n[0], n[1], n[2], par).unwrap();
    sim.set_equilibrium(|x, y, z| {
        flow.state(n[0], [x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5])
    });
    sim
}

/// Non-equilibrium second moments of every cell of the simulator.
pub fn sim_stress(sim: &Sim<f64>) -> Vec<[f64; 6]> {
    sim.populations()
        .iter()
        .map(|f| reconstruct::moments(f, &[0.0; 3]).2)
        .collect()
}

/// The stored stress the reconstruction formula gives for the simulator's current density
/// and velocity, with gradients taken on the grid; with `fd` the finite-difference stress
/// of the collision spec instead.
pub fn formula_stress(sim: &Sim<f64>, target: &Target, topo: &Topology, fd: bool) -> Vec<[f64; 6]> {
    let mac = sim.macroscopic();
    let grads = target.gradients(topo, &mac);
    let rates = rates_of(sim.params());
    mac.iter()
        .zip(&grads)
        .map(|(m, g)| {
            let u = [m[1], m[2], m[3]];
            if fd {
                reconstruct::fd_stress(1.0 + m[0], &u, g, &rates)
            } else {
                reconstruct::stored_stress(1.0 + m[0], &u, g, &rates)
            }
        })
        .collect()
}

/// Largest absolute value of the listed components over all cells.
pub fn max_abs(n: &[[f64; 6]], comps: &[usize]) -> f64 {
    n.iter()
        .flat_map(|v| comps.iter().map(move |&k| v[k].abs()))
        .fold(0.0, f64::max)
}

/// Largest difference of the listed components over all cells.
pub fn max_diff(a: &[[f64; 6]], b: &[[f64; 6]], comps: &[usize]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| comps.iter().map(move |&k| (x[k] - y[k]).abs()))
        .fold(0.0, f64::max)
}

/// Kinetic energy `sum rho |u|^2 / 2` over the cells.
pub fn kinetic_energy(mac: &[[f64; 4]]) -> f64 {
    mac.iter()
        .map(|m| 0.5 * (1.0 + m[0]) * (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]))
        .sum()
}

/// SplitMix64: small deterministic generator, so the tests need no dependency.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }
}

/// A fresh, empty directory for one test, below the build directory.
pub fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("lbm-init")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    dir
}
