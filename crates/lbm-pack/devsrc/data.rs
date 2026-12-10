//! Data sets of the study: the checkpoints under `runs/` and states made with the
//! reference stepper (fp64) and with the integer kernel (fixed point, 62 fraction bits).
//!
//! Included by the examples and the tests with `#[path]`; it is not part of the library
//! because it needs the reader, the mesh and the reference crates.
#![allow(dead_code)]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use lbm_core::{C, PATCH_CELLS, PATCH_N, Q};
use lbm_fxexp::intk::{IntGrad, IntKernel, Recip, V, to_fix};
use lbm_io::CheckpointReader;
use lbm_mesh::{Domain, Topology};
use lbm_ref::{Dd, Params, Sim};
use rayon::prelude::*;

/// Fraction bits of the fixed-point format of `docs/spec/fixedpoint.md`.
pub const FRAC: u32 = 62;

/// Number format of the 8-byte slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fp64,
    Fx62,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Fp64 => "fp64",
            Kind::Fx62 => "fx62",
        }
    }
}

/// One distribution buffer in the layout of `docs/spec/layout.md` with what a coder may
/// know about it.
pub struct State {
    pub name: String,
    pub kind: Kind,
    /// `P * 27 * 64` raw slots.
    pub f: Vec<u64>,
    /// `P * 64` cell flags.
    pub flags: Vec<u8>,
    /// `P * 27` neighbour table, -1 where there is none.
    pub nbr: Vec<i32>,
    /// Patch coordinates.
    pub coords: Vec<[u32; 3]>,
    /// Size of the checkpoint file the state came from; 0 for a state made here.
    pub file_bytes: u64,
}

impl State {
    pub fn patches(&self) -> usize {
        self.flags.len() / PATCH_CELLS
    }

    pub fn f_bytes(&self) -> u64 {
        self.f.len() as u64 * 8
    }

    /// Number of fluid cells.
    pub fn fluid_cells(&self) -> usize {
        self.flags.iter().filter(|f| **f == 0).count()
    }

    /// The same state with only the patches that hold at least one fluid cell, in the same
    /// order. The neighbour table is renumbered.
    pub fn fluid_patches(&self) -> State {
        let p = self.patches();
        let keep: Vec<bool> = (0..p)
            .map(|i| {
                self.flags[i * PATCH_CELLS..(i + 1) * PATCH_CELLS]
                    .iter()
                    .any(|f| *f == 0)
            })
            .collect();
        let mut new_index = vec![-1i32; p];
        let mut n = 0;
        for i in 0..p {
            if keep[i] {
                new_index[i] = n;
                n += 1;
            }
        }
        let per = Q * PATCH_CELLS;
        let mut f = Vec::with_capacity(n as usize * per);
        let mut flags = Vec::with_capacity(n as usize * PATCH_CELLS);
        let mut nbr = Vec::with_capacity(n as usize * 27);
        let mut coords = Vec::with_capacity(n as usize);
        for i in 0..p {
            if !keep[i] {
                continue;
            }
            f.extend_from_slice(&self.f[i * per..(i + 1) * per]);
            flags.extend_from_slice(&self.flags[i * PATCH_CELLS..(i + 1) * PATCH_CELLS]);
            nbr.extend(
                self.nbr[i * 27..(i + 1) * 27]
                    .iter()
                    .map(|&j| if j < 0 { -1 } else { new_index[j as usize] }),
            );
            coords.push(self.coords[i]);
        }
        State {
            name: format!("{} (fluid patches)", self.name),
            kind: self.kind,
            f,
            flags,
            nbr,
            coords,
            file_bytes: 0,
        }
    }

    /// The fp64 state converted to fixed point by `to_fix` of `docs/spec/fixedpoint.md`
    /// section 10.
    pub fn to_fixed(&self) -> State {
        assert_eq!(self.kind, Kind::Fp64);
        let f = self
            .f
            .par_iter()
            .map(|&b| to_fix(f64::from_bits(b), FRAC).expect("value in range") as u64)
            .collect();
        State {
            name: format!("{} -> fx62", self.name),
            kind: Kind::Fx62,
            f,
            flags: self.flags.clone(),
            nbr: self.nbr.clone(),
            coords: self.coords.clone(),
            file_bytes: 0,
        }
    }

    /// [`State::to_fixed`] with the bits below the rounding of the fp64 value filled from a
    /// generator. A value of size `2^e` with `e > -10` has `e + 10` zero bits at its low
    /// end after the conversion, which a state advanced by the integer kernel does not
    /// have; this fills them the way integer rounding would.
    pub fn to_fixed_dithered(&self) -> State {
        let mut s = self.to_fixed();
        s.name = format!("{} -> fx62 (dither)", self.name);
        s.f.par_iter_mut().enumerate().for_each(|(i, v)| {
            let x = *v as i64;
            if x == 0 {
                return;
            }
            let mag = 64 - x.unsigned_abs().leading_zeros();
            // fp64 keeps 53 significant bits.
            if mag > 53 {
                let free = mag - 53;
                let r = splitmix(i as u64 ^ 0x9e37_79b9_7f4a_7c15);
                let mask = (1u64 << free) - 1;
                *v = (*v & !mask) | (r & mask);
            }
        });
        s
    }
}

/// SplitMix64: one well-mixed word per input.
pub fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Root of the repository.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

/// Reads level 0 of a solver checkpoint.
pub fn load_checkpoint(path: &Path) -> Result<State, String> {
    let mut reader = CheckpointReader::open(path).map_err(|e| e.to_string())?;
    let meta = reader.meta().clone();
    let kind = match meta["storage"]["format"].as_str() {
        Some("fp64") => Kind::Fp64,
        Some("fx64") if meta["storage"]["frac_bits"] == 62 => Kind::Fx62,
        other => return Err(format!("unknown storage {other:?}")),
    };
    if meta["levels"] != 1 {
        return Err(format!("{} levels, expected 1", meta["levels"]));
    }
    let f: Vec<u64> = reader.read_vec("level0/f").map_err(|e| e.to_string())?;
    let flags: Vec<u8> = reader.read_vec("level0/flags").map_err(|e| e.to_string())?;
    let topo_bytes: Vec<u8> = reader.read_vec("topology").map_err(|e| e.to_string())?;
    let topo = Topology::from_bytes(&topo_bytes).map_err(|e| e.to_string())?;
    let p = topo.num_patches();
    if f.len() != p * Q * PATCH_CELLS || flags.len() != p * PATCH_CELLS {
        return Err("section sizes do not match the topology".into());
    }
    let coords = (0..p as u32).map(|i| topo.key(i).coords).collect();
    let name = path
        .parent()
        .and_then(|d| d.parent())
        .and_then(|d| d.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(State {
        name,
        kind,
        f,
        flags,
        nbr: topo.nbr().to_vec(),
        coords,
        file_bytes: reader.info().bytes,
    })
}

/// Newest checkpoint of every run directory under `runs/`, smallest first. Runs whose name
/// starts with `cavity2d` are one patch thick and periodic across it.
pub fn checkpoint_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(dirs) = std::fs::read_dir(repo_root().join("runs")) else {
        return out;
    };
    for dir in dirs.flatten() {
        let chk = dir.path().join("checkpoints");
        let Ok(files) = std::fs::read_dir(&chk) else {
            continue;
        };
        let mut newest: Option<PathBuf> = None;
        for f in files.flatten() {
            let p = f.path();
            if p.extension().is_some_and(|e| e == "chk")
                && newest
                    .as_ref()
                    .is_none_or(|n| p.file_name() > n.file_name())
            {
                newest = Some(p);
            }
        }
        out.extend(newest);
    }
    out.sort_by_key(|p| {
        (
            std::fs::metadata(p).map(|m| m.len()).unwrap_or(0),
            p.clone(),
        )
    });
    out
}

/// A periodic box of `n` cells per axis (multiples of 4) as patches in Morton order.
pub struct Box3 {
    pub n: [usize; 3],
    pub topo: Topology,
}

impl Box3 {
    pub fn new(n: [usize; 3]) -> Self {
        assert!(n.iter().all(|v| v % PATCH_N == 0 && *v > 0));
        let domain = Domain::new(n.map(|v| (v / PATCH_N) as u32), [true; 3]).expect("domain");
        Box3 {
            n,
            topo: Topology::uniform(domain).expect("topology"),
        }
    }

    pub fn cells(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    /// Moves per-cell values of the dense box (`x + nx * (y + ny * z)`) into the patch
    /// layout.
    pub fn to_state(&self, name: &str, kind: Kind, cells: &[[u64; Q]]) -> State {
        let p = self.topo.num_patches();
        let mut f = vec![0u64; p * Q * PATCH_CELLS];
        let coords: Vec<[u32; 3]> = (0..p as u32).map(|i| self.topo.key(i).coords).collect();
        f.par_chunks_mut(Q * PATCH_CELLS)
            .enumerate()
            .for_each(|(i, out)| {
                let o = coords[i].map(|c| c as usize * PATCH_N);
                for c in 0..PATCH_CELLS {
                    let [x, y, z] = lbm_core::cell_coords(c);
                    let cell = (o[0] + x) + self.n[0] * ((o[1] + y) + self.n[1] * (o[2] + z));
                    for q in 0..Q {
                        out[q * PATCH_CELLS + c] = cells[cell][q];
                    }
                }
            });
        State {
            name: name.to_string(),
            kind,
            f,
            flags: vec![0u8; p * PATCH_CELLS],
            nbr: self.topo.nbr().to_vec(),
            coords,
            file_bytes: 0,
        }
    }
}

/// Density deviation and velocity of an initial state at the cell `(x, y, z)`.
pub type Field = dyn Fn(f64, f64, f64) -> (f64, [f64; 3]) + Sync;

const CS: f64 = 0.577_350_269_189_625_8;

/// Sum of three plane sound waves of relative density amplitude `amp` in a medium moving
/// with `flow`.
pub fn sound(n: [usize; 3], amp: f64, flow: [f64; 3]) -> impl Fn(f64, f64, f64) -> (f64, [f64; 3]) {
    // Integer wave vectors in periods of the box.
    let waves: [[f64; 3]; 3] = [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 1.0, 2.0]];
    move |x, y, z| {
        let mut drho = 0.0;
        let mut u = flow;
        for (i, w) in waves.iter().enumerate() {
            let k = [
                2.0 * PI * w[0] / n[0] as f64,
                2.0 * PI * w[1] / n[1] as f64,
                2.0 * PI * w[2] / n[2] as f64,
            ];
            let kn = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
            let s = amp * (k[0] * x + k[1] * y + k[2] * z + 0.7 * i as f64).sin();
            drho += s;
            for a in 0..3 {
                u[a] += CS * s * k[a] / kn;
            }
        }
        (drho, u)
    }
}

/// Divergence-free velocity of 24 Fourier modes with wave numbers 1 to 4 and peak speed
/// about `mach` times the speed of sound, on top of `flow`. `window` confines the vortices
/// to a ball around the centre of the box.
pub fn vortices(
    n: [usize; 3],
    mach: f64,
    flow: [f64; 3],
    window: bool,
) -> impl Fn(f64, f64, f64) -> (f64, [f64; 3]) {
    let mut modes = Vec::new();
    for i in 0..24u64 {
        let r = |j: u64| (splitmix(i * 16 + j) >> 11) as f64 / (1u64 << 53) as f64;
        let k = [
            (r(0) * 9.0).floor() - 4.0,
            (r(1) * 9.0).floor() - 4.0,
            (r(2) * 9.0).floor() - 4.0,
        ];
        let kk = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        if kk == 0.0 {
            continue;
        }
        // An amplitude vector normal to k keeps the mode solenoidal.
        let a = [r(3) - 0.5, r(4) - 0.5, r(5) - 0.5];
        let dot = (a[0] * k[0] + a[1] * k[1] + a[2] * k[2]) / kk;
        let amp = [a[0] - dot * k[0], a[1] - dot * k[1], a[2] - dot * k[2]];
        modes.push((k, amp, 2.0 * PI * r(6), 1.0 / kk.sqrt()));
    }
    let scale = mach * CS / 1.5;
    move |x, y, z| {
        let p = [x / n[0] as f64, y / n[1] as f64, z / n[2] as f64];
        let mut u = [0.0; 3];
        for (k, amp, phase, weight) in &modes {
            let s = (2.0 * PI * (k[0] * p[0] + k[1] * p[1] + k[2] * p[2]) + phase).sin();
            for a in 0..3 {
                u[a] += scale * weight * amp[a] * s;
            }
        }
        let w = if window {
            let d2: f64 = p.iter().map(|v| (v - 0.5) * (v - 0.5)).sum();
            (-d2 / (2.0 * 0.12 * 0.12)).exp()
        } else {
            1.0
        };
        (
            0.0,
            [flow[0] + w * u[0], flow[1] + w * u[1], flow[2] + w * u[2]],
        )
    }
}

/// Uniform flow of Mach number `mach` along (0.8, 0.48, 0.36).
pub fn flow(mach: f64) -> [f64; 3] {
    [0.8, 0.48, 0.36].map(|c| c * mach * CS)
}

/// Parameters of the synthetic runs: air-like bulk ratio, no subgrid model.
pub fn params(nu: f64) -> Params<f64> {
    Params {
        sigma: 0.98,
        c_wale: 0.0,
        ..Params::new(nu, 0.625)
    }
}

/// Runs the reference stepper in fp64 from the equilibrium of `init` and returns the state
/// after `steps` steps.
pub fn run_fp64(name: &str, n: [usize; 3], nu: f64, steps: usize, init: &Field) -> State {
    let mut sim = Sim::<f64>::new(n[0], n[1], n[2], params(nu)).expect("box");
    sim.set_equilibrium(|x, y, z| {
        let (drho, u) = init(x as f64, y as f64, z as f64);
        (1.0 + drho, u)
    });
    sim.run(steps);
    let cells: Vec<[u64; Q]> = sim
        .populations()
        .par_iter()
        .map(|c| c.map(f64::to_bits))
        .collect();
    Box3::new(n).to_state(name, Kind::Fp64, &cells)
}

/// The integer kernel of `docs/spec/fixedpoint.md` (S = W = 62) on a periodic box.
pub struct PeriodicIntBox {
    n: [usize; 3],
    kernel: IntKernel,
    pub f: Vec<[i64; Q]>,
    post: Vec<[i64; Q]>,
    mac: Vec<[i64; 4]>,
}

impl PeriodicIntBox {
    /// Starts from the fp64 equilibrium of `init`, converted with `to_fix`.
    pub fn new(n: [usize; 3], nu: f64, init: &Field) -> Self {
        let par: Params<Dd> = params(nu).convert();
        let kernel = IntKernel::new(&par, FRAC, FRAC, Recip::Divide).expect("kernel");
        let mut sim = Sim::<f64>::new(n[0], n[1], n[2], params(nu)).expect("box");
        sim.set_equilibrium(|x, y, z| {
            let (drho, u) = init(x as f64, y as f64, z as f64);
            (1.0 + drho, u)
        });
        let f: Vec<[i64; Q]> = sim
            .populations()
            .iter()
            .map(|c| c.map(|v| to_fix(v, FRAC).expect("in range")))
            .collect();
        PeriodicIntBox {
            n,
            kernel,
            post: f.clone(),
            mac: vec![[0; 4]; f.len()],
            f,
        }
    }

    fn shifted(&self, i: usize, d: [i32; 3]) -> usize {
        let n = self.n;
        let c = [i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])];
        let w = |a: usize| (c[a] as i64 + i64::from(d[a])).rem_euclid(n[a] as i64) as usize;
        w(0) + n[0] * (w(1) + n[1] * w(2))
    }

    /// One step: macroscopic pass, gradient and collision, streaming.
    pub fn step(&mut self) {
        let kernel = &self.kernel;
        let f = &self.f;
        self.mac
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, m)| *m = kernel.macros(&f[i]));
        let mac = &self.mac;
        let n = self.n;
        let shifted = |i: usize, d: [i32; 3]| -> usize {
            let c = [i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])];
            let w = |a: usize| (c[a] as i64 + i64::from(d[a])).rem_euclid(n[a] as i64) as usize;
            w(0) + n[0] * (w(1) + n[1] * w(2))
        };
        self.post.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut g = IntGrad::default();
            for a in 0..3 {
                let mut e = [0i32; 3];
                e[a] = 1;
                let plus = mac[shifted(i, e)];
                e[a] = -1;
                let minus = mac[shifted(i, e)];
                g.rho[a] = (V(plus[0]) - V(minus[0])).half();
                for b in 0..3 {
                    g.u[a][b] = (V(plus[1 + b]) - V(minus[1 + b])).half();
                }
            }
            *out = kernel.collide(&f[i], Some(&g)).0;
        });
        let post = &self.post;
        self.f.par_iter_mut().enumerate().for_each(|(i, cell)| {
            for q in 0..Q {
                let src = shifted(i, [-C[q][0], -C[q][1], -C[q][2]]);
                cell[q] = post[src][q];
            }
        });
        let _ = self.shifted(0, [0; 3]);
    }

    pub fn state(&self, name: &str) -> State {
        let cells: Vec<[u64; Q]> = self.f.par_iter().map(|c| c.map(|v| v as u64)).collect();
        Box3::new(self.n).to_state(name, Kind::Fx62, &cells)
    }
}

/// Runs the integer kernel from the equilibrium of `init` for `steps` steps.
pub fn run_fx62(name: &str, n: [usize; 3], nu: f64, steps: usize, init: &Field) -> State {
    let mut b = PeriodicIntBox::new(n, nu, init);
    for _ in 0..steps {
        b.step();
    }
    b.state(name)
}

/// The states made here for a box of `n` cells per axis after `steps` steps: each in fp64
/// (reference stepper) and in fixed point (integer kernel), from the same initial field.
pub fn synthetic(n: usize, steps: usize) -> Vec<State> {
    let n3 = [n, n, n];
    let nu = 0.002;
    let mixed_vortices = vortices(n3, 0.1, flow(0.1), true);
    let mixed_sound = sound(n3, 1e-6, [0.0; 3]);
    let cases: Vec<(&str, Box<Field>)> = vec![
        ("sound 1e-3, at rest", Box::new(sound(n3, 1e-3, [0.0; 3]))),
        ("sound 1e-6, at rest", Box::new(sound(n3, 1e-6, [0.0; 3]))),
        ("sound 1e-9, at rest", Box::new(sound(n3, 1e-9, [0.0; 3]))),
        (
            "vortices Ma 0.1",
            Box::new(vortices(n3, 0.1, [0.0; 3], false)),
        ),
        (
            "uniform Ma 0.1 + sound 1e-6",
            Box::new(sound(n3, 1e-6, flow(0.1))),
        ),
        (
            "uniform Ma 0.3 + sound 1e-6",
            Box::new(sound(n3, 1e-6, flow(0.3))),
        ),
        (
            "mixed: Ma 0.1, vortex ball, sound 1e-6",
            Box::new(move |x, y, z| {
                let (_, u) = mixed_vortices(x, y, z);
                let (drho, s) = mixed_sound(x, y, z);
                (drho, [u[0] + s[0], u[1] + s[1], u[2] + s[2]])
            }),
        ),
    ];
    let mut out = Vec::new();
    for (name, init) in &cases {
        out.push(run_fp64(name, n3, nu, steps, init.as_ref()));
        out.push(run_fx62(name, n3, nu, steps, init.as_ref()));
    }
    out
}

/// Number format as the coder names it.
pub fn pack_kind(kind: Kind) -> lbm_pack::Kind {
    match kind {
        Kind::Fp64 => lbm_pack::Kind::Fp64,
        Kind::Fx62 => lbm_pack::Kind::Fixed,
    }
}

/// The candidates of the study: name, method.
pub fn methods() -> Vec<(&'static str, lbm_pack::Method)> {
    use lbm_pack::{Group, Method, Order, Stage, Transform};
    let tr = |order: u8, cross: bool, neighbours: bool| {
        Some(Transform {
            order: Order::Fixed([order; 3]),
            cross,
            neighbours,
        })
    };
    let zlib = |level: u32, group: Group| Stage::Deflate { level, group };
    vec![
        ("as stored, zlib-1", Method::deflate(1, Group::None)),
        ("as stored, zlib-6", Method::deflate(6, Group::None)),
        ("bytes grouped, zlib-1", Method::deflate(1, Group::Bytes)),
        ("bytes grouped, zlib-6", Method::deflate(6, Group::Bytes)),
        ("bits grouped, zlib-6", Method::deflate(6, Group::Bits)),
        (
            "leading-bit packing, no prediction",
            Method {
                transform: tr(0, false, false),
                stage: Stage::Lengths,
            },
        ),
        (
            "Lorenzo in patch, bytes, zlib-6",
            Method {
                transform: tr(1, false, false),
                stage: zlib(6, Group::Bytes),
            },
        ),
        (
            "Lorenzo in patch, lengths",
            Method {
                transform: tr(1, false, false),
                stage: Stage::Lengths,
            },
        ),
        (
            "order 3 in patch, lengths",
            Method {
                transform: tr(3, false, false),
                stage: Stage::Lengths,
            },
        ),
        (
            "Lorenzo across patches, lengths",
            Method {
                transform: tr(1, false, true),
                stage: Stage::Lengths,
            },
        ),
        (
            "order 2 across patches, lengths",
            Method {
                transform: tr(2, false, true),
                stage: Stage::Lengths,
            },
        ),
        (
            "order 4 across patches, lengths",
            Method {
                transform: tr(4, false, true),
                stage: Stage::Lengths,
            },
        ),
        (
            "moments only (order 0 + directions), lengths",
            Method {
                transform: tr(0, true, false),
                stage: Stage::Lengths,
            },
        ),
        ("order 1 + directions, lengths", Method::predictive(1)),
        ("order 2 + directions, lengths", Method::predictive(2)),
        ("order 3 + directions, lengths", Method::predictive(3)),
        ("order 4 + directions, lengths", Method::predictive(4)),
        (
            "best order <= 4 + directions, lengths",
            Method {
                transform: Some(Transform {
                    order: Order::Best(4),
                    cross: true,
                    neighbours: true,
                }),
                stage: Stage::Lengths,
            },
        ),
        (
            "sampled order <= 4 + directions, lengths",
            Method {
                transform: Some(Transform {
                    order: Order::Sampled(4),
                    cross: true,
                    neighbours: true,
                }),
                stage: Stage::Lengths,
            },
        ),
        (
            "order 4 + directions, bytes, zlib-1",
            Method {
                transform: tr(4, true, true),
                stage: zlib(1, Group::Bytes),
            },
        ),
        (
            "order 4 + directions, bytes, zlib-6",
            Method {
                transform: tr(4, true, true),
                stage: zlib(6, Group::Bytes),
            },
        ),
        (
            "order 4 + directions, bits, zlib-6",
            Method {
                transform: tr(4, true, true),
                stage: zlib(6, Group::Bits),
            },
        ),
        (
            "order 4 + directions, stored",
            Method {
                transform: tr(4, true, true),
                stage: Stage::Store,
            },
        ),
    ]
}
