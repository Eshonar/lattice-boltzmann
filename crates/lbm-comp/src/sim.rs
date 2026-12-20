//! A dense periodic box advanced by the compressible model (proposal
//! `docs/spec/compressible.md`, section 8).
//!
//! One step:
//!
//! 1. macroscopic pass: every cell stores `[drho, u_x, u_y, u_z, theta, A]`, where
//!    `theta = A rho^(gamma - 1)` and `A` is the entropy variable of the cell;
//! 2. collision pass: every cell takes the velocity, density and defect gradients and the
//!    shock sensor from its neighbours' stored values (offsets -1..1 on each axis), collides,
//!    and its 27 post-collision values move to the neighbours (push rule); the entropy
//!    variable is advanced by a semi-Lagrangian step from the stored `A` of the cells within
//!    two cells (offsets -2..2), plus heat conduction and dissipation;
//! 3. the buffers are swapped.
//!
//! Every value of step `n + 1` depends on values of step `n` within two cells, the same reach
//! as the isothermal step of `docs/DESIGN.md` 4.3.
//!
//! With the total energy ([`EnergyScheme::Total`], the default, spec 6.4) every cell also
//! stores a total energy `E` as a 60-bit fixed-point integer. After the collision pass an
//! energy pass computes the flux of `E` through every face once, from the post-collision
//! values of the cells along the populations' paths and the stored values of the two cells
//! of the face and their outer neighbours (offsets -2..2 on the face's axis), and every cell
//! keeps `E - sum of the outflows`: the fluxes cancel exactly. The next macroscopic pass
//! takes the temperature from `E` where `E - rho |u|^2 / 2 > 0` (and rewrites `A` from it)
//! and from `A` elsewhere (and rewrites `E` from it). [`EnergyScheme::Dual`] keeps `E` only
//! where the shock sensor acts in the cell or on one of its faces and writes the marker
//! [`ENERGY_NONE`] elsewhere.
//!
//! A box made with [`CompSim::with_faces`] has open or symmetry faces (spec 14,
//! [`crate::boundary`]). The macroscopic values and the post-collision values then live on a
//! grid extended by two boundary-cell layers on every axis that is not periodic: after the
//! macroscopic pass every boundary cell gets its state, after the collision pass every
//! boundary cell of the first layer its populations, and the stencils, the energy pass and
//! the streaming read them like any other cell. Every face counts the mass, momentum and
//! energy that crossed it ([`CompSim::tally`]).

use lbm_core::{C, OPP, Q};
use lbm_ref::{
    Gradients, Lattice, Neighbor, density_slope, gradient_row, mass_and_momentum, wale,
};
use rayon::prelude::*;

use crate::boundary::{
    AbsorbingLayer, FACES, FaceKind, FaceTally, GhostState, RefDist, ghost_state,
};
use crate::collide::{CellExtras, collide_at, equilibrium};
use crate::force::{ForceStep, add_work, box_centre, kick_velocity};
use crate::params::{CompParams, DefectScheme, EnergyScheme, Sensor};
use crate::thermo::{
    ENERGY_NONE, dynamic_viscosity, energy_to_f64, energy_to_fix_checked, entropy_of, internal_energy, kinematic_viscosity,
    kinetic_energy, rho_pow, sound_speed, theta_from_internal, theta_of,
};

/// Share of the orders of its axes in which a population that changes `k + 1` coordinates
/// crosses the face of one of them after `s` given others: `s! (k - s)! / (k + 1)!`, indexed
/// `[k][s]` (spec 6.4). Each order has the same weight, so a population crosses each axis once
/// in all.
const PATH_WEIGHT: [[f64; 3]; 3] = [
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [1.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0],
];

/// How the macroscopic pass set the temperature of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EnergySource {
    /// From the entropy variable (outside the energy zone, or the entropy scheme).
    #[default]
    Entropy,
    /// From the total energy (inside the energy zone).
    Energy,
    /// Inside the zone, but `E - rho |u|^2 / 2 <= 0`: from the entropy variable.
    Rejected,
}

/// Sensor value `psi` and added bulk viscosity `zeta_a` of the velocity gradient `gu` at the
/// temperature ratio `theta` (spec section 7).
pub fn sensor_of(gu: &[[f64; 3]; 3], theta: f64, gamma: f64, s: &Sensor) -> (f64, f64) {
    if !s.on {
        return (0.0, 0.0);
    }
    let div = gu[0][0] + gu[1][1] + gu[2][2];
    if div >= 0.0 {
        return (0.0, 0.0);
    }
    let c = sound_speed(theta, gamma);
    let strength = -div / c;
    let ramp = ((strength - s.s0) / (s.s1 - s.s0)).clamp(0.0, 1.0);
    if ramp == 0.0 {
        return (0.0, 0.0);
    }
    let mut psi = ramp;
    if s.ducros {
        let wx = gu[1][2] - gu[2][1];
        let wy = gu[2][0] - gu[0][2];
        let wz = gu[0][1] - gu[1][0];
        let w2 = wx * wx + wy * wy + wz * wz;
        psi *= div * div / (div * div + w2 + 1e-30);
    }
    (psi, s.c_beta * psi * (-div))
}

/// Result of the macroscopic pass for one cell.
#[derive(Clone, Copy, Debug)]
struct Selected {
    m: [f64; M_LEN],
    a: f64,
    e: i64,
    source: EnergySource,
}

/// Stored macroscopic values of one cell.
pub const M_DRHO: usize = 0;
/// Index of the temperature ratio in the stored values.
pub const M_THETA: usize = 4;
/// Index of the entropy variable in the stored values.
pub const M_A: usize = 5;
/// Number of stored macroscopic values per cell.
pub const M_LEN: usize = 6;

/// Boxes with fewer cells run on the calling thread.
const PARALLEL_MIN_CELLS: usize = 2048;

/// The change `t` of (drho, j) and of the stored energy at a vertex of the checkerboard filter,
/// or `None` where it does nothing.
type Vertex = Option<([f64; 4], i64)>;

/// Index of the rest population and of the populations `+e_a` and `-e_a` of each axis.
fn rest_and_axes() -> (usize, [(usize, usize); 3]) {
    let find = |c: [i32; 3]| (0..Q).find(|&q| C[q] == c).expect("a D3Q27 velocity");
    let axis = |a: usize, s: i32| {
        let mut c = [0; 3];
        c[a] = s;
        find(c)
    };
    (
        find([0, 0, 0]),
        [0, 1, 2].map(|a| (axis(a, 1), axis(a, -1))),
    )
}

fn for_each_cell<T: Send>(buf: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if buf.len() < PARALLEL_MIN_CELLS {
        buf.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    } else {
        buf.par_iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    }
}

/// Per-cell output of the last collision pass, for diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellDiag {
    /// Sensor value in 0..1.
    pub psi: f64,
    /// Added bulk viscosity.
    pub zeta_a: f64,
    /// Change of the entropy variable from conduction and dissipation in the last step.
    pub heat: f64,
    /// The cell is in the energy zone of the next state (sensor on in the cell or on a face).
    pub zone: bool,
    /// Largest sensor value on the six faces.
    pub psi_face: f64,
    /// `E - sum of face fluxes` of the last collision pass, kept also outside the zone for
    /// diagnostics ([`ENERGY_NONE`] without the dual energy).
    pub e_fv: i64,
}

/// Weights and offsets of the semi-Lagrangian interpolation along one axis.
#[derive(Clone, Copy, Debug)]
struct Axis1 {
    n: usize,
    off: [i32; 4],
    w: [f64; 4],
    /// The two nodes that bracket the departure point (clip range).
    inner: [i32; 2],
}

/// Cubic Lagrange weights of the nodes `-1, 0, 1, 2` at position `t` in `[0, 1]`.
fn cubic_weights(t: f64) -> [f64; 4] {
    [
        -t * (t - 1.0) * (t - 2.0) / 6.0,
        (t + 1.0) * (t - 1.0) * (t - 2.0) * 0.5,
        -(t + 1.0) * t * (t - 2.0) * 0.5,
        (t + 1.0) * t * (t - 1.0) / 6.0,
    ]
}

fn axis_stencil(d: f64, n: usize) -> Axis1 {
    if n == 1 {
        return Axis1 {
            n: 1,
            off: [0; 4],
            w: [1.0, 0.0, 0.0, 0.0],
            inner: [0, 0],
        };
    }
    let mut i0 = d.floor();
    let mut t = d - i0;
    if i0 < -1.0 {
        i0 = -1.0;
        t = 0.0;
    } else if i0 > 0.0 {
        i0 = 0.0;
        t = 1.0;
    }
    let i0 = i0 as i32;
    Axis1 {
        n: 4,
        off: [i0 - 1, i0, i0 + 1, i0 + 2],
        w: cubic_weights(t),
        inner: [i0, i0 + 1],
    }
}

/// Where a boundary cell takes its state from (spec 14.1).
#[derive(Clone, Copy, Debug)]
struct Ghost {
    /// Extended index of the boundary cell.
    at: usize,
    /// Face whose rule sets the state (the highest rank among the faces it lies beyond).
    owner: usize,
    /// Layer along the owner's normal: 1 or 2.
    layer: usize,
    /// Extended index of the mirror image inside the box.
    image: usize,
    /// Axes mirrored across a symmetry face: their velocity component and direction reverse.
    flip: [bool; 3],
}

/// The absorbing layers of a box (spec 14.8).
#[derive(Clone, Debug)]
struct Absorber {
    /// Strength of each cell of the box: the sum over the layers.
    sigma: Vec<f64>,
    /// Cells with a strength above zero.
    cells: Vec<usize>,
    /// Target state `(rho, u, theta)`.
    target: (f64, [f64; 3], f64),
}

/// The matched layer of a box (spec 14.9).
#[derive(Clone, Debug)]
struct Pml {
    /// Strength of the band of each axis as a function of the cell index along that axis.
    sigma: [Vec<f64>; 3],
    /// Cells with a strength above zero on some axis.
    cells: Vec<usize>,
    /// Target state `(rho, u, theta)`.
    target: (f64, [f64; 3], f64),
    /// Per cell and axis: the time integrals of the deviation `[rho', u'_x, u'_y, u'_z, p']`
    /// up to the start of the step.
    integral: Vec<[[f64; 5]; 3]>,
    /// Copy of `integral` read while it is moved and filtered.
    scratch: Vec<[[f64; 5]; 3]>,
    /// Per cell of the last step: the change of total energy and entropy variable that the
    /// matched terms made (applied with the energy update).
    change: Vec<(usize, f64, f64)>,
}

/// Neighbour of a cell of the box along an axis, as the matched layer sees it.
#[derive(Clone, Copy, Debug)]
enum Along {
    Cell(usize),
    /// The mirror image of the cell itself, behind a symmetry face.
    Mirror,
    /// Beyond an open face.
    Nothing,
}

/// Matched layer constants (`docs/spec/boundary.md` 8.1, measured there for the isothermal
/// model and kept: spec 14.9).
const PML_SIGMA_LIMIT: f64 = 0.2;
const PML_SMOOTH: f64 = 0.1;
const PML_FILTER: f64 = 0.0125;
const PML_LEAK: f64 = 0.001;

/// Dense box, periodic or with open faces.
pub struct CompSim {
    n: [usize; 3],
    /// Condition of each face (`x-, x+, y-, y+, z-, z+`).
    faces: [FaceKind; FACES],
    /// Boundary-cell layers on each side of each axis: 0 (periodic) or 2.
    halo: [usize; 3],
    /// Dimensions of the extended grid of `mac` and `scratch`.
    ne: [usize; 3],
    /// Every boundary cell, and those of the first layer (beyond the box by one cell on each
    /// axis it is outside of), which also send populations.
    ghosts: Vec<Ghost>,
    ghosts1: Vec<Ghost>,
    /// What crossed each face since the last [`CompSim::reset_tally`].
    tally: [FaceTally; FACES],
    absorber: Option<Absorber>,
    pml: Option<Pml>,
    /// What the absorbing layers put into the box since the last [`CompSim::reset_tally`].
    absorbed: FaceTally,
    lat: Lattice<f64>,
    par: CompParams,
    /// The body force of the next step (`docs/spec/force.md` 2.4), with the box at level
    /// `force.level()` in the frame of decision F-D2 ([`box_centre`]).
    force: ForceStep,
    use_gradient: bool,
    f: Vec<[f64; Q]>,
    scratch: Vec<[f64; Q]>,
    a: Vec<f64>,
    a_new: Vec<f64>,
    /// Total energy (fixed point): after a step the conservative update, or [`ENERGY_NONE`]
    /// outside the zone; after the macroscopic pass the synchronised value.
    e: Vec<i64>,
    mac: Vec<[f64; M_LEN]>,
    source: Vec<EnergySource>,
    diag: Vec<CellDiag>,
    /// Cells held at a fixed state (populations, entropy variable) after every step.
    fixed: Vec<(usize, [f64; Q], f64)>,
    steps: u64,
}

/// Largest diffusion number (per axis) the difference between neighbours may take (spec 6.4).
pub const COMPACT_MAX: f64 = 1.0 / 12.0;

/// The temperature difference of a face that conducts with the diffusion number `number`
/// (spec 6.4): `near` between the two cells up to [`COMPACT_MAX`], above it the share of
/// [`COMPACT_MAX`] of `near` and the rest of `wide`, the mean of the two central differences.
pub fn conduction_difference(number: f64, near: f64, wide: f64) -> f64 {
    if number > COMPACT_MAX {
        near + (1.0 - COMPACT_MAX / number) * (wide - near)
    } else {
        near
    }
}

impl CompSim {
    /// A periodic box of fluid at rest with density 1 and temperature ratio 1. Panics on a
    /// zero dimension.
    pub fn new(nx: usize, ny: usize, nz: usize, par: CompParams) -> Self {
        Self::with_faces(nx, ny, nz, par, [FaceKind::Periodic; FACES])
    }

    /// A box of fluid at rest with the given face conditions (`x-, x+, y-, y+, z-, z+`).
    /// Panics on a zero dimension, on a periodic face whose opposite face is not periodic,
    /// and on a face that is not periodic on an axis of one cell (the inactive axis of a 1D or
    /// 2D run).
    pub fn with_faces(
        nx: usize,
        ny: usize,
        nz: usize,
        par: CompParams,
        faces: [FaceKind; FACES],
    ) -> Self {
        let n = [nx, ny, nz];
        assert!(
            nx > 0 && ny > 0 && nz > 0,
            "box dimensions must be at least 1"
        );
        let mut halo = [0usize; 3];
        for a in 0..3 {
            let (lo, hi) = (faces[2 * a], faces[2 * a + 1]);
            let periodic = [lo, hi].map(|k| k == FaceKind::Periodic);
            assert!(
                periodic[0] == periodic[1],
                "axis {a}: a periodic face needs a periodic opposite face"
            );
            if !periodic[0] {
                assert!(n[a] > 1, "axis {a} has one cell and must be periodic");
                halo[a] = 2;
            }
        }
        let ne = [0, 1, 2].map(|a| n[a] + 2 * halo[a]);
        let cells = nx * ny * nz;
        let ext_cells = ne[0] * ne[1] * ne[2];
        let mut sim = CompSim {
            n,
            faces,
            halo,
            ne,
            ghosts: Vec::new(),
            ghosts1: Vec::new(),
            tally: [FaceTally::default(); FACES],
            absorber: None,
            pml: None,
            absorbed: FaceTally::default(),
            lat: Lattice::new(),
            par,
            force: ForceStep::NONE,
            use_gradient: true,
            f: vec![[0.0; Q]; cells],
            scratch: vec![[0.0; Q]; ext_cells],
            a: vec![1.0; cells],
            a_new: vec![1.0; cells],
            e: vec![ENERGY_NONE; cells],
            mac: vec![[0.0; M_LEN]; ext_cells],
            source: vec![EnergySource::Entropy; cells],
            diag: vec![CellDiag::default(); cells],
            fixed: Vec::new(),
            steps: 0,
        };
        sim.build_ghosts();
        sim
    }

    /// Condition of each face.
    pub fn faces(&self) -> &[FaceKind; FACES] {
        &self.faces
    }

    /// Changes the given values of face `face` between steps (`x-, x+, y-, y+, z-, z+`). The
    /// kind must stay open or symmetry, or stay periodic. Values that change in time are given
    /// at the middle of the step (`docs/spec/boundary.md` 7).
    pub fn set_face(&mut self, face: usize, kind: FaceKind) {
        let old = self.faces[face];
        assert!(
            (old == FaceKind::Periodic) == (kind == FaceKind::Periodic),
            "a face cannot become or stop being periodic"
        );
        self.faces[face] = kind;
        self.build_ghosts();
    }

    /// What crossed each face into the box since the box was made or
    /// [`CompSim::reset_tally`] was called.
    pub fn tally(&self) -> &[FaceTally; FACES] {
        &self.tally
    }

    /// Sets the face counters and the absorbing layers' counter to zero.
    pub fn reset_tally(&mut self) {
        self.tally = [FaceTally::default(); FACES];
        self.absorbed = FaceTally::default();
    }

    /// What the absorbing layers put into the box (mass, momentum, total energy) since the
    /// box was made or [`CompSim::reset_tally`] was called (spec 14.8).
    pub fn absorbed(&self) -> &FaceTally {
        &self.absorbed
    }

    /// Absorbing bands in front of faces that pull the state towards `target = (rho, u,
    /// theta)` (spec 14.8). A cell's strength is the sum over the bands; panics when it
    /// exceeds 1. Replaces the bands set before.
    pub fn set_absorbing_layers(&mut self, layers: &[AbsorbingLayer], target: (f64, [f64; 3], f64)) {
        let mut sigma = vec![0.0f64; self.cells()];
        for (i, s) in sigma.iter_mut().enumerate() {
            let c = self.coords(i);
            for l in layers {
                let axis = l.face / 2;
                let d = if l.face % 2 == 0 {
                    c[axis] as f64 + 0.5
                } else {
                    (self.n[axis] - c[axis]) as f64 - 0.5
                };
                *s += l.sigma_at(d);
            }
            assert!(*s <= 1.0, "absorbing strength {s} above 1 at cell {i}");
        }
        let cells = (0..sigma.len()).filter(|&i| sigma[i] != 0.0).collect();
        self.absorber = Some(Absorber {
            sigma,
            cells,
            target,
        });
    }

    /// Removes the absorbing layers.
    pub fn clear_absorbing_layers(&mut self) {
        self.absorber = None;
    }

    /// Matched bands in front of faces (spec 14.9) with target `(rho, u, theta)`. The
    /// strength of the bands of one axis is at most 0.2 per cell (panics above); the bands of
    /// the two faces of an axis must not overlap. Replaces the matched bands set before and
    /// clears their integrals. They can be combined with absorbing layers on other faces.
    pub fn set_matched_layers(&mut self, layers: &[AbsorbingLayer], target: (f64, [f64; 3], f64)) {
        let mut sigma: [Vec<f64>; 3] = [0, 1, 2].map(|a| vec![0.0f64; self.n[a]]);
        for l in layers {
            let axis = l.face / 2;
            assert!(self.faces[l.face].is_open() || self.faces[l.face] == FaceKind::Symmetry);
            for c in 0..self.n[axis] {
                let d = if l.face % 2 == 0 {
                    c as f64 + 0.5
                } else {
                    (self.n[axis] - c) as f64 - 0.5
                };
                let v = l.sigma_at(d);
                if v != 0.0 {
                    assert!(sigma[axis][c] == 0.0, "matched bands of axis {axis} overlap");
                    assert!(v <= PML_SIGMA_LIMIT, "matched strength {v} above 0.2");
                    sigma[axis][c] = v;
                }
            }
        }
        let cells: Vec<usize> = (0..self.cells())
            .filter(|&i| {
                let c = self.coords(i);
                (0..3).any(|a| sigma[a][c[a]] != 0.0)
            })
            .collect();
        let n = self.cells();
        self.pml = Some(Pml {
            sigma,
            cells,
            target,
            integral: vec![[[0.0; 5]; 3]; n],
            scratch: vec![[[0.0; 5]; 3]; n],
            change: Vec::new(),
        });
    }

    /// Removes the matched layers.
    pub fn clear_matched_layers(&mut self) {
        self.pml = None;
    }

    /// The neighbour of cell `pos` of the box along `axis` in direction `dir`.
    fn along(&self, pos: &[usize; 3], axis: usize, dir: i32) -> Along {
        let n = self.n[axis] as i64;
        let mut x = pos[axis] as i64 + i64::from(dir);
        if !(0..n).contains(&x) {
            match self.faces[2 * axis + usize::from(dir > 0)] {
                FaceKind::Periodic => x = x.rem_euclid(n),
                FaceKind::Symmetry => return Along::Mirror,
                _ => return Along::Nothing,
            }
        }
        let mut p = *pos;
        p[axis] = x as usize;
        Along::Cell(self.index(p[0], p[1], p[2]))
    }

    /// Derivative along `axis` of a cell quantity: central where both neighbours exist,
    /// one-sided next to an open face; `parity` is its sign in the mirror image behind a
    /// symmetry face (`docs/spec/boundary.md` 8.1).
    fn slope(&self, pos: &[usize; 3], i: usize, axis: usize, parity: f64, value: impl Fn(usize) -> f64) -> f64 {
        let own = value(i);
        let get = |nb: Along| match nb {
            Along::Cell(j) => Some(value(j)),
            Along::Mirror => Some(parity * own),
            Along::Nothing => None,
        };
        match (get(self.along(pos, axis, 1)), get(self.along(pos, axis, -1))) {
            (Some(p), Some(m)) => 0.5 * (p - m),
            (Some(p), None) => p - own,
            (None, Some(m)) => own - m,
            (None, None) => 0.0,
        }
    }

    /// Second difference along `b` of component `k` of the integral of axis `a` in `field`
    /// at cell `i`: neighbours outside the band of axis `a` (or beyond an open face) repeat
    /// the cell's value; behind a symmetry face the component along `b` changes sign.
    fn pml_second_difference(
        &self,
        sigma: &[Vec<f64>; 3],
        field: &[[[f64; 5]; 3]],
        i: usize,
        a: usize,
        b: usize,
        k: usize,
    ) -> f64 {
        let pos = self.coords(i);
        let own = field[i][a][k];
        let parity = if k == 1 + b { -1.0 } else { 1.0 };
        let get = |nb: Along| match nb {
            Along::Cell(j) if sigma[a][self.coords(j)[a]] != 0.0 => field[j][a][k],
            Along::Mirror => parity * own,
            _ => own,
        };
        get(self.along(&pos, b, 1)) - 2.0 * own + get(self.along(&pos, b, -1))
    }

    /// The matched layer acts on the post-collision values of its cells, keeps the change of
    /// total energy and entropy variable for the energy update, and advances its integrals
    /// (spec 14.9). `work` is the body force's work in this step's collision: the E the
    /// layer reads is that after the collision, `E + W`, which pairs with u (force.md 2.3).
    fn apply_pml(&mut self, post: &mut [[f64; Q]], work: &[i64]) {
        let Some(mut pml) = self.pml.take() else {
            return;
        };
        let gamma = self.par.gamma;
        let (rho_t, u_t, theta_t) = pml.target;
        let p_t = rho_t * theta_t * (1.0 / 3.0);
        let c2 = gamma * theta_t * (1.0 / 3.0);
        // the target's E pairs with its velocity of M (force.md 2.3, decision [C])
        let e_t = internal_energy(rho_t, theta_t, gamma) + kinetic_energy(rho_t, &u_t);
        let a_t = entropy_of(rho_t, theta_t, gamma);
        let deviation = |i: usize| {
            let m = self.mac[self.ext(i)];
            let p = (1.0 + m[M_DRHO]) * m[M_THETA] * (1.0 / 3.0);
            [m[M_DRHO] - (rho_t - 1.0), m[1] - u_t[0], m[2] - u_t[1], m[3] - u_t[2], p - p_t]
        };
        let there = equilibrium(&self.lat, rho_t, &u_t, theta_t);
        let mut mass = lbm_ref::Dd::ZERO;
        let mut mom = [lbm_ref::Dd::ZERO; 3];
        let mut change = Vec::with_capacity(pml.cells.len());
        {
            let integral = &pml.integral;
            let mid = |j: usize, a: usize, k: usize| integral[j][a][k] + 0.5 * deviation(j)[k];
            for &i in &pml.cells {
                let pos = self.coords(i);
                let x = self.ext(i);
                let m = self.mac[x];
                let rho = 1.0 + m[M_DRHO];
                let u = [m[1], m[2], m[3]];
                let theta = m[M_THETA];
                let p = rho * theta * (1.0 / 3.0);
                let q = deviation(i);
                let mut d = [0.0f64; 5];
                let mut total = 0.0;
                for a in 0..3 {
                    let s = pml.sigma[a][pos[a]];
                    if s == 0.0 {
                        continue;
                    }
                    total += s;
                    let un = u_t[a];
                    let beta = un / (c2 - un * un);
                    d[0] -= s * beta * (un * q[0] + rho_t * q[1 + a]);
                    d[1 + a] -= s * beta * (un * q[1 + a] + q[4] / rho_t);
                    d[4] -= s * beta * (un * q[4] + gamma * p_t * q[1 + a]);
                    for b in (0..3).filter(|&b| b != a) {
                        d[1 + b] -= s * beta * un * q[1 + b];
                        let dp = self.slope(&pos, i, b, 1.0, |j| mid(j, a, 4));
                        let du = self.slope(&pos, i, b, -1.0, |j| mid(j, a, 1 + b));
                        d[0] -= s * rho_t * du;
                        d[4] -= s * gamma * p_t * du;
                        d[1 + b] -= s / rho_t * dp;
                    }
                }
                for a in 0..3 {
                    for b in a + 1..3 {
                        let ss = pml.sigma[a][pos[a]] * pml.sigma[b][pos[b]];
                        if ss != 0.0 {
                            for (k, dk) in d.iter_mut().enumerate() {
                                *dk -= ss * 0.5 * (mid(i, a, k) + mid(i, b, k));
                            }
                        }
                    }
                }
                let rho_n = rho + d[0];
                let u_n = [u[0] + d[1], u[1] + d[2], u[2] + d[3]];
                let p_n = p + d[4];
                let theta_n = 3.0 * p_n / rho_n;
                let here = equilibrium(&self.lat, rho, &u, theta);
                let moved = equilibrium(&self.lat, rho_n, &u_n, theta_n);
                for qd in 0..Q {
                    let old = post[x][qd];
                    let new = old - total * (here[qd] - there[qd]) + (moved[qd] - here[qd]);
                    post[x][qd] = new;
                    let dv = lbm_ref::Dd::from(new) - lbm_ref::Dd::from(old);
                    mass = mass + dv;
                    for a in 0..3 {
                        if C[qd][a] != 0 {
                            mom[a] = mom[a] + dv * lbm_ref::Dd::from(f64::from(C[qd][a]));
                        }
                    }
                }
                // the same change of the total energy and of the entropy variable
                let e_n = energy_to_f64(add_work(self.e[i], work[i]));
                let de = -total * (e_n - e_t)
                    + (d[4] / (gamma - 1.0)
                        + (kinetic_energy(rho_n, &u_n) - kinetic_energy(rho, &u)));
                let da = -total * (m[M_A] - a_t)
                    + (entropy_of(rho_n, theta_n, gamma) - entropy_of(rho, theta, gamma));
                change.push((i, de, da));
            }
        }
        pml.change = change;

        // the integrals move with the target flow along the face (Lax-Wendroff, one
        // tangential axis after the other); upstream beyond an open face nothing comes in
        for a in 0..3 {
            for b in (0..3).filter(|&b| b != a) {
                let v = u_t[b];
                if v == 0.0 {
                    continue;
                }
                pml.scratch.clone_from(&pml.integral);
                for &i in &pml.cells {
                    let pos = self.coords(i);
                    if pml.sigma[a][pos[a]] == 0.0 {
                        continue;
                    }
                    let nb_p = self.along(&pos, b, 1);
                    let nb_m = self.along(&pos, b, -1);
                    let zero_p = v < 0.0 && matches!(nb_p, Along::Nothing);
                    let zero_m = v > 0.0 && matches!(nb_m, Along::Nothing);
                    for k in 0..5 {
                        let parity = if k == 1 + b { -1.0 } else { 1.0 };
                        let own = pml.scratch[i][a][k];
                        let get = |nb: Along| match nb {
                            Along::Cell(j) => pml.scratch[j][a][k],
                            Along::Mirror => parity * own,
                            Along::Nothing => own,
                        };
                        let pv = if zero_p { 0.0 } else { get(nb_p) };
                        let mv = if zero_m { 0.0 } else { get(nb_m) };
                        pml.integral[i][a][k] =
                            own - 0.5 * v * (pv - mv) + 0.5 * v * v * (pv - 2.0 * own + mv);
                    }
                }
            }
        }
        // they spread along the normal of their face
        pml.scratch.clone_from(&pml.integral);
        for &i in &pml.cells {
            let pos = self.coords(i);
            for a in 0..3 {
                if pml.sigma[a][pos[a]] == 0.0 {
                    continue;
                }
                let inside = |nb: Along| match nb {
                    Along::Cell(j) if pml.sigma[a][self.coords(j)[a]] != 0.0 => Along::Cell(j),
                    Along::Mirror => Along::Mirror,
                    _ => Along::Nothing,
                };
                let (up, down) = (inside(self.along(&pos, a, 1)), inside(self.along(&pos, a, -1)));
                for k in 0..5 {
                    let parity = if k == 1 + a { -1.0 } else { 1.0 };
                    let own = pml.scratch[i][a][k];
                    let get = |nb: Along| match nb {
                        Along::Cell(j) => pml.scratch[j][a][k],
                        Along::Mirror => parity * own,
                        Along::Nothing => own,
                    };
                    pml.integral[i][a][k] = own + PML_SMOOTH * (get(up) - 2.0 * own + get(down));
                }
            }
        }
        // fourth difference along each tangential axis
        for b in 0..3 {
            if self.n[b] == 1 {
                continue;
            }
            pml.scratch.clone_from(&pml.integral);
            let mut d2 = vec![[[0.0f64; 5]; 3]; pml.integral.len()];
            for &i in &pml.cells {
                let pos = self.coords(i);
                for a in (0..3).filter(|&a| a != b && pml.sigma[a][pos[a]] != 0.0) {
                    d2[i][a] = std::array::from_fn(|k| {
                        self.pml_second_difference(&pml.sigma, &pml.scratch, i, a, b, k)
                    });
                }
            }
            for &i in &pml.cells {
                let pos = self.coords(i);
                for a in (0..3).filter(|&a| a != b && pml.sigma[a][pos[a]] != 0.0) {
                    for k in 0..5 {
                        pml.integral[i][a][k] -=
                            PML_FILTER * self.pml_second_difference(&pml.sigma, &d2, i, a, b, k);
                    }
                }
            }
        }
        // forget a little and take in this step's deviation
        let keep = 1.0 - PML_LEAK;
        for &i in &pml.cells {
            let pos = self.coords(i);
            let q = deviation(i);
            for a in 0..3 {
                if pml.sigma[a][pos[a]] != 0.0 {
                    for k in 0..5 {
                        pml.integral[i][a][k] = keep * pml.integral[i][a][k] + q[k];
                    }
                }
            }
        }
        self.pml = Some(pml);
        self.absorbed.mass = self.absorbed.mass + mass;
        for a in 0..3 {
            self.absorbed.momentum[a] = self.absorbed.momentum[a] + mom[a];
        }
    }

    /// The matched layer's change of the total energy and the entropy variable of its
    /// cells, after the energy update (`work` as in [`CompSim::apply_pml`]).
    fn pml_energy(&mut self, e_new: Option<&mut [i64]>, a_new: &mut [f64], work: &[i64]) {
        let Some(pml) = &self.pml else {
            return;
        };
        let mut added = 0i128;
        let mut e_new = e_new;
        for &(i, de, da) in &pml.change {
            a_new[i] += da;
            if let Some(e) = e_new.as_deref_mut() {
                if add_work(self.e[i], work[i]) == ENERGY_NONE || e[i] == ENERGY_NONE {
                    continue;
                }
                match energy_to_fix_checked(de) {
                    Some(v) => {
                        e[i] = e[i].wrapping_add(v);
                        added += i128::from(v);
                    }
                    None => e[i] = ENERGY_NONE,
                }
            }
        }
        self.absorbed.energy += added;
    }

    /// Strength of the absorbing layers in each cell, if any.
    pub fn absorbing_strength(&self) -> Option<&[f64]> {
        self.absorber.as_ref().map(|a| a.sigma.as_slice())
    }

    /// The matched layer's time integrals per cell and axis, `[rho', u'_x, u'_y, u'_z, p']`,
    /// if there is a matched layer (for the comparison with the kernels).
    pub fn matched_integrals(&self) -> Option<&[[[f64; 5]; 3]]> {
        self.pml.as_ref().map(|p| p.integral.as_slice())
    }

    /// The absorbing layers act on the post-collision values of their cells (spec 14.8):
    /// `f* <- f* - sigma (f_eq(rho, u, theta) - f_eq(rho_t, u_t, theta_t))` with the values
    /// of this step's macroscopic pass.
    fn absorb_populations(&mut self, post: &mut [[f64; Q]]) {
        let Some(ab) = &self.absorber else {
            return;
        };
        let (rho_t, u_t, theta_t) = ab.target;
        let there = equilibrium(&self.lat, rho_t, &u_t, theta_t);
        let mut mass = lbm_ref::Dd::ZERO;
        let mut mom = [lbm_ref::Dd::ZERO; 3];
        for &i in &ab.cells {
            let x = self.ext(i);
            let m = self.mac[x];
            let here = equilibrium(&self.lat, 1.0 + m[M_DRHO], &[m[1], m[2], m[3]], m[M_THETA]);
            let sigma = ab.sigma[i];
            for q in 0..Q {
                let old = post[x][q];
                let new = old - sigma * (here[q] - there[q]);
                post[x][q] = new;
                let d = lbm_ref::Dd::from(new) - lbm_ref::Dd::from(old);
                mass = mass + d;
                for a in 0..3 {
                    if C[q][a] != 0 {
                        mom[a] = mom[a] + d * lbm_ref::Dd::from(f64::from(C[q][a]));
                    }
                }
            }
        }
        self.absorbed.mass = self.absorbed.mass + mass;
        for a in 0..3 {
            self.absorbed.momentum[a] = self.absorbed.momentum[a] + mom[a];
        }
    }

    /// The absorbing layers pull the total energy and the entropy variable of their cells
    /// towards the target with the same strength (spec 14.8): `E <- E - sigma (E_n - E_t)`,
    /// `A <- A - sigma (A_n - A_t)` with the values of this step's macroscopic pass.
    fn absorb_entropy(&self, a_new: &mut [f64]) {
        let Some(ab) = &self.absorber else {
            return;
        };
        let (rho_t, _, theta_t) = ab.target;
        let a_t = entropy_of(rho_t, theta_t, self.par.gamma);
        for &i in &ab.cells {
            a_new[i] -= ab.sigma[i] * (self.mac[self.ext(i)][M_A] - a_t);
        }
    }

    /// The absorbing layers' change of the total energy, counted in [`CompSim::absorbed`].
    /// They pull the E after the collision, `E + W` (`work` as in [`CompSim::apply_pml`]).
    fn absorb_energy(&mut self, e_new: &mut [i64], work: &[i64]) {
        let Some(ab) = &self.absorber else {
            return;
        };
        let gamma = self.par.gamma;
        let (rho_t, u_t, theta_t) = ab.target;
        let e_t = internal_energy(rho_t, theta_t, gamma) + kinetic_energy(rho_t, &u_t);
        let mut added = 0i128;
        for &i in &ab.cells {
            let sigma = ab.sigma[i];
            let (old, new) = (add_work(self.e[i], work[i]), e_new[i]);
            if old == ENERGY_NONE || new == ENERGY_NONE {
                continue;
            }
            match energy_to_fix_checked(-sigma * (energy_to_f64(old) - e_t)) {
                Some(d) => {
                    e_new[i] = new.wrapping_add(d);
                    added += i128::from(d);
                }
                None => e_new[i] = ENERGY_NONE,
            }
        }
        self.absorbed.energy += added;
    }

    /// Extended index of interior coordinates `c` (each `-halo..n + halo`).
    fn ext_at(&self, c: [i64; 3]) -> usize {
        let h = self.halo.map(|v| v as i64);
        let ne = self.ne.map(|v| v as i64);
        ((c[0] + h[0]) + ne[0] * ((c[1] + h[1]) + ne[1] * (c[2] + h[2]))) as usize
    }

    /// Interior coordinates of an extended index.
    fn ext_coords(&self, x: usize) -> [i64; 3] {
        let ne = self.ne;
        let c = [x % ne[0], (x / ne[0]) % ne[1], x / (ne[0] * ne[1])];
        [0, 1, 2].map(|a| c[a] as i64 - self.halo[a] as i64)
    }

    /// Extended index of cell `i` of the box.
    fn ext(&self, i: usize) -> usize {
        if self.halo == [0; 3] {
            return i;
        }
        let c = self.coords(i);
        self.ext_at(c.map(|v| v as i64))
    }

    /// The extended index `d` away from extended index `x`: periodic axes wrap, the others
    /// step into the boundary layers (stencils reach at most two cells beyond the box).
    fn xshift(&self, x: usize, d: [i32; 3]) -> usize {
        if self.halo == [0; 3] {
            return self.shifted(x, d);
        }
        let c = self.ext_coords(x);
        let mut t = [0i64; 3];
        for a in 0..3 {
            let v = c[a] + i64::from(d[a]);
            t[a] = if self.halo[a] == 0 {
                v.rem_euclid(self.n[a] as i64)
            } else {
                debug_assert!(v >= -2 && v < self.n[a] as i64 + 2, "stencil beyond the boundary layers");
                v
            };
        }
        self.ext_at(t)
    }

    /// True when interior coordinates `c` lie in the box.
    fn inside(&self, c: [i64; 3]) -> bool {
        (0..3).all(|a| c[a] >= 0 && c[a] < self.n[a] as i64)
    }

    /// The boundary cells and where each takes its state from (spec 14.1): the owner is the
    /// face of highest rank among those it lies beyond (ties: the larger axis), the image is
    /// the mirror image across every such face, and the layer is its distance from the box
    /// along the owner's axis.
    fn build_ghosts(&mut self) {
        self.ghosts.clear();
        self.ghosts1.clear();
        if self.halo == [0; 3] {
            return;
        }
        let ext_cells = self.ne[0] * self.ne[1] * self.ne[2];
        for at in 0..ext_cells {
            let c = self.ext_coords(at);
            if self.inside(c) {
                continue;
            }
            let mut owner: Option<(usize, usize)> = None;
            let mut image = c;
            let mut flip = [false; 3];
            let mut first = true;
            for a in 0..3 {
                let n = self.n[a] as i64;
                let (face, layer, m) = if c[a] < 0 {
                    (2 * a, (-c[a]) as usize, -c[a] - 1)
                } else if c[a] >= n {
                    (2 * a + 1, (c[a] - n + 1) as usize, 2 * n - 1 - c[a])
                } else {
                    continue;
                };
                image[a] = m.clamp(0, n - 1);
                first &= layer == 1;
                let kind = &self.faces[face];
                if *kind == FaceKind::Symmetry {
                    flip[a] = true;
                }
                if owner.is_none_or(|(f, _)| kind.rank() >= self.faces[f].rank()) {
                    owner = Some((face, layer));
                }
            }
            let (owner, layer) = owner.expect("a boundary cell lies beyond a face");
            let g = Ghost {
                at,
                owner,
                layer,
                image: self.ext_at(image),
                flip,
            };
            self.ghosts.push(g);
            if first {
                self.ghosts1.push(g);
            }
        }
    }

    /// State of the image of boundary cell `g`, its velocity reversed on the mirrored axes.
    fn image_state(&self, g: &Ghost) -> GhostState {
        let mut m = self.mac[g.image];
        for a in 0..3 {
            if g.flip[a] {
                m[1 + a] = -m[1 + a];
            }
        }
        m
    }

    /// Sets the state of every boundary cell from the macroscopic values of the box (spec
    /// 14.2).
    fn fill_ghost_macro(&mut self) {
        let gamma = self.par.gamma;
        let states: Vec<GhostState> = self
            .ghosts
            .iter()
            .map(|g| ghost_state(&self.faces[g.owner], g.layer, &self.image_state(g), gamma))
            .collect();
        for (g, s) in self.ghosts.iter().zip(states) {
            self.mac[g.at] = s;
        }
    }

    /// Populations sent by the boundary cells of the first layer (spec 14.3): those its
    /// image sent, directions mirrored on the symmetry axes, with the reference distribution
    /// of the image's state exchanged for that of the boundary cell's state. `open` selects
    /// the cells owned by an open face (called before the absorbing layers act, so that the
    /// layers' change of the image does not pass to the boundary cell) or by a symmetry face
    /// (called after them: the mirror image is the image as it leaves the step).
    fn fill_ghost_post(&self, post: &mut [[f64; Q]], open: bool) {
        let chosen: Vec<&Ghost> = self
            .ghosts1
            .iter()
            .filter(|g| self.faces[g.owner].is_open() == open)
            .collect();
        let sent: Vec<[f64; Q]> = chosen
            .iter()
            .map(|g| {
                let mb = self.mac[g.at];
                let mj = self.image_state(g);
                let src = &post[g.image];
                let base: [f64; Q] = std::array::from_fn(|q| {
                    let c = C[q];
                    let cm = [0, 1, 2].map(|a| if g.flip[a] { -c[a] } else { c[a] });
                    src[lbm_core::dir_index(cm[0], cm[1], cm[2])]
                });
                let (ub, uj) = ([mb[1], mb[2], mb[3]], [mj[1], mj[2], mj[3]]);
                if ub == uj && mb[M_THETA] == mj[M_THETA] {
                    let delta = mb[M_DRHO] - mj[M_DRHO];
                    if delta == 0.0 {
                        return base;
                    }
                    let gj = RefDist::new(&uj, mj[M_THETA]).units();
                    return std::array::from_fn(|q| base[q] + delta * gj[q]);
                }
                let (rb, rj) = (1.0 + mb[M_DRHO], 1.0 + mj[M_DRHO]);
                let gb = RefDist::new(&ub, mb[M_THETA]).units();
                let gj = RefDist::new(&uj, mj[M_THETA]).units();
                std::array::from_fn(|q| base[q] + (rb * gb[q] - rj * gj[q]))
            })
            .collect();
        for (g, s) in chosen.iter().zip(sent) {
            post[g.at] = s;
        }
    }

    /// The face that owns boundary cell `x` (extended index).
    fn owner_of(&self, x: usize) -> usize {
        let c = self.ext_coords(x);
        let mut owner: Option<usize> = None;
        for a in 0..3 {
            let face = if c[a] < 0 {
                2 * a
            } else if c[a] >= self.n[a] as i64 {
                2 * a + 1
            } else {
                continue;
            };
            if owner.is_none_or(|f| self.faces[face].rank() >= self.faces[f].rank()) {
                owner = Some(face);
            }
        }
        owner.expect("a boundary cell")
    }

    /// State `[drho, u, theta, A]` of the cell at interior coordinates `c` as the last
    /// macroscopic pass left it: a cell of the box, or a boundary cell (two layers beyond an
    /// open or symmetry face). For tests.
    pub fn stored_macro(&self, c: [i64; 3]) -> [f64; M_LEN] {
        self.mac[self.ext_at(c)]
    }

    /// Box dimensions.
    pub fn dims(&self) -> [usize; 3] {
        self.n
    }

    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.f.len()
    }

    /// Steps taken.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Parameters.
    pub fn params(&self) -> &CompParams {
        &self.par
    }

    /// Parameters, for changing them between steps.
    pub fn params_mut(&mut self) -> &mut CompParams {
        &mut self.par
    }

    /// Lattice constants.
    pub fn lattice(&self) -> &Lattice<f64> {
        &self.lat
    }

    /// The body force of the next step (`docs/spec/force.md` 2.4): the force of the step after
    /// that of the previous step, at the box's level. Set it before every step whose force
    /// differs from the last one (`ForceStep::then`).
    pub fn set_force(&mut self, force: ForceStep) {
        self.force = force;
    }

    /// The body force of the next step.
    pub fn force(&self) -> &ForceStep {
        &self.force
    }

    /// The centre of cell `i` in level-0 cells, in the frame of the patch tree (decision
    /// F-D2): `(c + pad0 + 1/2) h` with `pad0 = 4` on an open axis.
    pub fn centre(&self, i: usize) -> [f64; 3] {
        box_centre(&self.force, self.coords(i), self.halo.map(|h| h != 0))
    }

    /// Switches the gradient inputs (`has_grad`) on or off.
    pub fn set_gradient_enabled(&mut self, on: bool) {
        self.use_gradient = on;
    }

    /// Cell index of `(x, y, z)`.
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.n[0] * (y + self.n[1] * z)
    }

    /// Coordinates of a cell index.
    pub fn coords(&self, i: usize) -> [usize; 3] {
        [
            i % self.n[0],
            (i / self.n[0]) % self.n[1],
            i / (self.n[0] * self.n[1]),
        ]
    }

    fn shifted(&self, i: usize, d: [i32; 3]) -> usize {
        let c = self.coords(i);
        let w = |a: usize| (c[a] as i64 + i64::from(d[a])).rem_euclid(self.n[a] as i64) as usize;
        self.index(w(0), w(1), w(2))
    }

    /// Sets every cell to the equilibrium of `state(x, y, z) = (rho, u, theta)` and its
    /// entropy variable to match.
    pub fn set_state(
        &mut self,
        state: impl Fn(usize, usize, usize) -> (f64, [f64; 3], f64) + Sync,
    ) {
        let n = self.n;
        let gamma = self.par.gamma;
        let lat = &self.lat;
        let mut a = std::mem::take(&mut self.a);
        let mut f = std::mem::take(&mut self.f);
        for_each_cell(&mut f, |i, cell| {
            let (x, y, z) = (i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1]));
            let (rho, u, theta) = state(x, y, z);
            *cell = equilibrium(lat, rho, &u, theta);
        });
        for_each_cell(&mut a, |i, ai| {
            let (x, y, z) = (i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1]));
            let (rho, _, theta) = state(x, y, z);
            *ai = entropy_of(rho, theta, gamma);
        });
        self.f = f;
        self.a = a;
        self.e.fill(ENERGY_NONE);
    }

    /// Holds `cells` at their present populations and entropy variable: after every step they
    /// are put back (a Dirichlet condition for inflow and outflow tests in a periodic box).
    pub fn fix_cells(&mut self, cells: &[usize]) {
        for &i in cells {
            self.fixed.push((i, self.f[i], self.a[i]));
        }
    }

    /// Pre-collision deviations.
    pub fn populations(&self) -> &[[f64; Q]] {
        &self.f
    }

    /// Mutable deviations, for custom initial states.
    pub fn populations_mut(&mut self) -> &mut [[f64; Q]] {
        &mut self.f
    }

    /// Entropy variables.
    pub fn entropy(&self) -> &[f64] {
        &self.a
    }

    /// Mutable entropy variables. A cell whose stored total energy is valid (inside the energy
    /// zone after a step) takes its temperature from that energy, not from this value; call
    /// [`CompSim::clear_energy`] after changing a state that has been stepped.
    pub fn entropy_mut(&mut self) -> &mut [f64] {
        &mut self.a
    }

    /// Stored total energies (fixed point, [`ENERGY_NONE`] outside the energy zone).
    pub fn stored_energy(&self) -> &[i64] {
        &self.e
    }

    /// Mutable stored total energies, the energy part of the state between two steps (for
    /// the linearisation).
    pub fn energy_state_mut(&mut self) -> &mut [i64] {
        &mut self.e
    }

    /// Marks every stored total energy invalid: the next macroscopic pass takes all
    /// temperatures from the entropy variables.
    pub fn clear_energy(&mut self) {
        self.e.fill(ENERGY_NONE);
    }

    /// Diagnostics of the last collision pass.
    pub fn diagnostics(&self) -> &[CellDiag] {
        &self.diag
    }

    /// Where the temperature of each cell came from in the last macroscopic pass.
    pub fn energy_sources(&self) -> &[EnergySource] {
        &self.source
    }

    /// The stored total energy is kept (dual or total energy scheme).
    fn dual(&self) -> bool {
        self.par.energy != EnergyScheme::Entropy && self.par.gamma != 1.0
    }

    /// The macroscopic values of cell `i` and the synchronised entropy variable and total
    /// energy (spec 6.4): in the zone (`E` valid and `E - rho |w|^2 / 2 > 0`) the temperature
    /// comes from `E` and `A` is rewritten from it; elsewhere the temperature comes from `A`
    /// and `E` is rewritten from it. `E` pairs with the stored velocity `w = j / rho`, M
    /// holds the collision velocity `u = kick(w)` (force.md 2.3).
    fn select(&self, i: usize) -> Selected {
        let (drho, j) = mass_and_momentum(&self.f[i]);
        let rho = 1.0 + drho;
        let v = [0, 1, 2].map(|a| j[a] / rho);
        let u = kick_velocity(&self.force, self.centre(i), v);
        let gamma = self.par.gamma;
        let dual = self.dual();
        let mut source = EnergySource::Entropy;
        if dual && self.e[i] != ENERGY_NONE {
            let e = self.e[i];
            let rho_e = energy_to_f64(e) - kinetic_energy(rho, &v);
            if rho_e > 0.0 {
                let theta = theta_from_internal(rho, rho_e, gamma);
                let a = entropy_of(rho, theta, gamma);
                return Selected {
                    m: [drho, u[0], u[1], u[2], theta, a],
                    a,
                    e,
                    source: EnergySource::Energy,
                };
            }
            source = EnergySource::Rejected;
        }
        let a = self.a[i];
        let theta = theta_of(rho, a, gamma);
        let e = if dual {
            energy_to_fix_checked(internal_energy(rho, theta, gamma) + kinetic_energy(rho, &v))
                .unwrap_or(ENERGY_NONE)
        } else {
            ENERGY_NONE
        };
        Selected {
            m: [drho, u[0], u[1], u[2], theta, a],
            a,
            e,
            source,
        }
    }

    fn macro_of(&self, i: usize) -> [f64; M_LEN] {
        self.select(i).m
    }

    /// `[drho, u_x, u_y, u_z, theta, A]` of every cell at the current time.
    pub fn macroscopic(&self) -> Vec<[f64; M_LEN]> {
        let mut mac = vec![[0.0; M_LEN]; self.cells()];
        for_each_cell(&mut mac, |i, m| *m = self.macro_of(i));
        mac
    }

    /// Mass, momentum and total energy `sum (rho |u|^2 / 2 + p / (gamma - 1))` (energy only
    /// for `gamma > 1`). With the dual energy the energy is the exact integer sum of the
    /// synchronised total energies ([`CompSim::energy_fixed`]), converted at the end.
    pub fn totals(&self) -> (f64, [f64; 3], f64) {
        let mut mass = 0.0;
        let mut mom = [0.0; 3];
        let mut energy = 0.0;
        for i in 0..self.cells() {
            let m = self.macro_of(i);
            let rho = 1.0 + m[0];
            mass += m[0];
            for a in 0..3 {
                mom[a] += rho * m[1 + a];
            }
            if self.par.gamma > 1.0 {
                let u2 = m[1] * m[1] + m[2] * m[2] + m[3] * m[3];
                energy += 0.5 * rho * u2 + rho * m[M_THETA] / 3.0 / (self.par.gamma - 1.0);
            }
        }
        if let Some(e) = self.energy_fixed() {
            energy = e as f64 * (2.0f64).powi(-crate::thermo::ENERGY_BITS);
        }
        (mass, mom, energy)
    }

    /// Synchronised total energy of every cell at the current time (units of `2^-60`), as the
    /// next macroscopic pass will take it; [`ENERGY_NONE`] without the dual energy.
    pub fn cell_energies(&self) -> Vec<i64> {
        (0..self.cells()).map(|i| self.select(i).e).collect()
    }

    /// Exact sum of the synchronised total energies (units of `2^-60`); `None` without the
    /// dual energy.
    pub fn energy_fixed(&self) -> Option<i128> {
        if !self.dual() {
            return None;
        }
        Some((0..self.cells()).map(|i| i128::from(self.select(i).e)).sum())
    }

    /// Energy the last synchronisation added outside the zone: the sum over the cells that
    /// take their temperature from `A` of (`E` from `A`) minus (`E` the conservative update
    /// would have given), in units of `2^-60`. The conservative fluxes cancel, so this is the whole
    /// change of [`CompSim::energy_fixed`] in the last step. Zero before the first step.
    pub fn energy_resync(&self) -> i128 {
        if !self.dual() || self.steps == 0 {
            return 0;
        }
        (0..self.cells())
            .map(|i| {
                let s = self.select(i);
                if s.source == EnergySource::Energy {
                    0
                } else {
                    i128::from(s.e) - i128::from(self.diag[i].e_fv)
                }
            })
            .sum()
    }

    fn macro_pass(&mut self) {
        let mut sel: Vec<Selected> = Vec::with_capacity(self.cells());
        if self.cells() < PARALLEL_MIN_CELLS {
            sel.extend((0..self.cells()).map(|i| self.select(i)));
        } else {
            sel.par_extend((0..self.cells()).into_par_iter().map(|i| self.select(i)));
        }
        for (i, s) in sel.into_iter().enumerate() {
            let x = self.ext(i);
            self.mac[x] = s.m;
            self.a[i] = s.a;
            self.e[i] = s.e;
            self.source[i] = s.source;
        }
    }

    /// Extended index of the neighbour of extended index `x` along `axis`.
    fn nb(&self, x: usize, axis: usize, dir: i32) -> usize {
        let mut d = [0; 3];
        d[axis] = dir;
        self.xshift(x, d)
    }

    fn fluid(&self, x: usize) -> Neighbor<f64> {
        let m = &self.mac[x];
        Neighbor::Fluid {
            drho: m[M_DRHO],
            u: [m[1], m[2], m[3]],
        }
    }

    /// Velocity and density gradients of cell `i` by central differences (collision.md
    /// section 7); next to an open face the boundary cell's state is the neighbour.
    pub fn gradient(&self, i: usize) -> Gradients<f64> {
        self.gradient_at(self.ext(i))
    }

    fn gradient_at(&self, x: usize) -> Gradients<f64> {
        let m = &self.mac[x];
        let center = [m[1], m[2], m[3]];
        let mut g = Gradients::zero();
        for axis in 0..3 {
            let minus = self.fluid(self.nb(x, axis, -1));
            let plus = self.fluid(self.nb(x, axis, 1));
            g.u[axis] = gradient_row(&self.lat, &center, &minus, &plus);
            g.rho[axis] = density_slope(m[M_DRHO], &minus, &plus);
        }
        g
    }

    /// `Gamma_a` of a cell: the theta part `rho u_a (1 - theta)` of the defect of the third
    /// diagonal moment, and with `cubic_fd` also the cubic part `- rho u_a^3`.
    fn defect_flux(&self, x: usize, axis: usize) -> f64 {
        let m = &self.mac[x];
        let rho = 1.0 + m[M_DRHO];
        let u = m[1 + axis];
        let mut g = 1.0 - m[M_THETA];
        if self.par.cubic_fd {
            g -= u * u;
        }
        rho * u * g
    }

    /// Defect source `S_a = d_a Gamma_a` (spec 4.2).
    fn defect_source(&self, x: usize) -> [f64; 3] {
        let thermal = self.par.cubic_fd || self.par.gamma != 1.0;
        if self.par.defect == DefectScheme::Off || !thermal {
            return [0.0; 3];
        }
        let m = &self.mac[x];
        let speed = (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]).sqrt();
        // Upwind weight of the characteristic scheme (`upwind_mach`).
        let beta = match self.par.defect {
            DefectScheme::Characteristic => {
                let mach = speed / sound_speed(m[M_THETA], self.par.gamma);
                let [lo, hi] = self.par.upwind_mach;
                if hi > lo {
                    ((mach - lo) / (hi - lo)).clamp(0.0, 1.0)
                } else if mach >= lo {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        let mut s = [0.0; 3];
        for (axis, sa) in s.iter_mut().enumerate() {
            if self.n[axis] == 1 {
                continue;
            }
            let (im, ip) = (self.nb(x, axis, -1), self.nb(x, axis, 1));
            let (gm, g0, gp) = (
                self.defect_flux(im, axis),
                self.defect_flux(x, axis),
                self.defect_flux(ip, axis),
            );
            let central = (gp - gm) * 0.5;
            let u = m[1 + axis];
            *sa = match self.par.defect {
                DefectScheme::Central => central,
                DefectScheme::Upwind => {
                    if u >= 0.0 {
                        g0 - gm
                    } else {
                        gp - g0
                    }
                }
                // central - beta (u_a / |u|) (second difference) / 2
                DefectScheme::Characteristic => {
                    if beta > 0.0 && speed > 0.0 {
                        central - beta * (u / speed) * (gp - 2.0 * g0 + gm) * 0.5
                    } else {
                        central
                    }
                }
                DefectScheme::Off => 0.0,
            };
        }
        s
    }

    /// Sensor value `psi` and added bulk viscosity of a cell (spec section 7).
    fn sensor(&self, x: usize, g: &Gradients<f64>) -> (f64, f64) {
        sensor_of(
            &g.u,
            self.mac[x][M_THETA],
            self.par.gamma,
            &self.par.sensor,
        )
    }

    /// Coefficients of the Gibbs relation `dE = a drho + u . dj + c d(rho A)` of a stored
    /// cell (spec 6.4): `a = p / rho - |u|^2 / 2`, `c = rho^(gamma - 1) / (3 (gamma - 1))`
    /// (`T ds = c dA / rho` with `T = theta / 3`), and the pressure `p = rho theta / 3`.
    fn gibbs(&self, j: usize) -> (f64, f64, f64) {
        let m = &self.mac[j];
        let rho = 1.0 + m[M_DRHO];
        let gamma = self.par.gamma;
        let p = rho * m[M_THETA] * self.lat.third;
        let a = p / rho - (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]) * 0.5;
        let c = rho_pow(rho, gamma) / (3.0 * (gamma - 1.0));
        (a, c, p)
    }

    /// Flux of the total energy through the face between cell `l` and its `+axis` neighbour
    /// `r` in the step that produced the post-collision values `post` (spec 6.4), in the
    /// fixed-point format (`None` when it is not representable, in a run that has blown up),
    /// and the sensor value on the face. It is computed once per face, so the cells on its
    /// two sides lose and gain the same integer.
    ///
    /// The lattice moves mass and momentum across the face with its populations. A
    /// population that changes more than one coordinate is followed through the faces of the
    /// cells on its way, every order of its axes with equal weight. With the face means
    /// (the two cells' values, halved) of the coefficients of [`CompSim::gibbs`], the flux is
    ///
    /// `F_E = a F_rho + u . F_j + c F_A - (p u_n) + heat`,
    ///
    /// where `F_rho` and `F_j` are the mass and momentum the populations carry across, and
    /// `F_A` the entropy variable they carry (each with the `A` of the cell it left, plus the
    /// face mean of the cells' central fluxes `(p / 2) dA/dx`, which takes back the diffusion
    /// `(p / 2) grad A` of that transport). Linearised about a uniform state, the change of
    /// `E` a cell then gets is exactly the one the Gibbs relation asks for, with the cell's
    /// changes of mass and momentum and with the entropy change of that transport of `A`: the
    /// entropy mode moves as that transport (which is stable) whatever the lattice does to
    /// sound and shear. The viscous work comes with `F_j`, which holds the post-collision
    /// stress. `heat` is `- gamma / (3 (gamma - 1)) kappa (theta_r - theta_l)`, `kappa` of the
    /// face state with the molecular and WALE viscosity.
    fn face_flux(&self, post: &[[f64; Q]], l: usize, axis: usize) -> (Option<i64>, f64) {
        let par = &self.par;
        let gamma = par.gamma;
        let r = self.nb(l, axis, 1);
        let vel = |j: usize| {
            let m = &self.mac[j];
            [m[1], m[2], m[3]]
        };
        let (ml, mr) = (&self.mac[l], &self.mac[r]);
        let (ul, ur) = (vel(l), vel(r));
        let rho_f = 1.0 + (ml[M_DRHO] + mr[M_DRHO]) * 0.5;
        let theta_f = (ml[M_THETA] + mr[M_THETA]) * 0.5;
        let u_f = [0, 1, 2].map(|k| (ul[k] + ur[k]) * 0.5);
        // face gradient g[d][k] = d u_k / d x_d, for the face sensor and WALE
        let mut g = [[0.0; 3]; 3];
        for (d, row) in g.iter_mut().enumerate() {
            if d == axis {
                *row = [0, 1, 2].map(|k| ur[k] - ul[k]);
            } else {
                let (lp, lm) = (vel(self.nb(l, d, 1)), vel(self.nb(l, d, -1)));
                let (rp, rm) = (vel(self.nb(r, d, 1)), vel(self.nb(r, d, -1)));
                *row = [0, 1, 2].map(|k| ((lp[k] - lm[k]) + (rp[k] - rm[k])) * 0.25);
            }
        }
        let (psi, _) = sensor_of(&g, theta_f, gamma, &par.sensor);
        let nu = kinematic_viscosity(par, rho_f, theta_f);
        let nu_t = if par.base.c_wale != 0.0 {
            wale(&g, par.base.c_wale)
        } else {
            0.0
        };
        let (a_l, c_l, p_l) = self.gibbs(l);
        let (a_r, c_r, p_r) = self.gibbs(r);
        let a_f = (a_l + a_r) * 0.5;
        let c_f = (c_l + c_r) * 0.5;
        let pu_f = (p_l * ul[axis] + p_r * ur[axis]) * 0.5;
        // populations across the face
        let mut carried = 0.0;
        for q in 0..Q {
            let c = C[q];
            if c[axis] == 0 {
                continue;
            }
            let (base, sign) = if c[axis] > 0 { (l, 1.0) } else { (r, -1.0) };
            let mut others = [0usize; 2];
            let mut k = 0;
            for (b, &cb) in c.iter().enumerate() {
                if b != axis && cb != 0 {
                    others[k] = b;
                    k += 1;
                }
            }
            let others = &others[..k];
            let unit = a_f + (u_f[0] * f64::from(c[0]) + u_f[1] * f64::from(c[1]))
                + u_f[2] * f64::from(c[2]);
            // the axes crossed before `axis`: any subset, weighted by the share of orders
            for subset in 0..(1usize << others.len()) {
                let mut back = [0i32; 3];
                let mut before = 0;
                for (k, &b) in others.iter().enumerate() {
                    if subset & (1 << k) != 0 {
                        back[b] = -c[b];
                        before += 1;
                    }
                }
                let weight = PATH_WEIGHT[others.len()][before];
                let x = self.xshift(base, back);
                let fx = self.lat.w[q] + post[x][q];
                carried += weight * sign * fx * (unit + c_f * self.mac[x][M_A]);
            }
        }
        // the transport of A above diffuses it by (p / 2) grad A; take it back
        let (ll, rr) = (self.nb(l, axis, -1), self.nb(r, axis, 1));
        let j_l = p_l * ((mr[M_A] - self.mac[ll][M_A]) * 0.5) * 0.5;
        let j_r = p_r * ((self.mac[rr][M_A] - ml[M_A]) * 0.5) * 0.5;
        let anti = c_f * ((j_l + j_r) * 0.5);
        let kappa = rho_f * nu / par.prandtl + rho_f * nu_t / par.prandtl_t;
        let wide = ((mr[M_THETA] - self.mac[ll][M_THETA]) + (self.mac[rr][M_THETA] - ml[M_THETA])) * 0.25;
        let dtheta = conduction_difference(gamma * kappa / rho_f, mr[M_THETA] - ml[M_THETA], wide);
        let heat = -(gamma / (3.0 * (gamma - 1.0))) * kappa * dtheta;
        (energy_to_fix_checked(carried + anti - pu_f + heat), psi)
    }

    /// The changes of the checkerboard filter (spec 9.1) for the box's cells, from the
    /// conserved values of time n (after the macroscopic pass). [`CompSim::checkerboard_state`]
    /// puts them into the state before the collision (the rule of the spec), the experiment
    /// [`CompSim::checkerboard`] into the post-collision populations. The change of mass goes
    /// into the rest population and that of momentum into the two populations of each axis,
    /// half each, so that they leave the mass alone. Every vertex is evaluated once and
    /// its four cells take the same values: the total energy sum stays exact, the mass and
    /// momentum sums change by rounding only. A vertex needs its four cells inside the box (or
    /// across a periodic face). Returns the change of the stored total energy of every cell
    /// (fixed point) when the box keeps one; a filter that is off, or a box with fewer than two
    /// axes, changes nothing.
    fn checkerboard_deltas(&self) -> Option<Vec<([f64; 4], i64)>> {
        let cb = self.par.checkerboard?;
        let planes: Vec<[usize; 2]> = [[0, 1], [0, 2], [1, 2]]
            .into_iter()
            .filter(|p| self.n[p[0]] > 1 && self.n[p[1]] > 1)
            .collect();
        if planes.is_empty() {
            return None;
        }
        let energy = self.dual();
        let cells = self.cells();
        // the neighbour of cell i at dir along axis a, wrapped on a periodic axis
        let next = |i: usize, a: usize, dir: i64| -> Option<usize> {
            let mut c = self.coords(i).map(|v| v as i64);
            c[a] += dir;
            if c[a] < 0 || c[a] >= self.n[a] as i64 {
                if self.halo[a] != 0 {
                    return None;
                }
                c[a] = c[a].rem_euclid(self.n[a] as i64);
            }
            Some(self.index(c[0] as usize, c[1] as usize, c[2] as usize))
        };
        // (drho, j), the stored total energy and the in-plane excess h of each plane
        let mut state = vec![([0.0f64; 4], ENERGY_NONE, [0.0f64; 3]); cells];
        for_each_cell(&mut state, |i, st| {
            let (drho, j) = mass_and_momentum(&self.f[i]);
            let rho = 1.0 + drho;
            let theta = self.mac[self.ext(i)][M_THETA];
            let w = [0, 1, 2].map(|a| j[a] / rho);
            let mut h = [0.0; 3];
            for (k, p) in planes.iter().enumerate() {
                h[k] = w[p[0]] * w[p[0]] + w[p[1]] * w[p[1]] - cb.onset * theta / 3.0;
            }
            *st = ([drho, j[0], j[1], j[2]], self.e[i], h);
        });
        // t of every vertex, indexed by plane and by its LL cell
        let vertices: Vec<Vec<Vertex>> = (0..planes.len())
            .map(|k| {
                let [a, b] = planes[k];
                let mut v = vec![None; cells];
                for_each_cell(&mut v, |i, out| {
                    let (Some(lr), Some(ul)) = (next(i, a, 1), next(i, b, 1)) else {
                        return;
                    };
                    let Some(ur) = next(lr, b, 1) else {
                        return;
                    };
                    let (ll, lr, ul, ur) = (&state[i], &state[lr], &state[ul], &state[ur]);
                    let excess = ll.2[k].max(lr.2[k]).max(ul.2[k]).max(ur.2[k]);
                    if excess.is_nan() || excess <= 0.0 {
                        return;
                    }
                    let eps = (cb.strength * excess).min(0.5);
                    let t = [0, 1, 2, 3]
                        .map(|m| eps * ((ll.0[m] + ur.0[m]) - (lr.0[m] + ul.0[m])) / 16.0);
                    let e = [ll.1, lr.1, ul.1, ur.1];
                    let te = if energy && e.iter().all(|&x| x != ENERGY_NONE) {
                        // the exact integer difference (the sums may wrap, the difference does not)
                        let d = e[0]
                            .wrapping_add(e[3])
                            .wrapping_sub(e[1].wrapping_add(e[2]));
                        (eps * d as f64 / 16.0).round_ties_even() as i64
                    } else {
                        0
                    };
                    *out = Some((t, te));
                });
                v
            })
            .collect();
        // each cell: minus t of the vertices where it is LL or UR, plus t where it is LR or UL
        let mut delta = vec![([0.0f64; 4], 0i64); cells];
        for_each_cell(&mut delta, |i, out| {
            for (k, &[a, b]) in planes.iter().enumerate() {
                let below = next(i, b, -1);
                let corners = [
                    (Some(i), -1.0),
                    (next(i, a, -1), 1.0),
                    (below, 1.0),
                    (below.and_then(|l| next(l, a, -1)), -1.0),
                ];
                for (ll, sign) in corners {
                    if let Some((t, te)) = ll.and_then(|l| vertices[k][l]) {
                        for m in 0..4 {
                            out.0[m] += sign * t[m];
                        }
                        out.1 += if sign > 0.0 { te } else { -te };
                    }
                }
            }
        });
        Some(delta)
    }

    /// Puts the change `dq` of (drho, j) into the populations `p` of one cell.
    fn put_change(p: &mut [f64; Q], dq: &[f64; 4]) {
        let (rest, axes) = rest_and_axes();
        p[rest] += dq[0];
        for (a, &(plus, minus)) in axes.iter().enumerate() {
            let half = 0.5 * dq[1 + a];
            if half != 0.0 {
                p[plus] += half;
                p[minus] -= half;
            }
        }
    }

    /// Experiment: the filter on the post-collision populations (the moving populations take
    /// the momentum change to the neighbours). Returns the energy change of every cell.
    fn checkerboard(&self, post: &mut [[f64; Q]]) -> Option<Vec<i64>> {
        if self.par.checkerboard?.stage != crate::params::FilterStage::Post {
            return None;
        }
        let delta = self.checkerboard_deltas()?;
        for (i, (dq, _)) in delta.iter().enumerate() {
            if dq.iter().any(|&v| v != 0.0) {
                Self::put_change(&mut post[self.ext(i)], dq);
            }
        }
        self.dual().then(|| delta.iter().map(|d| d.1).collect())
    }

    /// The filter on the state of time n, after the macroscopic pass: the populations and
    /// the stored energy of the cells it changes, which then take their macroscopic values
    /// again.
    ///
    /// Under the total energy scheme a changed cell keeps the energy the macroscopic pass
    /// synchronised, with the filter's change, and takes its temperature from it: also in the
    /// first step, where no cell has a stored energy yet, and in a cell whose stored energy
    /// was rejected. The energy sum is then exact from the first step on. Under the dual
    /// scheme the energy changes only where the temperature comes from it; a cell outside the
    /// zone takes its temperature from the entropy variable again, as the scheme has it.
    fn checkerboard_state(&mut self) {
        let Some(cb) = self.par.checkerboard else {
            return;
        };
        if cb.stage != crate::params::FilterStage::State {
            return;
        }
        let Some(delta) = self.checkerboard_deltas() else {
            return;
        };
        let total = self.par.energy == EnergyScheme::Total;
        let mut changed = false;
        for (i, (dq, de)) in delta.iter().enumerate() {
            let mass = dq.iter().any(|&v| v != 0.0);
            // the cell keeps a stored energy through the filter
            let keeps =
                self.source[i] == EnergySource::Energy || (total && self.e[i] != ENERGY_NONE);
            let energy = *de != 0 && keeps;
            if !mass && !energy {
                continue;
            }
            changed = true;
            if mass {
                Self::put_change(&mut self.f[i], dq);
            }
            if energy {
                self.e[i] += de;
            }
            // outside the zone of the dual scheme the temperature comes from the entropy
            // variable again
            if !keeps {
                self.e[i] = ENERGY_NONE;
            }
            let sel = self.select(i);
            let x = self.ext(i);
            self.mac[x] = sel.m;
            self.a[i] = sel.a;
            self.e[i] = sel.e;
            self.source[i] = sel.source;
        }
        if changed && self.halo != [0; 3] {
            self.fill_ghost_macro();
        }
    }

    /// Conservative update of the total energy (spec 6.4), after the collision pass that
    /// wrote `post`: `E + W_e - sum of the outflows through the six faces`, with `W_e` the
    /// work of the body force in the collision of the cell (`work`, force.md 2.3, F-D1). Also
    /// the largest sensor value on the faces of every cell.
    fn energy_pass(&mut self, post: &[[f64; Q]], work: &[i64]) -> (Vec<i64>, Vec<f64>) {
        let cells = self.cells();
        let ext_cells = self.mac.len();
        // the faces of the box's cells on their + side, and on an open axis also the faces
        // between the first boundary layer and the box on the - side
        let face = |l: usize| -> [(Option<i64>, f64); 3] {
            let c = self.ext_coords(l);
            let inside = self.inside(c);
            [0, 1, 2].map(|axis| {
                let wanted = inside || {
                    let mut r = c;
                    r[axis] += 1;
                    c[axis] == -1 && self.inside(r)
                };
                if self.n[axis] == 1 || !wanted {
                    (Some(0), 0.0)
                } else {
                    self.face_flux(post, l, axis)
                }
            })
        };
        let flux: Vec<[(Option<i64>, f64); 3]> = if ext_cells < PARALLEL_MIN_CELLS {
            (0..ext_cells).map(face).collect()
        } else {
            (0..ext_cells).into_par_iter().map(face).collect()
        };
        if self.halo != [0; 3] {
            self.count_face_energy(&flux);
        }
        // a flux that is not representable (a run that has blown up) leaves the cell without
        // a valid energy: it takes its temperature from the entropy variable
        let update = |i: usize| -> (i64, f64) {
            let x = self.ext(i);
            let mut out = Some(0i64);
            let mut psi_face = 0.0f64;
            for axis in 0..3 {
                let (fp, pp) = flux[x][axis];
                let (fm, pm) = flux[self.nb(x, axis, -1)][axis];
                out = out.and_then(|o| Some(o.wrapping_add(fp?).wrapping_sub(fm?)));
                psi_face = psi_face.max(pp).max(pm);
            }
            // the collision added the work (no force: W_e = 0)
            let e_c = add_work(self.e[i], work[i]);
            let e = match out {
                Some(o) if e_c != ENERGY_NONE => Some(e_c.wrapping_sub(o)),
                _ => None,
            };
            (e.unwrap_or(ENERGY_NONE), psi_face)
        };
        if cells < PARALLEL_MIN_CELLS {
            (0..cells).map(update).unzip()
        } else {
            (0..cells).into_par_iter().map(update).unzip()
        }
    }

    /// Adds the energy face fluxes between the box and its boundary cells to the face
    /// counters, signed into the box (spec 14.5). A flux that is not representable (a run that
    /// has blown up) is left out.
    fn count_face_energy(&mut self, flux: &[[(Option<i64>, f64); 3]]) {
        let mut add = [0i128; FACES];
        for x in 0..flux.len() {
            let c = self.ext_coords(x);
            for axis in 0..3 {
                if self.halo[axis] == 0 {
                    continue;
                }
                let n = self.n[axis] as i64;
                let mut r = c;
                r[axis] += 1;
                let (face, sign) = if c[axis] == -1 && self.inside(r) {
                    (2 * axis, 1)
                } else if c[axis] == n - 1 && self.inside(c) {
                    (2 * axis + 1, -1)
                } else {
                    continue;
                };
                if let Some(f) = flux[x][axis].0 {
                    add[face] += sign * i128::from(f);
                }
            }
        }
        for (t, v) in self.tally.iter_mut().zip(add) {
            t.energy += v;
        }
    }

    /// Adds the mass and momentum that the streaming of `post` moves across each face
    /// (`docs/spec/boundary.md` 9): for every population that comes in from a boundary cell,
    /// the one that leaves in the opposite direction.
    fn count_face_mass(&mut self, post: &[[f64; Q]]) {
        let mut mass = [lbm_ref::Dd::ZERO; FACES];
        let mut mom = [[lbm_ref::Dd::ZERO; 3]; FACES];
        for i in 0..self.cells() {
            let c = self.coords(i);
            let edge = (0..3).any(|a| {
                self.halo[a] != 0 && (c[a] == 0 || c[a] + 1 == self.n[a])
            });
            if !edge {
                continue;
            }
            let x = self.ext(i);
            for q in 0..Q {
                let b = self.xshift(x, [-C[q][0], -C[q][1], -C[q][2]]);
                if self.inside(self.ext_coords(b)) {
                    continue;
                }
                let face = self.owner_of(b);
                let (f_in, f_out) = (post[b][q], post[x][OPP[q]]);
                mass[face] = mass[face] + lbm_ref::Dd::from(f_in) - lbm_ref::Dd::from(f_out);
                for a in 0..3 {
                    if C[q][a] != 0 {
                        let v = lbm_ref::Dd::from(f_in) + lbm_ref::Dd::from(f_out);
                        mom[face][a] = mom[face][a] + v * lbm_ref::Dd::from(f64::from(C[q][a]));
                    }
                }
            }
        }
        for (k, t) in self.tally.iter_mut().enumerate() {
            t.mass = t.mass + mass[k];
            for a in 0..3 {
                t.momentum[a] = t.momentum[a] + mom[k][a];
            }
        }
    }

    /// Collision of cell `i`, its new entropy variable and the work of the body force in the
    /// units of `E`.
    fn update_cell(&self, i: usize) -> ([f64; Q], f64, CellDiag, i64) {
        let par = &self.par;
        let x = self.ext(i);
        let m = &self.mac[x];
        let rho = 1.0 + m[M_DRHO];
        let theta = m[M_THETA];
        let grad = if self.use_gradient {
            Some(self.gradient_at(x))
        } else {
            None
        };
        let (psi, zeta_a) = match &grad {
            Some(g) => self.sensor(x, g),
            None => (0.0, 0.0),
        };
        let mut sigma = par.base.sigma;
        if let Some(sch) = &par.sigma_schedule {
            let speed = (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]).sqrt();
            sigma = sigma.min(sch.at(speed / sound_speed(theta, par.gamma)));
        }
        if psi > 0.0 {
            sigma -= (sigma - par.sensor.sigma_shock) * psi;
        }
        let ex = CellExtras {
            theta,
            nu: kinematic_viscosity(par, rho, theta),
            source: if grad.is_some() {
                self.defect_source(x)
            } else {
                [0.0; 3]
            },
            zeta_a,
            sigma,
        };
        let col = collide_at(&self.lat, &self.f[i], &ex, grad.as_ref(), &self.force, self.centre(i), par);
        let mut diag = CellDiag {
            psi,
            zeta_a,
            heat: 0.0,
            zone: false,
            psi_face: 0.0,
            e_fv: ENERGY_NONE,
        };
        let a_new = if par.entropy && par.gamma != 1.0 {
            let (a, heat) = self.entropy_step(x, grad.as_ref(), &col);
            diag.heat = heat;
            a
        } else {
            m[M_A]
        };
        (col.f, a_new, diag, col.work_e)
    }

    /// Semi-Lagrangian step of the entropy variable plus conduction and dissipation
    /// (spec section 6). Returns the new value and the source part.
    fn entropy_step(
        &self,
        x: usize,
        grad: Option<&Gradients<f64>>,
        col: &crate::collide::CompCollision,
    ) -> (f64, f64) {
        let par = &self.par;
        let m = &self.mac[x];
        let u = [m[1], m[2], m[3]];
        let a0 = m[M_A];
        // departure point x - u + (1/2) (u . grad) u
        let mut d = [-u[0], -u[1], -u[2]];
        if par.second_order_departure
            && let Some(g) = grad
        {
            for (b, db) in d.iter_mut().enumerate() {
                let adv = u[0] * g.u[0][b] + u[1] * g.u[1][b] + u[2] * g.u[2][b];
                *db += 0.5 * adv;
            }
        }
        let st = [0, 1, 2].map(|a| axis_stencil(d[a], self.n[a]));
        let mut sum = 0.0;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for kz in 0..st[2].n {
            for ky in 0..st[1].n {
                let wyz = st[1].w[ky] * st[2].w[kz];
                for kx in 0..st[0].n {
                    let j = self.xshift(x, [st[0].off[kx], st[1].off[ky], st[2].off[kz]]);
                    let aj = self.mac[j][M_A];
                    sum += st[0].w[kx] * wyz * (aj - a0);
                    let inner = |s: &Axis1, k: usize| {
                        s.n == 1 || s.off[k] == s.inner[0] || s.off[k] == s.inner[1]
                    };
                    if inner(&st[0], kx) && inner(&st[1], ky) && inner(&st[2], kz) {
                        lo = lo.min(aj);
                        hi = hi.max(aj);
                    }
                }
            }
        }
        let mut a = a0 + sum;
        // lo > hi only when the neighbours are not finite (a blown-up run): leave the NaN
        if par.clip && lo <= hi {
            a = a.clamp(lo, hi);
        }
        let mut heat = 0.0;
        if par.heat_sources
            && let Some(g) = grad
        {
            let rho = 1.0 + m[M_DRHO];
            let theta = m[M_THETA];
            let gamma = par.gamma;
            let inv_pr = 1.0 / par.prandtl;
            // conduction: sum over axes of the face fluxes kappa (theta_nb - theta)
            let mu = dynamic_viscosity(par, rho, theta);
            let mu_t = rho * col.nu_t;
            let kappa_t = mu_t / par.prandtl_t;
            let kappa_c = mu * inv_pr + kappa_t;
            let mut cond = 0.0;
            for axis in 0..3 {
                if self.n[axis] == 1 {
                    continue;
                }
                for dir in [-1, 1] {
                    let j = self.nb(x, axis, dir);
                    let mj = &self.mac[j];
                    let rj = 1.0 + mj[M_DRHO];
                    let kj = dynamic_viscosity(par, rj, mj[M_THETA]) * inv_pr + kappa_t;
                    cond += 0.5 * (kappa_c + kj) * (mj[M_THETA] - theta);
                }
            }
            // dissipation 2 mu (S:S - div^2/3) + rho zeta div^2
            let gu = &g.u;
            let div = gu[0][0] + gu[1][1] + gu[2][2];
            let mut ss = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    let s = 0.5 * (gu[a][b] + gu[b][a]);
                    ss += s * s;
                }
            }
            let phi = 2.0 * (mu + mu_t) * (ss - div * div * (1.0 / 3.0)) + rho * col.zeta * div * div;
            heat = a0 / (rho * theta) * (gamma * cond + 3.0 * (gamma - 1.0) * phi);
            a += heat;
        }
        (a, heat)
    }

    /// One time step.
    pub fn step(&mut self) {
        self.macro_pass();
        if self.halo != [0; 3] {
            self.fill_ghost_macro();
        }
        self.checkerboard_state();
        let mut post = std::mem::take(&mut self.scratch);
        let mut a_new = std::mem::take(&mut self.a_new);
        let mut diag = std::mem::take(&mut self.diag);
        let mut work = vec![0i64; self.cells()];
        {
            let results: Vec<([f64; Q], f64, CellDiag, i64)> = if self.cells() < PARALLEL_MIN_CELLS {
                (0..self.cells()).map(|i| self.update_cell(i)).collect()
            } else {
                (0..self.cells())
                    .into_par_iter()
                    .map(|i| self.update_cell(i))
                    .collect()
            };
            for (i, (fp, an, dg, we)) in results.into_iter().enumerate() {
                post[self.ext(i)] = fp;
                a_new[i] = an;
                diag[i] = dg;
                work[i] = we;
            }
        }
        // the checkerboard filter (spec 9.1), on the box's cells before the boundary cells
        // and the layers take their populations
        let filtered_energy = self.checkerboard(&mut post);
        // the boundary cells of open faces take the populations of their images before the
        // layers act on them (spec 14.3), those of symmetry faces after
        if self.halo != [0; 3] {
            self.fill_ghost_post(&mut post, true);
        }
        self.absorb_populations(&mut post);
        self.absorb_entropy(&mut a_new);
        self.apply_pml(&mut post, &work);
        if self.halo != [0; 3] {
            self.fill_ghost_post(&mut post, false);
            self.count_face_mass(&post);
        }
        if self.dual() {
            let (mut e_new, psi_face) = self.energy_pass(&post, &work);
            if let Some(de) = &filtered_energy {
                for (e, &d) in e_new.iter_mut().zip(de) {
                    if d != 0 && *e != ENERGY_NONE {
                        *e += d;
                    }
                }
            }
            self.absorb_energy(&mut e_new, &work);
            self.pml_energy(Some(&mut e_new), &mut a_new, &work);
            let total = self.par.energy == EnergyScheme::Total;
            for i in 0..self.cells() {
                let dg = &mut diag[i];
                dg.e_fv = e_new[i];
                dg.psi_face = psi_face[i];
                dg.zone = total || dg.psi > 0.0 || psi_face[i] > 0.0;
            }
            // experiment: widen the zone by `zone_halo` cells
            let h = self.par.zone_halo as i32;
            let mut zone: Vec<bool> = diag.iter().map(|d| d.zone).collect();
            if h > 0 {
                for (i, z) in zone.iter_mut().enumerate() {
                    for dz in -h..=h {
                        for dy in -h..=h {
                            for dx in -h..=h {
                                let d = [dx, dy, dz];
                                let c = self.coords(i);
                                // neighbours beyond an open face do not count
                                let open_out = (0..3).any(|a| {
                                    let v = c[a] as i64 + i64::from(d[a]);
                                    self.halo[a] != 0 && (v < 0 || v >= self.n[a] as i64)
                                });
                                if !open_out && (0..3).all(|a| self.n[a] > 1 || d[a] == 0) {
                                    *z |= diag[self.shifted(i, d)].zone;
                                }
                            }
                        }
                    }
                }
            }
            for (i, e) in self.e.iter_mut().enumerate() {
                *e = if zone[i] { e_new[i] } else { ENERGY_NONE };
            }
        }
        if !self.dual() {
            self.pml_energy(None, &mut a_new, &work);
        }
        let mut f = std::mem::take(&mut self.f);
        for_each_cell(&mut f, |i, dst| {
            let x = self.ext(i);
            for (q, v) in dst.iter_mut().enumerate() {
                let src = self.xshift(x, [-C[q][0], -C[q][1], -C[q][2]]);
                *v = post[src][q];
            }
        });
        self.f = f;
        self.scratch = post;
        std::mem::swap(&mut self.a, &mut a_new);
        self.a_new = a_new;
        self.diag = diag;
        for &(i, fi, ai) in &self.fixed {
            self.f[i] = fi;
            self.a[i] = ai;
            self.e[i] = ENERGY_NONE;
        }
        self.steps += 1;
    }

    /// Runs `steps` steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Pressure `rho theta / 3` of every cell.
    pub fn pressure(&self) -> Vec<f64> {
        self.macroscopic()
            .iter()
            .map(|m| (1.0 + m[M_DRHO]) * m[M_THETA] / 3.0)
            .collect()
    }

    /// True when every stored value is finite.
    pub fn is_finite(&self) -> bool {
        self.f.iter().all(|c| c.iter().all(|v| v.is_finite()))
            && self.a.iter().all(|v| v.is_finite())
    }

    /// `rho^(gamma - 1)` with this box's gamma (helper for initial states).
    pub fn rho_pow(&self, rho: f64) -> f64 {
        rho_pow(rho, self.par.gamma)
    }
}
