//! Wall columns (`docs/spec/wall_column.md`): on every wall element a line of fine rows normal
//! to the wall that solves the thin layer the cells cannot hold, and gives the cells the wall
//! stress and their tangential velocity back.
//!
//! The elements exchange along the wall through the Voronoi cells of their centres in the
//! tangent plane (first-order upwind finite volumes, explicit; what goes over a Courant number
//! of one, at elements that nearly touch, has the column's own value implicit).
//!
//! The density follows the temperature across the layer at the pressure of the top of the
//! column, the temperature the total enthalpy with the recovery factor of the wall law (the
//! turbulent Prandtl number, `docs/spec/wall_kernel.md` 8.6): adiabatic walls.

use crate::geom::{AxisKind, WallGeometry};
use crate::poly::{HalfSpace, cube_cut, plic_offset};
use crate::sa::{self, inverse_sixth_root};
use crate::sst;
use crate::surfel::Surfel;
use lbm_comp::{CompParams, ViscLaw};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

type V2 = [f64; 2];
type V3 = [f64; 3];

/// Values of a cell the columns read: `drho`, the velocity, `theta` and the two numbers of the
/// turbulence model: `nu~` and nothing, or `k` and `omega` (lattice units of the level).
pub const CELL_VALUES: usize = 7;
/// What a cell under the columns gets back: the change of its velocity, the numbers of its
/// turbulence model, and how much of the cell is of the layer.
pub const CELL_BACK: usize = 6;
/// The inverse of the share of the top's stream that a row of the layer lacks at least: the layer
/// ends where the velocity is within 1 % of the stream outside it (`docs/spec/wall_column.md`
/// 4.2).
const LAYER_STEEP: f64 = 100.0;

/// How much of each row of a column is of the layer, from the cells under the column at the rows
/// (`cells`, the sums of [`WallColumns::cells_rows`]; its first two lines become the velocity of
/// the cells at the rows). The layer is where the cells do not have the speed of the stream of
/// the top: from the wall up to the first row where they have it. The stream has the total
/// pressure of the top, so at the pressure `p` of the cells of a row its speed is
/// `u^2 = u_h^2 - 2 (p - p_h) / rho` with the mean of the two densities. The layer ends in two
/// steps that do not overlap. `own`, how much of a row keeps its own equation ([`over_layer`]):
/// nothing where the cells have 98 % of `u^2`, all of it where they have 97 % or less. `layer`,
/// how much of a row the cells get back and count in their momentum: nothing where the cells
/// have 97 % of `u^2`, all of it where they have 96 % or less. So at no height do the rows hold
/// the velocity of the cells while the cells get that of the rows: neither would decide there,
/// and the layer's edge would stay slow. A row without cells is of the layer in both: what lies
/// under the height of one cell (the cells do not hold it, and [`WallColumns::cells_rows`]
/// leaves it out), and a row that no cell holds (`docs/spec/wall_column.md` 4.2). `top_u`,
/// `top_rho`, `top_theta`: velocity, density and temperature of the top.
fn layer_rows(top_u: [f64; 2], top_rho: f64, top_theta: f64, cells: &mut [Vec<f64>; 5], layer: &mut [f64], own: &mut [f64]) {
    let [cu, cv, cp, cr, cw] = cells;
    let all = top_u[0] * top_u[0] + top_u[1] * top_u[1];
    let ph = top_rho * top_theta;
    let (mut least, mut first) = (1.0f64, true);
    for k in 0..layer.len() {
        let m = cw[k];
        if m <= 0.0 {
            (layer[k], own[k]) = (1.0, 1.0);
            continue;
        }
        let one = 1.0 / m;
        let (u, v, p, rho) = (cu[k] * one, cv[k] * one, cp[k] * one, cr[k] * one);
        (cu[k], cv[k]) = (u, v);
        // (the pressure is a third of density times temperature)
        let stream = all - (4.0 / 3.0) * (p - ph) / (rho + top_rho);
        let lack = if stream > 0.0 { 1.0 - (u * u + v * v) / stream } else { 1.0 };
        least = if first || lack < least { lack } else { least };
        first = false;
        // (as the kernels: one number within 0..2, the row's own part up to 1, the cells' over it)
        let h = (least * LAYER_STEEP - 2.0).clamp(0.0, 2.0);
        (layer[k], own[k]) = (if h > 1.0 { h - 1.0 } else { 0.0 }, if h < 1.0 { h } else { 1.0 });
    }
}

/// A row over the layer holds the velocity of the cells at its height
/// (`docs/spec/wall_column.md` 3.9): of the row's equation of the velocity the part `own` stays
/// ([`layer_rows`]); the rest is the step `to` to the cells' velocity.
#[inline(always)]
fn over_layer(own: f64, to: [f64; 2], lo: &mut f64, di: &mut f64, up: &mut f64, d: &mut [f64; 5]) {
    let over = 1.0 - own;
    *lo *= own;
    *up *= own;
    *di = own * *di + over;
    d[0] = own * d[0] + over * to[0];
    d[1] = own * d[1] + over * to[1];
    d[2] *= own;
    d[3] *= own;
    d[4] *= own;
}
/// No site: the wall ends there.
const NONE: u32 = u32::MAX;
/// Cosine of the turn of the wall within the reach of a column (a third of a radian) above
/// which no column stands (`docs/spec/wall_column.md` 3.8).
const TURN_COS: f64 = 0.944_956_946_314_737_7;
/// Sites worked on by one task.
const TASK: usize = 64;

#[inline(always)]
fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> V3 {
    let l = dot(&a, &a).sqrt();
    a.map(|v| v / l)
}

/// Rows and numbers of the columns.
#[derive(Clone, Copy, Debug)]
pub struct ColumnOptions {
    /// The cells up to this height get their velocity from the columns. The columns reach one
    /// cell further, so that their top takes its values from cells they do not change.
    pub height: f64,
    /// First row and growth of the spacing.
    pub first: f64,
    pub grow: f64,
    /// `nu~` of the stream over `nu`: the start of the columns.
    pub free_stream: f64,
    /// The columns solve `k` and `omega` of the k-omega SST model in place of `nu~`
    /// (`docs/spec/turbulence.md` 14.5), with these values of the stream in lattice units.
    pub sst: Option<sst::Ambient>,
}

/// The fluid of the columns.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)] // one value per set of columns
pub enum ColumnFluid {
    /// Uniform density and the kinematic viscosity.
    Incompressible(f64),
    /// The compressible stepper's model at the level of the wall.
    Compressible(CompParams),
}

impl ColumnFluid {
    /// Temperature ratio given up per half square of the velocity.
    fn recovery(&self) -> f64 {
        match self {
            ColumnFluid::Incompressible(_) => 0.0,
            ColumnFluid::Compressible(p) => p.prandtl_t * (3.0 * (p.gamma - 1.0) / p.gamma),
        }
    }
}

/// A cell (or a part of a cut cell) the columns read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnCell {
    /// Cell of the box, periodic axes wrapped.
    pub cell: [i32; 3],
    /// The node of the wall geometry, `u32::MAX` for a whole cell beyond its band.
    pub node: u32,
}

/// A cell while the columns are made.
#[derive(Clone, Copy, Debug)]
struct Part {
    cell: [i64; 3],
    node: u32,
    volume: f64,
    centroid: V3,
}

impl Part {
    fn place(&self) -> ColumnCell {
        ColumnCell { cell: self.cell.map(|v| v as i32), node: self.node }
    }
}

/// A neighbour of a site in the tangent plane.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Side {
    /// The other site ([`NONE`] where the wall ends: what comes in there is the stream at the
    /// top of the column).
    pub(crate) site: u32,
    /// Edge of the Voronoi cell: outward normal times length over the area of the cell.
    pub(crate) edge: [f64; 2],
    /// Weight of the difference to this site in the least-squares gradient.
    pub(crate) grad: [f64; 2],
    /// Turns a tangent vector of the other site into the frame of this one: the matrix less the
    /// identity.
    pub(crate) turn: [[f64; 2]; 2],
}

/// What a cell under the columns takes from one of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Share {
    /// The cell (index into [`ColumnMesh::under`]).
    pub(crate) cell: u32,
    /// Weight (linear functions along the wall are reproduced).
    pub(crate) w: f64,
    /// Where the cell is from the site, in the site's frame, brought down to the wall: the cell
    /// takes half of the site's gradient over it. Zero for a cell whose shares do not reproduce
    /// linear functions, which takes no gradient (`docs/spec/wall_column.md` 4.2).
    pub(crate) e: [f64; 2],
}

/// A cell under the columns.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Under {
    /// Index into [`ColumnMesh::cells`].
    pub(crate) cell: u32,
    /// Wall normal there.
    pub(crate) n: [f64; 3],
    pub(crate) volume: f64,
    /// The rows that make its mean: first row, and where the weights are.
    pub(crate) row: u32,
    pub(crate) weights: (u32, u32),
}

impl Under {
    /// Mass of the cell with the values `v`.
    #[inline(always)]
    fn mass(&self, v: &[f64; CELL_VALUES]) -> f64 {
        self.volume * (1.0 + v[0])
    }
    /// Its velocity along the wall, and its mass.
    #[inline(always)]
    fn along(&self, v: &[f64; CELL_VALUES]) -> ([f64; 3], f64) {
        let f = dot(&[v[1], v[2], v[3]], &self.n);
        ([v[1] - f * self.n[0], v[2] - f * self.n[1], v[3] - f * self.n[2]], self.mass(v))
    }
}

/// Turns `v`, tangent at `n`, into a tangent vector at `m` (the smallest rotation).
#[inline(always)]
fn turn(v: &V3, n: &V3, m: &V3) -> V3 {
    let f = dot(v, m) / (1.0 + dot(n, m));
    [0, 1, 2].map(|k| v[k] - f * (n[k] + m[k]))
}

#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub surfel: u32,
    pub node: u32,
    pub x: V3,
    pub n: V3,
    pub t: [V3; 2],
    /// Shape operator `d n / d s` (positive on convex walls).
    pub bend: [[f64; 2]; 2],
    /// Area of the Voronoi cell.
    pub cell: f64,
}

/// Lists of several owners one after the other.
#[derive(Clone, Debug)]
pub(crate) struct Lists<T> {
    pub(crate) start: Vec<u32>,
    pub(crate) list: Vec<T>,
}

impl<T> Lists<T> {
    fn new(v: Vec<Vec<T>>) -> Self {
        let mut start = Vec::with_capacity(v.len() + 1);
        let mut list = Vec::with_capacity(v.iter().map(Vec::len).sum());
        start.push(0);
        for q in v {
            list.extend(q);
            start.push(list.len() as u32);
        }
        Lists { start, list }
    }
    fn at(&self, i: usize) -> Range<usize> {
        self.start[i] as usize..self.start[i + 1] as usize
    }
    pub(crate) fn of(&self, i: usize) -> &[T] {
        &self.list[self.at(i)]
    }
}

/// The columns of the walls of a box without their state: where they stand, what they exchange
/// and the cells around them.
pub struct ColumnMesh {
    pub(crate) fluid: ColumnFluid,
    pub(crate) gas: Gas,
    pub(crate) free: f64,
    /// The stream of the k-omega SST model, for columns that solve it.
    pub(crate) sst: Option<sst::Ambient>,
    pub y: Vec<f64>,
    pub(crate) grid: Grid,
    pub sites: Vec<Site>,
    pub(crate) sides: Lists<Side>,
    /// Where the top of each column takes its values: cells and weights.
    pub(crate) tops: Lists<(u32, f64)>,
    /// The cells whose values the columns read; those under them first.
    cells: Vec<ColumnCell>,
    pub(crate) under: Vec<Under>,
    pub(crate) weights: Vec<f64>,
    /// The cells of each site, and for each cell its site and entry in `shares`.
    pub(crate) shares: Lists<Share>,
    pub(crate) of_cell: Lists<(u32, u32)>,
    /// Wall nodes with their own site or the cell whose shares give their stress.
    pub(crate) walls: Vec<(u32, u32, u32)>,
    /// Walls without a column: its top is outside of the fluid, a sharp end of the body is
    /// nearer than its height, or the wall turns within its reach.
    pub skipped: usize,
    /// The place of each site among the columns that stood before the rule of the turning wall
    /// (`docs/spec/wall_column.md` 3.8), and how many those were: the states of files written
    /// without the rule ([`ColumnMesh::state_from_earlier`]).
    pub(crate) earlier: Vec<u32>,
    pub(crate) earlier_sites: usize,
}

/// The columns of the walls of a box.
pub struct WallColumns {
    mesh: ColumnMesh,
    /// The machine has vectors of four numbers.
    wide: bool,
    /// The values of `cells` in a step.
    values: Vec<[f64; CELL_VALUES]>,
    /// Per site its rows: the two components of the velocity and `nu~`, or `k` and `omega`, one
    /// after the other.
    rows: Vec<f64>,
    /// What a step changes them by.
    change: Vec<f64>,
    /// Per site the density of its rows and the pressure rise away from a bent wall.
    air: Vec<f64>,
    /// Viscosity at the wall (dynamic) of the last step.
    mu_w: Vec<f64>,
    /// What [`WallColumns::returns`] found, per cell under the columns.
    back: Vec<[f64; CELL_BACK]>,
    /// The columns have had their first step.
    started: bool,
    // scratch of a step
    got: Vec<[f64; CELL_BACK]>,
    left: Vec<[f64; 3]>,
}

impl std::ops::Deref for WallColumns {
    type Target = ColumnMesh;
    fn deref(&self) -> &ColumnMesh {
        &self.mesh
    }
}

/// Metric of the surface at height `y`: `cof(I + y S)`, `(I + y S)^-1`, `det`.
fn metric(s: &[[f64; 2]; 2], y: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2], f64) {
    let m = [[1.0 + y * s[0][0], y * s[0][1]], [y * s[1][0], 1.0 + y * s[1][1]]];
    let j = (m[0][0] * m[1][1] - m[0][1] * m[1][0]).max(0.1);
    let c = [[m[1][1], -m[1][0]], [-m[0][1], m[0][0]]];
    (c, [[m[1][1] / j, -m[0][1] / j], [-m[1][0] / j, m[0][0] / j]], j)
}
fn mul(m: &[[f64; 2]; 2], v: V2) -> V2 {
    [m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]]
}

// A step works out the change of the rows (spec 5.2): differences of the rows first, everything
// after that is small numbers times coefficients. The kernels (`lbm/wall_column.h`) do the same
// operations in the same order within every row.

/// The gas of the columns: viscosity law and recovery of the temperature.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gas {
    /// Half of the temperature ratio given up per square of the velocity.
    pub(crate) half: f64,
    /// 0 fixed kinematic, 1 fixed dynamic viscosity, 2 Sutherland's law.
    pub(crate) law: i32,
    pub(crate) nu: f64,
    pub(crate) theta_ref: f64,
    pub(crate) s: f64,
    pub(crate) one_s: f64,
}

impl Gas {
    fn of(f: &ColumnFluid) -> Self {
        let (law, nu, theta_ref, s) = match f {
            ColumnFluid::Incompressible(nu) => (0, *nu, 1.0, 0.0),
            ColumnFluid::Compressible(p) => match p.visc {
                ViscLaw::Kinematic => (0, p.base.nu, 1.0, 0.0),
                ViscLaw::Dynamic => (1, p.base.nu, 1.0, 0.0),
                ViscLaw::Sutherland { theta_ref, s } => (2, p.base.nu, theta_ref, s),
            },
        };
        Gas { half: 0.5 * f.recovery(), law, nu, theta_ref, s, one_s: 1.0 + s }
    }
    /// Kinematic viscosity.
    #[inline(always)]
    fn nu(&self, rho: f64, theta: f64) -> f64 {
        if self.law == 0 {
            return self.nu;
        }
        if self.law == 1 {
            return self.nu / rho;
        }
        let t = theta / self.theta_ref;
        self.nu * t * t.sqrt() * self.one_s / (t + self.s) / rho
    }
}

/// Constants of the model (`c_v1^3`, ..).
const C3: f64 = sa::C_V1_3;
const K2: f64 = sa::INV_K2;
const C_W1: f64 = sa::C_B1 / (sa::KAPPA * sa::KAPPA) + (1.0 + sa::C_B2) / sa::SIGMA;

/// Tridiagonal solve with several right-hand sides. `b` becomes the inverse of the pivots.
#[inline(always)]
fn solve<const R: usize>(a: &[f64], b: &mut [f64], c: &[f64], d: &mut [[f64; R]]) {
    let m = b.len();
    let (a, c, d) = (&a[..m], &c[..m], &mut d[..m]);
    b[0] = 1.0 / b[0];
    for j in 1..m {
        let w = a[j] * b[j - 1];
        b[j] = 1.0 / (b[j] - w * c[j - 1]);
        let q = d[j - 1];
        for r in 0..R {
            d[j][r] -= w * q[r];
        }
    }
    for r in 0..R {
        d[m - 1][r] *= b[m - 1];
    }
    for j in (0..m - 1).rev() {
        let q = d[j + 1];
        for r in 0..R {
            d[j][r] = (d[j][r] - c[j] * q[r]) * b[j];
        }
    }
}

// The loops over the rows of a column. Each is a function so that the compiler knows its lines
// do not overlap and works on several rows at a time; all lines have the same length.

/// Metric of a bent wall: `cof(I + y S)` and the determinant.
#[inline(always)]
fn bend_rows(b: &[[f64; 2]; 2], y: &[f64], c00: &mut [f64], c01: &mut [f64], c10: &mut [f64], c11: &mut [f64], det: &mut [f64]) {
    let n = y.len();
    let (c00, c01, c10, c11, det) = (&mut c00[..n], &mut c01[..n], &mut c10[..n], &mut c11[..n], &mut det[..n]);
    for k in 0..n {
        let (a, d) = (1.0 + y[k] * b[0][0], 1.0 + y[k] * b[1][1]);
        let (p, q) = (y[k] * b[0][1], y[k] * b[1][0]);
        let j = a * d - p * q;
        c00[k] = d;
        c01[k] = -q;
        c10[k] = -p;
        c11[k] = a;
        det[k] = if j > 0.1 { j } else { 0.1 };
    }
}

/// What the wall's bend makes of the velocity: `S (I + y S)^-1 u` of one row, from the
/// cofactors and the inverse of the determinant.
#[inline(always)]
fn bent(b: &[[f64; 2]; 2], c: [f64; 4], one: f64, u: f64, v: f64) -> [f64; 2] {
    let w = [(c[0] * u + c[2] * v) * one, (c[1] * u + c[3] * v) * one];
    [b[0][0] * w[0] + b[0][1] * w[1], b[1][0] * w[0] + b[1][1] * w[1]]
}

/// The lines of a site: velocity, the `S` numbers of the turbulence model (`nu~`, or `k` and
/// `omega`), density, pressure rise.
#[derive(Clone, Copy)]
struct Lines<'a, const S: usize> {
    u: &'a [f64],
    v: &'a [f64],
    t: [&'a [f64]; S],
    rho: &'a [f64],
    rise: &'a [f64],
}

/// The velocity a neighbour holds more than the site, in the site's frame. `r`: the rotation
/// into it less the identity.
#[inline(always)]
fn beside(r: &[[f64; 2]; 2], o: [f64; 2], own: [f64; 2]) -> [f64; 2] {
    let (p, q) = (o[0], o[1]);
    [o[0] - own[0] + (r[0][0] * p + r[0][1] * q), o[1] - own[1] + (r[1][0] * p + r[1][1] * q)]
}

/// The exchange with one neighbour. `c`: the cofactors, `per`: the inverse of mass times
/// determinant, `one`: the inverse of the determinant.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn side_rows<const S: usize>(
    e: &Side,
    o: Lines<S>,
    s: Lines<S>,
    fu: &[f64],
    fv: &[f64],
    c00: &[f64],
    c01: &[f64],
    c10: &[f64],
    c11: &[f64],
    per: &[f64],
    one: &[f64],
    rate: &mut [f64],
    gu: &mut [f64],
    gv: &mut [f64],
    gt: &mut [Vec<f64>; 2],
    div: &mut [f64],
    pu: &mut [f64],
    pv: &mut [f64],
) {
    let n = per.len();
    let (edge, grad, r) = (e.edge, e.grad, e.turn);
    let (ou, ov, or, os) = (&o.u[..n], &o.v[..n], &o.rho[..n], &o.rise[..n]);
    let (ot, st) = (o.t.map(|l| &l[..n]), s.t.map(|l| &l[..n]));
    let (u, v, ss) = (&s.u[..n], &s.v[..n], &s.rise[..n]);
    let (c00, c01, c10, c11) = (&c00[..n], &c01[..n], &c10[..n], &c11[..n]);
    let (one, fu, fv) = (&one[..n], &fu[..n], &fv[..n]);
    let (rate, gu, gv) = (&mut rate[..n], &mut gu[..n], &mut gv[..n]);
    let [g0, g1] = gt;
    let gt = [&mut g0[..n], &mut g1[..n]];
    let (div, pu, pv) = (&mut div[..n], &mut pu[..n], &mut pv[..n]);
    for k in 0..n {
        let m = beside(&r, [ou[k], ov[k]], [u[k], v[k]]);
        let (fa, fb) = (or[k] * (u[k] + m[0]), or[k] * (v[k] + m[1]));
        let w = [c00[k] * edge[0] + c01[k] * edge[1], c10[k] * edge[0] + c11[k] * edge[1]];
        let f = 0.5 * ((fu[k] + fa) * w[0] + (fv[k] + fb) * w[1]) * per[k];
        let g = if f < 0.0 { -f } else { 0.0 };
        rate[k] += g;
        gu[k] += g * m[0];
        gv[k] += g * m[1];
        for i in 0..S {
            gt[i][k] += g * (ot[i][k] - st[i][k]);
        }
        // gradients at this height: the inverse metric (cofactors, transposed) on those at the
        // wall
        let d = [(c00[k] * grad[0] + c10[k] * grad[1]) * one[k], (c01[k] * grad[0] + c11[k] * grad[1]) * one[k]];
        div[k] += d[0] * (fa - fu[k]) + d[1] * (fb - fv[k]);
        let p = os[k] - ss[k];
        pu[k] += p * d[0];
        pv[k] += p * d[1];
    }
}

/// Viscosity times density with that of the turbulence.
#[inline(always)]
fn viscosity_rows(rho: &[f64], nu: &[f64], t: &[f64], mu: &mut [f64]) {
    let n = rho.len();
    let (nu, t, mu) = (&nu[..n], &t[..n], &mut mu[..n]);
    for k in 0..n {
        let chi = t[k] / nu[k];
        let q = chi * chi * chi;
        mu[k] = rho[k] * (nu[k] + t[k] * (q / (q + C3)));
    }
}

/// Friction and transport off the wall of the inner rows: the three lines of the equation.
/// `mu` has all rows, the others the inner ones.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn friction_rows(
    mu: &[f64],
    below: &[f64],
    above: &[f64],
    w: &[f64],
    off: &[f64],
    rate: &[f64],
    lo: &mut [f64],
    di: &mut [f64],
    up: &mut [f64],
) {
    let n = w.len();
    let (m0, m1, m2) = (&mu[..n], &mu[1..n + 1], &mu[2..n + 2]);
    let (below, above, off, rate) = (&below[..n], &above[..n], &off[..n], &rate[..n]);
    let (lo, di, up) = (&mut lo[..n], &mut di[..n], &mut up[..n]);
    for k in 0..n {
        let o = off[k];
        let oa = if o > 0.0 { o } else { 0.0 };
        let oc = oa - o;
        let a = -(m1[k] + m0[k]) * (below[k] * w[k]) - oa * below[k];
        let c = -(m1[k] + m2[k]) * (above[k] * w[k]) - oc * above[k];
        lo[k] = a;
        up[k] = c;
        di[k] = 1.0 - a - c + rate[k];
    }
}

/// Production and destruction of `nu~` in the inner rows (the functions of [`crate::sa`]): the
/// source and the part of the destruction that goes to the diagonal. `u`, `v` have all rows.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn turbulence_rows(u: &[f64], v: &[f64], middle: &[f64], iy2: &[f64], nu: &[f64], t: &[f64], src: &mut [f64], dia: &mut [f64]) {
    let n = middle.len();
    let (u0, u2, v0, v2) = (&u[..n], &u[2..n + 2], &v[..n], &v[2..n + 2]);
    let (iy2, nu, t, src, dia) = (&iy2[..n], &nu[..n], &t[..n], &mut src[..n], &mut dia[..n]);
    for k in 0..n {
        let own = t[k];
        let g = [(u2[k] - u0[k]) * (0.5 * middle[k]), (v2[k] - v0[k]) * (0.5 * middle[k])];
        let om = (g[0] * g[0] + g[1] * g[1]).sqrt();
        let y2 = iy2[k];
        let chi = own / nu[k];
        let q = chi * chi * chi;
        // f_v2 with f_v1 = q / (q + c)
        let bar = own * (1.0 - chi * (q + C3) / (q + C3 + chi * q)) * (K2 * y2);
        let less = om + om * (sa::C_2 * sa::C_2 * om + sa::C_3 * bar) / ((sa::C_3 - 2.0 * sa::C_2) * om - bar);
        let st = if bar >= -sa::C_2 * om { om + bar } else { less };
        let r = own * (K2 * y2) / st;
        let r = if r < 10.0 { r } else { 10.0 };
        let r2 = r * r;
        let g = r + sa::C_W2 * (r2 * r2 * r2 - r);
        let g2 = g * g;
        let fw = g * (sa::ROOT_65 * inverse_sixth_root(g2 * g2 * g2 + sa::C_W3_6));
        let out = C_W1 * fw * own * y2;
        src[k] = sa::C_B1 * st * own + out * own;
        dia[k] = 2.0 * out;
    }
}

/// The lines of the equation of `nu~` in the inner rows. `far` (all rows) is what a row gives
/// the diffusion of its neighbours.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn spread_rows(
    nu: &[f64],
    t: &[f64],
    far: &[f64],
    below: &[f64],
    above: &[f64],
    middle: &[f64],
    off: &[f64],
    rate: &[f64],
    dia: &[f64],
    lo: &mut [f64],
    di: &mut [f64],
    up: &mut [f64],
) {
    let n = middle.len();
    let (f0, f2) = (&far[..n], &far[2..n + 2]);
    let (nu, t, below, above) = (&nu[..n], &t[..n], &below[..n], &above[..n]);
    let (off, rate, dia) = (&off[..n], &rate[..n], &dia[..n]);
    let (lo, di, up) = (&mut lo[..n], &mut di[..n], &mut up[..n]);
    const KC: f64 = 0.5 / sa::SIGMA;
    for k in 0..n {
        let o = off[k];
        let oa = if o > 0.0 { o } else { 0.0 };
        let oc = oa - o;
        let own = nu[k] + (1.0 - sa::C_B2) * t[k];
        let a = -(own + f0[k]) * (KC * below[k] * middle[k]) - oa * below[k];
        let c = -(own + f2[k]) * (KC * above[k] * middle[k]) - oc * above[k];
        lo[k] = a;
        up[k] = c;
        di[k] = 1.0 - a - c + rate[k] + dia[k];
    }
}

/// The gradients of velocity and `nu~` (or `k`) along the wall: what a neighbour adds.
#[inline(always)]
fn slope_rows(e: &Side, o: (&[f64], &[f64], &[f64]), s: (&[f64], &[f64], &[f64]), w: &mut [[f64; 12]]) {
    let n = w.len();
    let (ou, ov, ot) = (&o.0[..n], &o.1[..n], &o.2[..n]);
    let (u, v, t) = (&s.0[..n], &s.1[..n], &s.2[..n]);
    let (r, g) = (e.turn, e.grad);
    for k in 0..n {
        let d = beside(&r, [ou[k], ov[k]], [u[k], v[k]]);
        let d = [d[0], d[1], ot[k] - t[k], 0.0];
        for a in 0..4 {
            w[k][4 + a] += g[0] * d[a];
            w[k][8 + a] += g[1] * d[a];
        }
    }
}

// ==================== k-omega SST: begin (turbulence.md 14.5)
/// The gradient of `1 / omega` along the wall: what a neighbour adds.
#[inline(always)]
fn slope_inverse_rows(e: &Side, o: &[f64], s: &[f64], w: &mut [[f64; 12]]) {
    let n = w.len();
    let (o, s) = (&o[..n], &s[..n]);
    let g = e.grad;
    for k in 0..n {
        let d = 1.0 / o[k] - 1.0 / s[k];
        w[k][7] += g[0] * d;
        w[k][11] += g[1] * d;
    }
}

/// The functions of the k-omega SST model at the rows ([`crate::sst`]): `F1`, `F2`, the cross
/// diffusion that the equation of `omega` gets, and the eddy viscosity. The slopes are those
/// across the rows; the wall has no turbulence and the top row the functions and the strain of
/// the row below it.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn blend_rows(
    u: &[f64],
    v: &[f64],
    k: &[f64],
    w: &[f64],
    nu: &[f64],
    y: &[f64],
    middle: &[f64],
    cd_min: f64,
    f1: &mut [f64],
    f2: &mut [f64],
    cross: &mut [f64],
    nut: &mut [f64],
) {
    let n = y.len();
    let last = n - 1;
    let (u, v, k, w, nu, middle) = (&u[..n], &v[..n], &k[..n], &w[..n], &nu[..n], &middle[..n]);
    let (f1, f2, cross, nut) = (&mut f1[..n], &mut f2[..n], &mut cross[..n], &mut nut[..n]);
    (f1[0], f2[0], cross[0], nut[0]) = (1.0, 1.0, 0.0, 0.0);
    let mut strain = 0.0;
    for j in 1..last {
        let h = 0.5 * middle[j];
        let g = [(u[j + 1] - u[j - 1]) * h, (v[j + 1] - v[j - 1]) * h];
        strain = (g[0] * g[0] + g[1] * g[1]).sqrt();
        let gkgw = ((k[j + 1] - k[j - 1]) * h) * ((w[j + 1] - w[j - 1]) * h);
        let b = sst::blend(nu[j], k[j], w[j], y[j], gkgw, cd_min);
        f1[j] = b.f1;
        f2[j] = b.f2;
        cross[j] = (1.0 - b.f1) * b.cross;
        nut[j] = sst::eddy_viscosity(k[j], w[j], strain * b.f2);
    }
    (f1[last], f2[last], cross[last]) = (f1[last - 1], f2[last - 1], 0.0);
    nut[last] = sst::eddy_viscosity(k[last], w[last], strain * f2[last]);
}

/// The lines of the equations of `k` and `omega` in row `j` (an inner row): diffusion and the
/// transport off the wall, with `far` (all rows) the molecular viscosity and what the row's
/// eddy viscosity gives the diffusion.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn spread_row(j: usize, far: &[f64], below: &[f64], above: &[f64], middle: &[f64], off: &[f64]) -> (f64, f64) {
    let o = off[j];
    let oa = if o > 0.0 { o } else { 0.0 };
    let oc = oa - o;
    let a = -(far[j] + far[j - 1]) * (0.5 * below[j] * middle[j]) - oa * below[j];
    let c = -(far[j] + far[j + 1]) * (0.5 * above[j] * middle[j]) - oc * above[j];
    (a, c)
}
// ==================== k-omega SST: end

/// Place on the curve through the cells that keeps neighbours together.
fn along_curve(c: [i64; 3]) -> u64 {
    let spread = |v: i64| {
        let mut x = (v as u64) & 0x1f_ffff;
        x = (x | x << 32) & 0x1f_0000_0000_ffff;
        x = (x | x << 16) & 0x1f_0000_ff00_00ff;
        x = (x | x << 8) & 0x100f_00f0_0f00_f00f;
        x = (x | x << 4) & 0x10c3_0c30_c30c_30c3;
        (x | x << 2) & 0x1249_2492_4924_9249
    };
    spread(c[0]) | spread(c[1]) << 1 | spread(c[2]) << 2
}

fn has_wide_vectors() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The rows' heights and inverse distances.
pub(crate) struct Grid {
    pub(crate) y: Vec<f64>,
    /// Distance to the row below.
    pub(crate) step: Vec<f64>,
    /// Inverse distances to the row below and above, and of half their sum.
    pub(crate) below: Vec<f64>,
    pub(crate) above: Vec<f64>,
    pub(crate) middle: Vec<f64>,
    /// Inverse square of the height.
    pub(crate) square: Vec<f64>,
}

impl Grid {
    fn new(y: &[f64]) -> Self {
        let n = y.len();
        let l = || vec![0.0f64; n];
        let mut g = Grid { y: y.to_vec(), step: l(), below: l(), above: l(), middle: l(), square: l() };
        for k in 0..n {
            if k > 0 {
                g.step[k] = y[k] - y[k - 1];
                g.below[k] = 1.0 / (y[k] - y[k - 1]);
                g.square[k] = 1.0 / (y[k] * y[k]);
            }
            if k + 1 < n {
                g.above[k] = 1.0 / (y[k + 1] - y[k]);
            }
            if k > 0 && k + 1 < n {
                g.middle[k] = 2.0 / (y[k + 1] - y[k - 1]);
            }
        }
        g
    }
}

/// `v` cut into the parts that `start` gives.
fn parts<'a, T>(v: &'a mut [T], start: &[u32]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(start.len().saturating_sub(1));
    let mut rest = v;
    for w in start.windows(2) {
        let (a, b) = rest.split_at_mut((w[1] - w[0]) as usize);
        out.push(a);
        rest = b;
    }
    out
}

/// The wall elements by blocks of cells.
struct Near<'a> {
    n: [i64; 3],
    axes: [AxisKind; 3],
    /// Cells of a block along an axis.
    size: i64,
    home: HashMap<[i64; 3], Vec<(u32, [i64; 3])>>,
    sites: &'a [Site],
}

impl<'a> Near<'a> {
    fn new(geo: &WallGeometry, sites: &'a [Site]) -> Self {
        let size = if (0..3).all(|a| geo.axes[a] != AxisKind::Periodic || geo.n[a].is_multiple_of(4)) { 4 } else { 1 };
        let mut home: HashMap<[i64; 3], Vec<(u32, [i64; 3])>> = HashMap::new();
        for (i, s) in sites.iter().enumerate() {
            let c = geo.nodes[s.node as usize].cell;
            home.entry(c.map(|v| v.div_euclid(size))).or_default().push((i as u32, c));
        }
        Near { n: geo.n.map(|v| v as i64), axes: geo.axes, size, home, sites }
    }

    /// The sites within `r` cells (largest component) of cell `c`, with their offset from `x`:
    /// every image across periodic axes.
    fn each(&self, c: [i64; 3], x: &V3, r: i64, mut f: impl FnMut(u32, V3)) {
        let lo = c.map(|v| (v - r).div_euclid(self.size));
        let hi = c.map(|v| (v + r).div_euclid(self.size));
        for bz in lo[2]..=hi[2] {
            for by in lo[1]..=hi[1] {
                for bx in lo[0]..=hi[0] {
                    let b = [bx, by, bz];
                    // the block in the box, and how far this image of it lies from it
                    let (mut k, mut off) = (b, [0i64; 3]);
                    let mut out = false;
                    for a in 0..3 {
                        if self.axes[a] == AxisKind::Periodic {
                            let m = self.n[a] / self.size;
                            k[a] = b[a].rem_euclid(m);
                            off[a] = (b[a] - k[a]) * self.size;
                        } else if b[a] < 0 || b[a] * self.size >= self.n[a] {
                            out = true;
                        }
                    }
                    if out {
                        continue;
                    }
                    for (i, w) in self.home.get(&k).into_iter().flatten() {
                        if (0..3).all(|a| (w[a] + off[a] - c[a]).abs() <= r) {
                            let q = &self.sites[*i as usize].x;
                            f(*i, [0, 1, 2].map(|a| q[a] + off[a] as f64 - x[a]));
                        }
                    }
                }
            }
        }
    }
}

/// Scratch of one column: a line of its own per number and row.
struct Work {
    /// `cof(I + y S)`, the determinant and its inverse at the rows.
    c: [Vec<f64>; 4],
    det: Vec<f64>,
    one: Vec<f64>,
    /// Inverse of the density, and of the mass of a row per area of the wall.
    light: Vec<f64>,
    per: Vec<f64>,
    /// The flow along the wall.
    flow: [Vec<f64>; 2],
    /// The own lines' steps to the next row: velocity, the numbers of the turbulence model.
    next: [Vec<f64>; 2],
    next_t: [Vec<f64>; 2],
    /// What the sides give: the divergence of the flow, the pressure rise along the wall, how
    /// much of the row comes in and what it brings.
    div: Vec<f64>,
    push: [Vec<f64>; 2],
    rate: Vec<f64>,
    from: [Vec<f64>; 2],
    from_t: [Vec<f64>; 2],
    /// Velocity off the wall.
    v: Vec<f64>,
    nu: Vec<f64>,
    /// Dynamic viscosity with that of the turbulence.
    mu: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    up: Vec<f64>,
    d: Vec<[f64; 5]>,
    e: Vec<[f64; 1]>,
    /// Terms of the equation of `nu~`.
    s: [Vec<f64>; 3],
    /// Weight of each row in the momentum of the cells under the column.
    part: Vec<f64>,
    /// How much of each row is of the layer; the cells under the column at the rows (velocity,
    /// three times the pressure, density, weight).
    layer: Vec<f64>,
    own: Vec<f64>,
    cells: [Vec<f64>; 5],
    /// Velocity and `nu~` (or `k` and `omega`) of the present iteration.
    now: [Vec<f64>; 4],
    /// The k-omega SST model at the rows: `F1`, `F2`, cross diffusion, eddy viscosity, what a
    /// row gives the diffusion of `k` and of `omega`.
    m: [Vec<f64>; 6],
    w: Vec<[f64; 12]>,
}

impl Work {
    fn new(n: usize) -> Self {
        let l = || vec![0.0f64; n];
        let l3 = || [l(), l(), l()];
        Work {
            c: [l(), l(), l(), l()],
            det: l(),
            one: l(),
            light: l(),
            per: l(),
            flow: [l(), l()],
            next: [l(), l()],
            next_t: [l(), l()],
            div: l(),
            push: [l(), l()],
            rate: l(),
            from: [l(), l()],
            from_t: [l(), l()],
            v: l(),
            nu: l(),
            mu: l(),
            a: l(),
            b: l(),
            up: l(),
            d: vec![[0.0; 5]; n],
            e: vec![[0.0; 1]; n],
            s: l3(),
            part: l(),
            layer: l(),
            own: l(),
            cells: [l(), l(), l(), l(), l()],
            now: [l(), l(), l(), l()],
            m: [l(), l(), l(), l(), l(), l()],
            w: vec![[0.0; 12]; n],
        }
    }
}

/// The lines of a site in `rows`: the two of the velocity and `S` of the turbulence model.
#[inline(always)]
fn lines<const S: usize>(v: &[f64], n: usize) -> (&[f64], &[f64], [&[f64]; S]) {
    (&v[..n], &v[n..2 * n], std::array::from_fn(|i| &v[(2 + i) * n..(3 + i) * n]))
}

impl ColumnMesh {
    /// Columns on the wall elements of `geo` (the whole box, or the band around the walls: the
    /// cells beyond it are whole). `None`-like result without any site: no columns.
    pub fn new(geo: &WallGeometry, fluid: ColumnFluid, opt: ColumnOptions) -> Self {
        let h = opt.height;
        let end = h + 1.0;
        let mut y = vec![0.0, opt.first];
        loop {
            let k = y.len();
            // at most half a cell: the value at the top must not reach into the cells under it
            let dy = ((y[k - 1] - y[k - 2]) * opt.grow).min(0.5);
            if y[k - 1] + 1.5 * dy >= end {
                break;
            }
            y.push(y[k - 1] + dy);
        }
        y.push(end);
        // periodic axes wrap
        let wrap = |c: [i64; 3]| -> Option<[i64; 3]> {
            let mut o = c;
            for k in 0..3 {
                if geo.axes[k] == AxisKind::Periodic {
                    o[k] = c[k].rem_euclid(geo.n[k] as i64);
                } else if c[k] < 0 || c[k] >= geo.n[k] as i64 {
                    return None;
                }
            }
            Some(o)
        };
        // is the cell `c` whole, at the height `z` over the wall next to it? Cells the geometry
        // does not hold (beyond its band, and its ghosts) are on one side of the walls
        let whole = |c: [i64; 3]| -> Option<Part> {
            let mut own = geo.nodes_of(c).filter(|&b| !geo.nodes[b].ghost);
            if geo.cell_slot(c).is_some() && !geo.nodes_of(c).any(|b| geo.nodes[b].ghost) {
                let b = own.find(|&b| geo.nodes[b].volume > 0.5)?;
                let v = &geo.nodes[b];
                return Some(Part { cell: c, node: b as u32, volume: v.volume, centroid: v.centroid });
            }
            Some(Part { cell: c, node: NONE, volume: 1.0, centroid: c.map(|v| v as f64 + 0.5) })
        };
        // the values at a point: the cells around it that are whole
        let point = |x: V3| -> Vec<(Part, f64)> {
            let q = x.map(|v| v - 0.5);
            let f = q.map(f64::floor);
            let (mut v, mut s) = (Vec::new(), 0.0);
            for i in 0..8 {
                let d = [i & 1, i >> 1 & 1, i >> 2 & 1];
                let w: f64 = (0..3).map(|k| if d[k] == 1 { q[k] - f[k] } else { 1.0 - q[k] + f[k] }).product();
                let Some(c) = wrap([0, 1, 2].map(|k| f[k] as i64 + d[k] as i64)) else { continue };
                if w <= 0.0 {
                    continue;
                }
                if let Some(b) = whole(c) {
                    v.push((b, w));
                    s += w;
                }
            }
            if s < 0.5 {
                return Vec::new();
            }
            v.into_iter().map(|(b, w)| (b, w / s)).collect()
        };
        let stand = |(i, s): (usize, &Surfel)| -> Site {
            let nn = norm(s.normal);
            let e = if nn[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
            let t1 = norm(cross(&e, &nn));
            let t2 = cross(&nn, &t1);
            Site { surfel: i as u32, node: s.node, x: s.centroid, n: nn, t: [t1, t2], bend: [[0.0; 2]; 2], cell: 0.0 }
        };
        // Where a body ends in a sharp edge its wall does not go on. The pressure changes over the
        // height of a column that close to the edge, so no column stands within its height of one.
        // The last elements of the two sides either stay apart (their Voronoi cells are open
        // there), or the sides share an element: their normals cancel and what is left points
        // along the body, into its wake. (The faces of one wall lie within 60 degrees of their
        // mean, as everywhere below.)
        let wall = |s: &Surfel| !geo.nodes[s.node as usize].ghost && s.area > 0.0;
        let shared = |s: &Surfel| {
            let v = &geo.nodes[s.node as usize];
            dot(&v.wall_vector, &v.wall_vector).sqrt() <= 0.5 * v.wall_area
        };
        let all: Vec<Site> = geo.surfels.iter().enumerate().filter(|(_, s)| wall(s) && !shared(s)).map(stand).collect();
        // the wall goes on beyond an open face of the box
        let inside = |x: &V3| (0..3).all(|a| geo.axes[a] == AxisKind::Periodic || (x[a] > 3.0 && x[a] < geo.n[a] as f64 - 3.0));
        let near = Near::new(geo, &all);
        let open: Vec<bool> = all
            .par_iter()
            .map(|s| inside(&s.x) && Self::voronoi(&near, s, geo.nodes[s.node as usize].cell).0.iter().any(|p| p.1 == usize::MAX))
            .collect();
        let last = all.iter().zip(open).filter(|v| v.1).map(|v| *v.0);
        let ends: Vec<Site> = geo.surfels.iter().enumerate().filter(|(_, s)| wall(s) && shared(s)).map(stand).chain(last).collect();
        let ends = Near::new(geo, &ends);
        let beside = |s: &Site| -> bool {
            let mut found = false;
            ends.each(geo.nodes[s.node as usize].cell, &s.x, h.ceil() as i64 + 1, |_, d| found |= dot(&d, &d) < h * h);
            found
        };
        // The rows of a column are those of a thin layer on a wall that bends little over the
        // column's reach. Where the wall turns more within it (the nose of a section on few
        // cells) the pressure along the wall changes over the height of the column as at a sharp
        // end, and no column stands there either (wall_column.md 3.8).
        let turns = |s: &Site| -> bool {
            let mut found = false;
            near.each(geo.nodes[s.node as usize].cell, &s.x, end.ceil() as i64 + 1, |i, d| {
                let c = dot(&all[i as usize].n, &s.n);
                found |= dot(&d, &d) < end * end && (0.5..TURN_COS).contains(&c);
            });
            found
        };
        // (a site, the cells of its top, and whether the wall turns within its reach)
        type Put = Option<(Site, Vec<(Part, f64)>, bool)>;
        let put: Vec<Put> = geo
            .surfels
            .par_iter()
            .enumerate()
            .filter(|(_, s)| wall(s))
            .map(|q| {
                let site = stand(q);
                if beside(&site) {
                    return None;
                }
                let up = |y: f64| point([0, 1, 2].map(|c| site.x[c] + y * site.n[c]));
                // all of the column has to be in the fluid
                let clear = (2..=end.ceil() as usize).all(|k| !up(k as f64).is_empty());
                let top = up(end);
                (clear && !top.is_empty()).then(|| {
                    let turned = turns(&site);
                    (site, top, turned)
                })
            })
            .collect();
        let walls_with = put.len();
        let mut put: Vec<_> = put.into_iter().flatten().collect();
        // columns that exchange lie near each other in memory
        put.par_sort_by_key(|(s, _, _)| (along_curve(geo.nodes[s.node as usize].cell), s.surfel));
        // the columns that stand are, in this order, those of before the rule of the turning wall
        // without the ones it takes away
        let earlier_sites = put.len();
        let earlier: Vec<u32> = put.iter().enumerate().filter(|(_, p)| !p.2).map(|(i, _)| i as u32).collect();
        let (mut sites, tops): (Vec<Site>, Vec<Vec<(Part, f64)>>) = put.into_iter().filter(|p| !p.2).map(|p| (p.0, p.1)).unzip();
        let skipped = walls_with - sites.len();
        let near = Near::new(geo, &sites);
        type Made = (Vec<Side>, [[f64; 2]; 2], f64);
        let made: Vec<Made> = sites.par_iter().map(|s| Self::around(geo, &near, s, h)).collect();
        // the cells under the columns: whole cells and parts of cut ones within reach of a site
        let reach = h.ceil() as i64 + 2;
        let wide = h + 1.0;
        let close: HashSet<[i64; 3]> = sites
            .par_iter()
            .fold(HashSet::new, |mut set, s| {
                let c = geo.nodes[s.node as usize].cell;
                for k in 0..(2 * reach + 1).pow(3) {
                    let m = 2 * reach + 1;
                    let q = [k % m, k / m % m, k / m / m].map(|v| v - reach);
                    let p = [0, 1, 2].map(|a| c[a] + q[a]);
                    let d = [0, 1, 2].map(|a| p[a] as f64 + 0.5 - s.x[a]);
                    let z = dot(&d, &s.n);
                    // along the wall no more than a cell can be from the foot of its site
                    if (-2.0..wide).contains(&z)
                        && dot(&d, &d) - z * z < 16.0
                        && let Some(p) = wrap(p)
                    {
                        set.insert(p);
                    }
                }
                set
            })
            .reduce(HashSet::new, |mut a, mut b| {
                if a.len() < b.len() {
                    std::mem::swap(&mut a, &mut b);
                }
                a.extend(b);
                a
            });
        let mut close: Vec<[i64; 3]> = close.into_iter().collect();
        close.par_sort_unstable_by_key(|c| along_curve(*c));
        let list: Vec<Part> = close
            .par_iter()
            .flat_map_iter(|&c| {
                let held = geo.cell_slot(c).is_some() && !geo.nodes_of(c).any(|b| geo.nodes[b].ghost);
                let own: Vec<Part> = if held {
                    geo.nodes_of(c)
                        .map(|b| Part { cell: c, node: b as u32, volume: geo.nodes[b].volume, centroid: geo.nodes[b].centroid })
                        .collect()
                } else {
                    vec![Part { cell: c, node: NONE, volume: 1.0, centroid: c.map(|v| v as f64 + 0.5) }]
                };
                own.into_iter()
            })
            .collect();
        type Found = (Part, V3, u32, Vec<f64>, Vec<(u32, f64, V2)>);
        let found: Vec<Found> = list
            .par_iter()
            .filter_map(|v| {
                let (n, rows, from) = Self::foot(geo, &near, v, h, end, reach)?;
                let (row, w) = weights(&y, &rows);
                Some((*v, n, row, w, from))
            })
            .collect();
        let mut cells: Vec<ColumnCell> = found.iter().map(|f| f.0.place()).collect();
        let mut under = Vec::with_capacity(found.len());
        let mut weight = Vec::new();
        let mut shares: Vec<Vec<Share>> = vec![Vec::new(); sites.len()];
        // a cell may have several images of a site in a narrow periodic box
        let mut of_cell: Vec<Vec<(u32, u32)>> = Vec::with_capacity(found.len());
        for (i, (c, n, row, w, from)) in found.iter().enumerate() {
            under.push(Under {
                cell: i as u32,
                n: *n,
                volume: c.volume,
                row: *row,
                weights: (weight.len() as u32, w.len() as u32),
            });
            weight.extend_from_slice(w);
            let mut own = Vec::with_capacity(from.len());
            for &(s, w, e) in from {
                own.push((s, shares[s as usize].len() as u32));
                shares[s as usize].push(Share { cell: i as u32, w, e });
            }
            of_cell.push(own);
        }
        // the cells of a site from the wall up: columns that go through their lists together, as on
        // a GPU, then come to cells over the same rows at the same time
        let place: Vec<Vec<u32>> = shares
            .par_iter_mut()
            .map(|v| {
                let mut order: Vec<u32> = (0..v.len() as u32).collect();
                order.sort_unstable_by_key(|&i| {
                    let u: &Under = &under[v[i as usize].cell as usize];
                    (u.row, u.weights.1, u.cell, i)
                });
                *v = order.iter().map(|&i| v[i as usize]).collect();
                let mut place = vec![0; order.len()];
                for (to, &i) in order.iter().enumerate() {
                    place[i as usize] = to as u32;
                }
                place
            })
            .collect();
        let shares = Lists::new(shares);
        for q in of_cell.iter_mut().flatten() {
            q.1 = shares.start[q.0 as usize] + place[q.0 as usize][q.1 as usize];
        }
        // the cells the tops read: those under the columns already have a place
        let mut index: HashMap<ColumnCell, u32> = cells.iter().enumerate().map(|(i, c)| (*c, i as u32)).collect();
        let tops: Vec<Vec<(u32, f64)>> = tops
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|(c, w)| {
                        let i = *index.entry(c.place()).or_insert_with(|| {
                            cells.push(c.place());
                            cells.len() as u32 - 1
                        });
                        (i, w)
                    })
                    .collect()
            })
            .collect();
        let mut sides = Vec::with_capacity(made.len());
        for (s, (e, b, a)) in sites.iter_mut().zip(made) {
            s.bend = b;
            s.cell = a;
            sides.push(e);
        }
        // the stress of the wall nodes: of their own site, or of the sites near them
        let mut walls: Vec<(u32, u32, u32)> = sites.iter().enumerate().map(|(i, s)| (s.node, i as u32, NONE)).collect();
        let own: HashSet<u32> = walls.iter().map(|w| w.0).collect();
        for (i, v) in under.iter().enumerate() {
            let b = cells[v.cell as usize].node;
            if b != NONE && geo.nodes[b as usize].wall_area > 0.0 && !own.contains(&b) {
                walls.push((b, NONE, i as u32));
            }
        }
        walls.sort_unstable();
        // one stress for a node
        walls.dedup_by_key(|w| w.0);
        ColumnMesh {
            fluid,
            free: opt.free_stream,
            sst: opt.sst,
            sides: Lists::new(sides),
            tops: Lists::new(tops),
            gas: Gas::of(&fluid),
            of_cell: Lists::new(of_cell),
            shares,
            cells,
            under,
            weights: weight,
            walls,
            skipped,
            earlier,
            earlier_sites,
            grid: Grid::new(&y),
            y,
            sites,
        }
    }

    /// The Voronoi cell of a site in its tangent plane among the sites of the same side of the body:
    /// its corners, each with what is behind the edge that starts there (an entry of the list,
    /// `usize::MAX` where the wall does not go on), and the sites with their offsets.
    #[allow(clippy::type_complexity)]
    fn voronoi(near: &Near, s: &Site, c: [i64; 3]) -> (Vec<(V2, usize)>, Vec<(u32, V2)>) {
        let sites = near.sites;
        let mut poly: Vec<(V2, usize)> = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]].iter().map(|&p| (p, usize::MAX)).collect();
        let mut cand: Vec<(u32, V2)> = Vec::new();
        near.each(c, &s.x, 4, |i, d| {
            let l = dot(&d, &d).sqrt();
            if !(1e-9..4.0).contains(&l) || dot(&sites[i as usize].n, &s.n) <= 0.0 {
                return;
            }
            let p = [dot(&d, &s.t[0]), dot(&d, &s.t[1])];
            let q = p[0].hypot(p[1]);
            if q > 0.5 * l {
                cand.push((i, [p[0] * l / q, p[1] * l / q]));
            }
        });
        cand.sort_by(|a, b| a.1[0].hypot(a.1[1]).total_cmp(&b.1[0].hypot(b.1[1])).then(a.0.cmp(&b.0)));
        for (k, (_, d)) in cand.iter().enumerate() {
            let half = 0.5 * (d[0] * d[0] + d[1] * d[1]);
            let f = |p: &V2| p[0] * d[0] + p[1] * d[1] - half;
            if poly.iter().all(|p| f(&p.0) <= 0.0) {
                continue;
            }
            let mut out: Vec<(V2, usize)> = Vec::new();
            for q in 0..poly.len() {
                let (p0, p1) = (poly[q], poly[(q + 1) % poly.len()]);
                let (f0, f1) = (f(&p0.0), f(&p1.0));
                let t = f0 / (f0 - f1);
                let x = [p0.0[0] + t * (p1.0[0] - p0.0[0]), p0.0[1] + t * (p1.0[1] - p0.0[1])];
                match (f0 <= 0.0, f1 <= 0.0) {
                    (true, true) => out.push(p0),
                    (true, false) => {
                        out.push(p0);
                        out.push((x, k));
                    }
                    (false, true) => out.push((x, p0.1)),
                    (false, false) => {}
                }
            }
            poly = out;
        }
        (poly, cand)
    }

    /// The neighbours of a site along the wall, the bend of the wall there and the area of its
    /// Voronoi cell.
    fn around(geo: &WallGeometry, near: &Near, s: &Site, h: f64) -> (Vec<Side>, [[f64; 2]; 2], f64) {
        let sites = near.sites;
        let c = geo.nodes[s.node as usize].cell;
        // curvature: the normals over the height of the column
        let (mut a, mut b) = ([[0.0f64; 2]; 2], [[0.0f64; 2]; 2]);
        near.each(c, &s.x, h.ceil() as i64, |i, d| {
            let o = &sites[i as usize];
            let r = dot(&d, &d).sqrt();
            if r >= h || dot(&o.n, &s.n) < 0.5 {
                return;
            }
            let w = geo.surfels[o.surfel as usize].area * (1.0 - r / h);
            let p = [dot(&d, &s.t[0]), dot(&d, &s.t[1])];
            let q = [dot(&o.n, &s.t[0]), dot(&o.n, &s.t[1])];
            for i in 0..2 {
                for j in 0..2 {
                    a[i][j] += w * p[i] * p[j];
                    b[i][j] += w * q[i] * p[j];
                }
            }
        });
        // a direction without neighbours is flat
        let tr = a[0][0] + a[1][1];
        for (i, v) in a.iter_mut().enumerate() {
            v[i] += 1e-9 * tr + 1e-30;
        }
        let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        let inv = [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]];
        let mut bend = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                bend[i][j] = b[i][0] * inv[0][j] + b[i][1] * inv[1][j];
            }
        }
        let off = 0.5 * (bend[0][1] + bend[1][0]);
        bend[0][1] = off;
        bend[1][0] = off;
        let (poly, cand) = Self::voronoi(near, s, c);
        let m = poly.len();
        let area: f64 = 0.5 * (0..m).map(|q| poly[q].0[0] * poly[(q + 1) % m].0[1] - poly[(q + 1) % m].0[0] * poly[q].0[1]).sum::<f64>();
        type Made = (u32, V2, V2, [[f64; 2]; 2]);
        let mut sides: Vec<Made> = (0..m)
            .map(|q| {
                let (p0, p1) = (poly[q].0, poly[(q + 1) % m].0);
                let edge = [(p1[1] - p0[1]) / area, (p0[0] - p1[0]) / area];
                let (site, d) = if poly[q].1 == usize::MAX { (NONE, [0.0; 2]) } else { cand[poly[q].1] };
                let o = if site == NONE { s } else { &sites[site as usize] };
                let c = o.t.map(|t| turn(&t, &o.n, &s.n));
                (site, edge, d, [0, 1].map(|r| [0, 1].map(|k| dot(&c[k], &s.t[r]) - f64::from(u8::from(r == k)))))
            })
            .collect();
        let mut g = [1e-12, 0.0, 1e-12];
        for e in &sides {
            let d = e.2;
            let l = d[0].hypot(d[1]);
            if l > 0.0 {
                for (g, v) in g.iter_mut().zip([d[0] * d[0], d[0] * d[1], d[1] * d[1]]) {
                    *g += v / (l * l);
                }
            }
        }
        let det = g[0] * g[2] - g[1] * g[1];
        for e in &mut sides {
            let d = e.2;
            let l2 = d[0] * d[0] + d[1] * d[1];
            if l2 > 0.0 {
                e.2 = [(g[2] * d[0] - g[1] * d[1]) / (det * l2), (g[0] * d[1] - g[1] * d[0]) / (det * l2)];
            }
        }
        let sides = sides.into_iter().map(|(site, edge, grad, turn)| Side { site, edge, grad, turn }).collect();
        (sides, bend, area)
    }

    /// The columns over the foot of cell `v`: the wall normal there, the heights its fluid lies
    /// at (from, to, share of the volume) and what it takes from each site. `None` when it is
    /// not under the columns.
    #[allow(clippy::type_complexity)]
    fn foot(
        geo: &WallGeometry,
        near: &Near,
        v: &Part,
        h: f64,
        end: f64,
        reach: i64,
    ) -> Option<(V3, Vec<(f64, f64, f64)>, Vec<(u32, f64, V2)>)> {
        let sites = near.sites;
        // site, height, offset along the wall, area
        let mut all: Vec<(u32, f64, V2, f64)> = Vec::new();
        near.each(v.cell, &v.centroid, reach, |i, d| {
            let s = &sites[i as usize];
            let d = d.map(|v| -v);
            let z = dot(&d, &s.n);
            if !(-1.0..h).contains(&z) {
                return;
            }
            let e = mul(&metric(&s.bend, z.max(0.0)).1, [dot(&d, &s.t[0]), dot(&d, &s.t[1])]);
            if e[0].hypot(e[1]) < 3.0 {
                all.push((i, z, e, geo.surfels[s.surfel as usize].area.max(1e-6)));
            }
        });
        // the wall of this cell is the nearest one
        let far = |q: &(u32, f64, V2, f64)| q.1.max(0.0).hypot(q.2[0].hypot(q.2[1]));
        let first = *all.iter().min_by(|a, b| far(a).total_cmp(&far(b)).then(a.0.cmp(&b.0)))?;
        let least = first.2[0].hypot(first.2[1]);
        if least > 1.5 {
            return None;
        }
        let n0 = sites[first.0 as usize].n;
        all.retain(|q| (q.1 - first.1).abs() < 2.0 && dot(&sites[q.0 as usize].n, &n0) > 0.5);
        all.sort_unstable_by_key(|q| q.0);
        let width = 1.5f64.max(1.5 * least);
        // site, weight, offset, height
        let mut from: Vec<(u32, f64, V2, f64)> = all
            .iter()
            .filter_map(|q| {
                let w = q.3 * (1.0 - q.2[0].hypot(q.2[1]) / width);
                (w > 0.0).then_some((q.0, w, q.2, q.1))
            })
            .collect();
        let sum: f64 = from.iter().map(|v| v.1).sum();
        let mut n = [0.0; 3];
        for q in &mut from {
            q.1 /= sum;
            for k in 0..3 {
                n[k] += q.1 * sites[q.0 as usize].n[k];
            }
        }
        let n = norm(n);
        // offsets in one frame, and the weights that reproduce linear functions
        let t = sites[first.0 as usize].t.map(|t| turn(&t, &n0, &n));
        let at: Vec<V2> = from
            .iter()
            .map(|q| {
                let s = &sites[q.0 as usize];
                let v = turn(&[0, 1, 2].map(|k| q.2[0] * s.t[0][k] + q.2[1] * s.t[1][k]), &s.n, &n);
                [dot(&v, &t[0]), dot(&v, &t[1])]
            })
            .collect();
        let (mut c, mut g) = ([0.0; 2], [0.0; 3]);
        for (q, e) in from.iter().zip(&at) {
            c[0] += q.1 * e[0];
            c[1] += q.1 * e[1];
        }
        for (q, e) in from.iter().zip(&at) {
            let d = [e[0] - c[0], e[1] - c[1]];
            g[0] += q.1 * d[0] * d[0];
            g[1] += q.1 * d[0] * d[1];
            g[2] += q.1 * d[1] * d[1];
        }
        let det = g[0] * g[2] - g[1] * g[1];
        // whether the weights reproduce linear functions at the cell
        let mut exact = false;
        if det > 1e-4 {
            let l = [(g[2] * c[0] - g[1] * c[1]) / det, (g[0] * c[1] - g[1] * c[0]) / det];
            let less: Vec<f64> = at.iter().map(|e| l[0] * (e[0] - c[0]) + l[1] * (e[1] - c[1])).collect();
            // no weight below zero: beside a gap in the sites the cell takes what is inside them
            let part = 1.0 / less.iter().fold(1.0, |a: f64, &v| a.max(v));
            exact = part >= 1.0;
            for (q, v) in from.iter_mut().zip(&less) {
                q.1 *= 1.0 - part * v;
            }
        }
        // the distance from a bent wall
        let z: f64 = from
            .iter()
            .map(|q| {
                let b = mul(&sites[q.0 as usize].bend, q.2);
                q.1 * (q.3 + 0.5 * (b[0] * q.2[0] + b[1] * q.2[1]))
            })
            .sum();
        // the heights of its fluid: slices of the cell along the normal. The wall plane of a cut
        // cell is the one that leaves its volume
        let half = 0.5 * n.iter().map(|v| v.abs()).sum::<f64>();
        let mid = 0.5 * n.iter().sum::<f64>();
        let zc = if v.volume < 1.0 - 1e-9 && z < 1.5 { mid + plic_offset(n.map(|v| -v), v.volume) } else { z };
        let below = |y: f64| cube_cut(&[HalfSpace { m: n, d: y - zc + mid }]).0;
        let (lo, hi) = ((zc - half).max(0.0), zc + half);
        // averaged over the fluid that can reach the cell in a step, one cell wider than its own
        // heights. The own heights of cut cells differ from one to the next along a sloping wall;
        // velocities that follow them push fluid in and out of these cells in every step
        const PARTS: usize = 8;
        let edge = |k: usize| lo + (hi - lo) * k as f64 / PARTS as f64;
        let vol: Vec<f64> = (0..=PARTS).map(|k| below(edge(k))).collect();
        let all = vol[PARTS] - vol[0];
        if all <= 0.0 {
            return None;
        }
        let y = (0..PARTS)
            .map(|k| ((edge(k) - 1.0).max(0.0), (edge(k + 1) + 1.0).min(end), (vol[k + 1] - vol[k]) / all))
            .filter(|v| v.2 > 0.0)
            .collect();
        // half of a site's gradient over the offset of the cell takes the second-order error of
        // exact weights away (`give`). Weights that are not exact belong to a cell whose sites lie
        // on one side of it or on one line, past the last column of a wall that ends or beside a
        // gap: there the same half would carry the one-sided gradient of the last site beyond the
        // sites, and the columns follow the cells in their next step. Such a cell takes the mean
        // of the sites alone (`docs/spec/wall_column.md` 4.2)
        let offset = |e: V2| if exact { e } else { [0.0; 2] };
        Some((n, y, from.into_iter().map(|q| (q.0, q.1, offset(q.2))).collect()))
    }

    /// The cells up to this height are under the columns.
    pub fn height(&self) -> f64 {
        self.y[self.y.len() - 1] - 1.0
    }

    pub fn rows(&self) -> usize {
        self.y.len()
    }

    /// Lines of a site's rows: the two components of the velocity and `nu~`, or `k` and `omega`.
    pub fn lines(&self) -> usize {
        if self.sst.is_some() { 4 } else { 3 }
    }

    /// The stream of the k-omega SST model, for columns that solve it.
    pub fn sst(&self) -> Option<&sst::Ambient> {
        self.sst.as_ref()
    }

    // ==================== k-omega SST: begin (turbulence.md 14.6)
    /// Numbers of the state of all columns when they solve the Spalart-Allmaras model.
    pub fn state_len_nu_tilde(&self) -> usize {
        3 * self.y.len() * self.sites.len()
    }

    /// The state of columns of the k-omega SST model from that of columns of the
    /// Spalart-Allmaras model on the same mesh (turbulence.md 14.6). The velocity of the rows
    /// stays. With the eddy viscosity `nu_t = nu~ f_v1` of a row and its shear `S = |du/dy|`
    /// (over the rows on both sides) the row takes
    /// `omega = max(omega_amb, S / sqrt(beta*), omega of the viscous sublayer)`, where the
    /// production of `k` equals its dissipation in the log layer, and
    /// `k = max(k_amb, nu_t omega)`: its eddy viscosity is that of the file. The wall has no
    /// `k` and Menter's `omega`. The viscosity is the stream's: the first step gives the wall
    /// and the rows in the sublayer the `omega` of their own.
    pub fn sst_state_from_nu_tilde(&self, rows: &[f64]) -> Result<Vec<f64>, String> {
        let Some(amb) = &self.sst else {
            return Err("wall columns: the columns do not solve the k-omega SST model".into());
        };
        let (n, sites) = (self.y.len(), self.sites.len());
        if rows.len() != 3 * n * sites {
            return Err(format!(
                "wall columns: a state of {} numbers for {} of the Spalart-Allmaras model",
                rows.len(),
                3 * n * sites
            ));
        }
        let nu = self.gas.nu;
        let y = &self.grid.y;
        let mut out = vec![0.0; 4 * n * sites];
        for s in 0..sites {
            let (u, v, [t]) = lines::<1>(&rows[3 * n * s..3 * n * (s + 1)], n);
            let o = &mut out[4 * n * s..4 * n * (s + 1)];
            o[..n].copy_from_slice(u);
            o[n..2 * n].copy_from_slice(v);
            o[3 * n] = sst::wall_omega(nu, y[1]);
            for k in 1..n {
                // the top row: over the row below
                let (a, b) = (k - 1, if k + 1 < n { k + 1 } else { k });
                let (du, dv) = (u[b] - u[a], v[b] - v[a]);
                let shear = (du * du + dv * dv).sqrt() / (y[b] - y[a]);
                let nut = sa::eddy_viscosity(if t[k] > 0.0 { t[k] } else { 0.0 }, nu);
                let mut w = shear / sst::ROOT_BETA_STAR;
                let sub = sst::sublayer_omega(nu, self.grid.square[k]);
                if sub > w {
                    w = sub;
                }
                // not below the free stream's (a row without a number takes it too)
                let w = if w > amb.omega { w } else { amb.omega };
                let tk = nut * w;
                o[2 * n + k] = if tk > amb.k { tk } else { amb.k };
                o[3 * n + k] = w;
            }
        }
        Ok(out)
    }
    // ==================== k-omega SST: end

    /// The cells whose values a step reads, in the order it takes them.
    pub fn cells(&self) -> &[ColumnCell] {
        &self.cells
    }

    /// How many of [`ColumnMesh::cells`], from the first on, lie under the columns and get
    /// values back.
    pub fn n_under(&self) -> usize {
        self.under.len()
    }

    /// The rows that make the mean over the fluid of a cell: the first, and their weights.
    #[inline(always)]
    pub(crate) fn over(&self, c: &Under) -> (usize, &[f64]) {
        (c.row as usize, &self.weights[c.weights.0 as usize..(c.weights.0 + c.weights.1) as usize])
    }

    /// Numbers of the state of all columns ([`WallColumns::state`]).
    pub fn state_len(&self) -> usize {
        self.lines() * self.y.len() * self.sites.len()
    }

    /// Numbers of the state of the columns that stood before the rule of the turning wall
    /// (`docs/spec/wall_column.md` 3.8), with `lines` lines a site.
    pub fn state_len_earlier(&self, lines: usize) -> usize {
        lines * self.y.len() * self.earlier_sites
    }

    /// The state of the columns from that of the columns that stood before the rule of the
    /// turning wall, with any number of lines a site: the rows of those that still stand (a file
    /// written without the rule).
    pub fn state_from_earlier(&self, rows: &[f64]) -> Result<Vec<f64>, String> {
        let per = rows.len().checked_div(self.earlier_sites).unwrap_or(0);
        if per == 0 || per * self.earlier_sites != rows.len() || !per.is_multiple_of(self.y.len()) {
            return Err(format!(
                "wall columns: a state of {} numbers for {} columns of {} rows before the rule of the turning wall",
                rows.len(),
                self.earlier_sites,
                self.y.len()
            ));
        }
        let mut out = Vec::with_capacity(per * self.sites.len());
        for &e in &self.earlier {
            out.extend_from_slice(&rows[per * e as usize..per * (e as usize + 1)]);
        }
        Ok(out)
    }

    /// Bytes of the arrays.
    pub fn bytes(&self) -> u64 {
        fn of<T>(v: &[T]) -> usize {
            std::mem::size_of_val(v)
        }
        let lists = of(&self.sides.list) + of(&self.tops.list) + of(&self.shares.list) + of(&self.of_cell.list);
        let cells = of(&self.cells) + of(&self.under) + of(&self.weights) + of(&self.walls);
        let starts = of(&self.sides.start) + of(&self.tops.start) + of(&self.shares.start) + of(&self.of_cell.start);
        (lists + cells + starts + of(&self.sites)) as u64
    }
}

impl WallColumns {
    /// [`ColumnMesh::new`] with columns that have not had their first step.
    pub fn new(geo: &WallGeometry, fluid: ColumnFluid, opt: ColumnOptions) -> Self {
        Self::of(ColumnMesh::new(geo, fluid, opt))
    }

    pub fn of(mesh: ColumnMesh) -> Self {
        let (m, n) = (mesh.sites.len(), mesh.y.len());
        let l = mesh.lines();
        WallColumns {
            back: vec![[0.0; CELL_BACK]; mesh.under.len()],
            got: vec![[0.0; CELL_BACK]; mesh.shares.list.len()],
            values: vec![[0.0; CELL_VALUES]; mesh.cells.len()],
            rows: vec![0.0; l * m * n],
            change: vec![0.0; l * m * n],
            air: vec![1.0; 2 * m * n],
            mu_w: vec![0.0; m],
            left: vec![[0.0; 3]; m],
            started: false,
            wide: has_wide_vectors(),
            mesh,
        }
    }

    /// Per cell under the columns: the change of its velocity and its `nu~` (and nothing), or
    /// its `k` and `omega`.
    pub fn back(&self) -> &[[f64; CELL_BACK]] {
        &self.back
    }

    /// Whether the columns have had their first step.
    pub fn started(&self) -> bool {
        self.started
    }

    /// Velocity in the frame of its site and `nu~` (or `k`) of row `k` of column `s`.
    pub fn row(&self, s: usize, k: usize) -> (V2, f64) {
        let (n, l) = (self.y.len(), self.lines());
        let (u, v, [t]) = lines::<1>(&self.rows[l * n * s..l * n * (s + 1)], n);
        ([u[k], v[k]], t[k])
    }

    /// Velocity in the frame of its site, `k` and `omega` of row `k` of column `s` (columns of
    /// the k-omega SST model).
    pub fn row_sst(&self, s: usize, k: usize) -> (V2, [f64; 2]) {
        assert!(self.sst.is_some(), "the columns do not solve the k-omega SST model");
        let n = self.y.len();
        let (u, v, [t, w]) = lines::<2>(&self.rows[4 * n * s..4 * n * (s + 1)], n);
        ([u[k], v[k]], [t[k], w[k]])
    }

    /// The state to be kept between runs: the rows of every column (site by site the two
    /// components of the velocity and `nu~`, or `k` and `omega`); whether the columns have had
    /// their first step is [`WallColumns::started`].
    pub fn state(&self) -> &[f64] {
        &self.rows
    }

    pub fn set_state(&mut self, rows: &[f64], started: bool) -> Result<(), String> {
        if rows.len() != self.rows.len() {
            return Err(format!("wall columns: a state of {} numbers for {}", rows.len(), self.rows.len()));
        }
        self.rows.copy_from_slice(rows);
        self.started = started;
        Ok(())
    }

    /// Wall stress of a site in its frame (over the density for an incompressible fluid).
    pub fn tau(&self, s: usize) -> V2 {
        self.friction(s)
    }

    #[inline(always)]
    fn friction(&self, s: usize) -> [f64; 2] {
        let (r, n) = (self.lines() * self.y.len() * s + 1, self.y.len());
        [self.rows[r], self.rows[r + n]].map(|v| self.mu_w[s] * v / self.grid.y[1])
    }

    /// The wall nodes the columns give the stress of: node of the geometry, stress, direction.
    pub fn stress(&self) -> Vec<(u32, f64, V3)> {
        let vector = |s: usize| -> [f64; 3] {
            let (f, t) = (self.friction(s), &self.sites[s].t);
            [0, 1, 2].map(|k| f[0] * t[0][k] + f[1] * t[1][k])
        };
        self.walls
            .par_iter()
            .with_min_len(TASK)
            .map(|&(node, site, cell)| {
                let v = if site != NONE {
                    vector(site as usize)
                } else {
                    let mut v = [0.0f64; 3];
                    for &(s, k) in self.of_cell.of(cell as usize) {
                        let (t, w) = (vector(s as usize), self.shares.list[k as usize].w);
                        for a in 0..3 {
                            v[a] += w * t[a];
                        }
                    }
                    v
                };
                let l = dot(&v, &v).sqrt();
                if l > 0.0 { (node, l, v.map(|x| x / l)) } else { (node, 0.0, [1.0, 0.0, 0.0]) }
            })
            .collect()
    }

    /// One step of the columns with the values of [`ColumnMesh::cells`] after a step of the
    /// cells. Afterwards [`WallColumns::stress`] holds the wall stress of the next step and
    /// [`WallColumns::back`] what the cells under the columns get; the first step, which only
    /// makes the first wall stress, gives the cells nothing (returns false).
    pub fn step(&mut self, cells: &[[f64; CELL_VALUES]]) -> bool {
        assert_eq!(cells.len(), self.cells.len(), "wall columns: the values of every cell");
        let gas = !matches!(self.fluid, ColumnFluid::Incompressible(_));
        self.values.par_iter_mut().zip(cells).with_min_len(TASK).for_each(|(v, c)| {
            *v = *c;
            if !gas {
                // density one; the pressure of the cells, a third of 1 + rho', as a temperature
                (v[0], v[4]) = (0.0, 1.0 + v[0]);
            }
        });
        let first = !self.started;
        if first {
            self.start();
        }
        self.advance();
        self.started = true;
        if !first {
            self.returns();
        }
        !first
    }

    /// The start: the velocity of the top on every row off the wall and the `nu~` of the stream.
    /// With the k-omega SST model the rows have the `k` and `omega` of the top, `omega` not
    /// below that of the viscous sublayer; the wall has no `k` and Menter's `omega`.
    fn start(&mut self) {
        let n = self.y.len();
        let free = self.free;
        let l = self.lines();
        for s in 0..self.sites.len() {
            let (u, t, rho, theta) = self.top(s);
            let nu = self.gas.nu(rho, theta);
            if self.sst.is_some() {
                self.rows[l * n * s + 3 * n] = sst::wall_omega(nu, self.grid.y[1]);
                for k in 1..n {
                    let q = l * n * s + k;
                    let sub = sst::sublayer_omega(nu, self.grid.square[k]);
                    let w = if t[1] > sub { t[1] } else { sub };
                    (self.rows[q], self.rows[q + n], self.rows[q + 2 * n], self.rows[q + 3 * n]) = (u[0], u[1], t[0], w);
                }
                continue;
            }
            let nt = free * nu;
            for k in 1..n {
                let q = 3 * n * s + k;
                (self.rows[q], self.rows[q + n], self.rows[q + 2 * n]) = (u[0], u[1], nt);
            }
        }
    }

    /// The cells under column `s` at its rows, sums over the cells that hold a row: their
    /// velocity along the wall in the frame of the site, three times their pressure, their
    /// density, and the weights. Only for the rows over the height of one cell: what lies under
    /// it always is of the layer ([`layer_rows`]), and most rows lie there.
    #[inline(always)]
    fn cells_rows(&self, s: usize, cells: &mut [Vec<f64>; 5]) {
        let t = &self.sites[s].t;
        let k1 = self.grid.y.iter().take_while(|&&y| y <= 1.0).count();
        for l in cells.iter_mut() {
            l.fill(0.0);
        }
        let [cu, cv, cp, cr, cw] = cells;
        for e in self.shares.of(s) {
            let c = &self.under[e.cell as usize];
            let (first, row) = self.over(c);
            let j0 = k1.saturating_sub(first);
            if j0 >= row.len() {
                continue;
            }
            let q = &self.values[c.cell as usize];
            let (z, m) = c.along(q);
            let all = e.w * m;
            let (zu, zv) = (dot(&z, &t[0]), dot(&z, &t[1]));
            let rho = 1.0 + q[0];
            let p = rho * q[4];
            for (j, m) in row.iter().enumerate().skip(j0) {
                let k = first + j;
                let o = all * m;
                cu[k] += o * zu;
                cv[k] += o * zv;
                cp[k] += o * p;
                cr[k] += o * rho;
                cw[k] += o;
            }
        }
    }

    /// Velocity, the numbers of the turbulence model (`nu~`, or `k` and `omega`), density and
    /// temperature at the top of a column.
    #[inline(always)]
    fn top(&self, s: usize) -> ([f64; 2], [f64; 2], f64, f64) {
        let t = &self.sites[s].t;
        let (mut u, mut nt, mut rho, mut theta) = ([0.0f64; 2], [0.0f64; 2], 0.0f64, 0.0f64);
        for &(b, w) in self.tops.of(s) {
            let q = &self.values[b as usize];
            let x = [q[1], q[2], q[3]];
            u[0] += w * dot(&x, &t[0]);
            u[1] += w * dot(&x, &t[1]);
            nt[0] += w * q[5];
            nt[1] += w * q[6];
            rho += w * (1.0 + q[0]);
            theta += w * q[4];
        }
        (u, nt, rho, theta)
    }

    /// Transport along and across the wall, friction, the acceleration that gives the momentum
    /// of the cells, and `nu~`.
    fn advance(&mut self) {
        let n = self.y.len();
        let (mut change, mut air) = (std::mem::take(&mut self.change), std::mem::take(&mut self.air));
        let mut mu_w = std::mem::take(&mut self.mu_w);
        air.par_chunks_mut(2 * n).enumerate().with_min_len(TASK).for_each(|(s, air)| {
            let (rho, rise) = air.split_at_mut(n);
            self.weigh(s, rho, rise);
        });
        let l = self.lines();
        change.par_chunks_mut(l * n).zip(mu_w.par_iter_mut()).enumerate().with_min_len(TASK).for_each_init(
            || Work::new(n),
            |w, (s, (change, m))| {
                #[cfg(target_arch = "x86_64")]
                if self.wide {
                    // Safety: `wide` says that the machine has the instructions
                    *m = unsafe { self.column_wide(s, &air, w, change) };
                    return;
                }
                *m = self.column(s, &air, w, change);
            },
        );
        self.rows.par_chunks_mut(l * n).zip(change.par_chunks(l * n)).with_min_len(TASK).for_each(|(rows, change)| {
            let ((uv, t), (duv, dt)) = (rows.split_at_mut(2 * n), change.split_at(2 * n));
            for (x, d) in uv.iter_mut().zip(duv) {
                *x += *d;
            }
            // nu~, or k: not below zero; omega (no such line with nu~) stays above it
            let ((t, w), (dt, dw)) = (t.split_at_mut(n), dt.split_at(n));
            for (x, d) in t.iter_mut().zip(dt) {
                let v = *x + *d;
                *x = if v > 0.0 { v } else { 0.0 };
            }
            for (x, d) in w.iter_mut().zip(dw) {
                let v = *x + *d;
                *x = if v > 0.0 { v } else { *x };
            }
        });
        self.change = change;
        self.air = air;
        self.mu_w = mu_w;
    }

    /// Density of the rows of a column, and the pressure rise away from a bent wall. The
    /// temperature across the layer has the total enthalpy of the top with the recovery factor
    /// of the wall law, the pressure is that of the top.
    fn weigh(&self, s: usize, rho: &mut [f64], rise: &mut [f64]) {
        let n = self.y.len();
        let (_, _, r, t) = self.top(s);
        let l = self.lines();
        let (u, v, _) = lines::<0>(&self.rows[l * n * s..l * n * (s + 1)], n);
        let b = &self.sites[s].bend;
        let (ul, vl) = (u[n - 1], v[n - 1]);
        let most = ul * ul + vl * vl;
        let (mut sum, mut last) = (0.0f64, 0.0f64);
        for j in 0..n {
            let (u, v) = (u[j], v[j]);
            rho[j] = r * t / (t + self.gas.half * (most - u * u - v * v));
            let y = self.grid.y[j];
            let (a, d) = (1.0 + y * b[0][0], 1.0 + y * b[1][1]);
            let (p, q) = (y * b[0][1], y * b[1][0]);
            let det = a * d - p * q;
            let one = 1.0 / if det > 0.1 { det } else { 0.1 };
            let w = bent(b, [d, -q, -p, a], one, u, v);
            let x = rho[j] * (u * w[0] + v * w[1]);
            sum += 0.5 * (x + last) * self.grid.step[j];
            rise[j] = sum;
            last = x;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn column_wide(&self, s: usize, air: &[f64], x: &mut Work, change: &mut [f64]) -> f64 {
        self.column(s, air, x, change)
    }

    /// The step of column `s`: what its rows change by into `change`; the viscosity at the wall.
    #[inline(always)]
    fn column(&self, s: usize, air: &[f64], x: &mut Work, change: &mut [f64]) -> f64 {
        if self.sst.is_some() { self.column_of::<2>(s, air, x, change) } else { self.column_of::<1>(s, air, x, change) }
    }

    /// [`WallColumns::column`] with `S` numbers of the turbulence model: `nu~` of the
    /// Spalart-Allmaras model, or `k` and `omega` of the k-omega SST model.
    #[inline(always)]
    fn column_of<const S: usize>(&self, s: usize, air: &[f64], x: &mut Work, change: &mut [f64]) -> f64 {
        let n = self.y.len();
        let last = n - 1;
        let frame = &self.sites[s];
        let g = &self.grid;
        let y = &g.y[..n];
        let at = |s: usize| {
            let (u, v, t) = lines::<S>(&self.rows[(2 + S) * n * s..(2 + S) * n * (s + 1)], n);
            Lines { u, v, t, rho: &air[2 * n * s..2 * n * s + n], rise: &air[2 * n * s + n..2 * n * (s + 1)] }
        };
        let own = at(s);
        let rho = own.rho;
        // the metric of the bent wall at the rows
        let bend = &frame.bend;
        let [c00, c01, c10, c11] = &mut x.c;
        let (c00, c01, c10, c11) = (&mut c00[..n], &mut c01[..n], &mut c10[..n], &mut c11[..n]);
        let (det, one, light, per) = (&mut x.det[..n], &mut x.one[..n], &mut x.light[..n], &mut x.per[..n]);
        bend_rows(bend, y, c00, c01, c10, c11, det);
        for k in 0..n {
            one[k] = 1.0 / det[k];
            light[k] = 1.0 / rho[k];
            per[k] = light[k] * one[k];
        }
        // the own rows and their steps
        let (u, v, t) = (own.u, own.v, own.t);
        for (o, r) in x.next.iter_mut().zip([u, v]).chain(x.next_t.iter_mut().zip(t)) {
            for k in 0..last {
                o[k] = r[k + 1] - r[k];
            }
        }
        let ([next_u, next_v], next_t) = (&x.next, &x.next_t);
        let [fu, fv] = &mut x.flow;
        let (fu, fv) = (&mut fu[..n], &mut fv[..n]);
        for k in 0..n {
            fu[k] = rho[k] * u[k];
            fv[k] = rho[k] * v[k];
        }
        let (fu, fv) = (&*fu, &*fv);
        // transport: what comes in from the sides, the velocity off the wall, sources
        let [pu, pv] = &mut x.push;
        let ([gu, gv], gt) = (&mut x.from, &mut x.from_t);
        let (pu, pv) = (&mut pu[..n], &mut pv[..n]);
        let (gu, gv) = (&mut gu[..n], &mut gv[..n]);
        let (div, rate) = (&mut x.div[..n], &mut x.rate[..n]);
        for l in [&mut *div, &mut *rate, &mut *pu, &mut *pv, &mut *gu, &mut *gv] {
            l.fill(0.0);
        }
        for l in gt.iter_mut() {
            l[..n].fill(0.0);
        }
        for e in self.sides.of(s) {
            if e.site == NONE {
                // Where the wall ends the stream at the top of the column comes in. Over a bent
                // wall that is the top's stream without rotation, (I + y S)^-1 (I + y_h S) u_h
                // with the top's density (wall_column.md 3.6): the top's velocity on every row
                // would be a layer with rotation, of which the acceleration makes rows that are
                // too fast below the top.
                let edge = e.edge;
                let wide = [
                    u[last] + y[last] * (bend[0][0] * u[last] + bend[0][1] * v[last]),
                    v[last] + y[last] * (bend[1][0] * u[last] + bend[1][1] * v[last]),
                ];
                for k in 0..n {
                    let w = [c00[k] * edge[0] + c01[k] * edge[1], c10[k] * edge[0] + c11[k] * edge[1]];
                    // (the inverse is the transposed cofactors over the determinant)
                    let iu = (c00[k] * wide[0] + c10[k] * wide[1]) * one[k];
                    let iv = (c01[k] * wide[0] + c11[k] * wide[1]) * one[k];
                    let f = 0.5 * ((fu[k] + rho[last] * iu) * w[0] + (fv[k] + rho[last] * iv) * w[1]) * per[k];
                    let g = if f < 0.0 { -f } else { 0.0 };
                    rate[k] += g;
                    gu[k] += g * (iu - u[k]);
                    gv[k] += g * (iv - v[k]);
                    for i in 0..S {
                        gt[i][k] += g * (t[i][last] - t[i][k]);
                    }
                }
                continue;
            }
            side_rows(e, at(e.site as usize), own, fu, fv, c00, c01, c10, c11, per, one, rate, gu, gv, gt, div, pu, pv);
        }
        let off = &mut x.v[..n];
        let (mut jv, mut before) = (0.0f64, 0.0f64);
        for k in 0..n {
            let out = div[k] * det[k];
            jv -= 0.5 * (out + before) * g.step[k];
            before = out;
            off[k] = jv * per[k];
        }
        let (top_u, top_t, top_rho, top_theta) = self.top(s);
        let most = u[last] * u[last] + v[last] * v[last];
        let nu = &mut x.nu[..n];
        for k in 0..n {
            nu[k] = self.gas.nu(rho[k], top_theta + self.gas.half * (most - u[k] * u[k] - v[k] * v[k]));
        }
        for k in 0..n {
            // the part of the exchange that stays explicit; what is above a Courant number of one
            // has the new value implicit. (With the own value implicit and the neighbour's old, a
            // change in time would lag by 1 / (1 + rate).)
            let keep = if rate[k] < 1.0 { rate[k] } else { 1.0 };
            rate[k] -= keep;
            let w = bent(bend, [c00[k], c01[k], c10[k], c11[k]], one[k], u[k], v[k]);
            gu[k] = gu[k] - off[k] * w[0] - pu[k] * light[k];
            gv[k] = gv[k] - off[k] * w[1] - pv[k] * light[k];
        }
        // weights of the rows in the momentum of the cells under the column, and how much more
        // of it the cells have than the rows, both over the velocity of the old top. A cell
        // counts by how much of it is of the layer, as in what the cells get back (`give`): the
        // rows hold the momentum of the cells of the layer, not that of the stream over it
        // (wall_column.md 3.4).
        let part = &mut x.part[..n];
        part.fill(0.0);
        self.cells_rows(s, &mut x.cells);
        layer_rows(top_u, top_rho, top_theta, &mut x.cells, &mut x.layer[..n], &mut x.own[..n]);
        let (layer, free, tu, tv) = (&x.layer[..n], &x.own[..n], &x.cells[0][..n], &x.cells[1][..n]);
        let top3 = [0, 1, 2].map(|a| u[last] * frame.t[0][a] + v[last] * frame.t[1][a]);
        let mut have = [0.0f64; 3];
        for e in self.shares.of(s) {
            let c = &self.under[e.cell as usize];
            let (first, row) = self.over(c);
            let mut keep = 0.0f64;
            for (m, l) in row.iter().zip(&layer[first..]) {
                keep += m * l;
            }
            let (z, m) = c.along(&self.values[c.cell as usize]);
            let w = e.w * m * keep;
            for a in 0..3 {
                have[a] += w * (z[a] - top3[a]);
            }
            for (p, m) in part[first..].iter_mut().zip(row) {
                *p += w * m;
            }
        }
        let mut want = [dot(&have, &frame.t[0]), dot(&have, &frame.t[1])];
        for k in (0..n).rev() {
            want[0] -= part[k] * (u[k] - u[last]);
            want[1] -= part[k] * (v[k] - v[last]);
        }
        let (below, above, middle, iy2) = (&g.below[1..last], &g.above[1..last], &g.middle[1..last], &g.square[1..last]);
        let (mu, lo, di, up) = (&mut x.mu[..n], &mut x.a[..n], &mut x.b[..n], &mut x.up[..n]);
        let [src, far, dia] = &mut x.s;
        let (src, far, dia) = (&mut src[1..last], &mut far[..n], &mut dia[1..last]);
        let (d, e) = (&mut x.d[..n], &mut x.e[..n]);
        let (nu, rate, off) = (&*nu, &*rate, &*off);
        let half_mass = &mut det[1..last];
        for k in 1..last {
            half_mass[k - 1] = 0.5 * middle[k - 1] * light[k];
        }
        let [ul, vl, tl, wl] = &mut x.now;
        let (ul, vl, tl, wl) = (&mut ul[..n], &mut vl[..n], &mut tl[..n], &mut wl[..n]);
        let (du, rest) = change.split_at_mut(n);
        let (dv, dt) = rest.split_at_mut(n);
        let (gt, gw) = (&gt[0][..n], &gt[1][..n]);
        // ==================== k-omega SST: begin (turbulence.md 14.5)
        if S == 2 {
            let amb = self.sst.as_ref().expect("wall columns: the stream of the k-omega SST model");
            let (k0, w0) = (t[0], t[1]);
            let (next_k, next_w) = (&next_t[0], &next_t[1]);
            let (dk, dw) = dt.split_at_mut(n);
            let (kl, gk) = (tl, gt);
            ul.copy_from_slice(u);
            vl.copy_from_slice(v);
            kl.copy_from_slice(k0);
            wl.copy_from_slice(w0);
            // the change at the top and of omega at the wall
            let ends = [top_u[0] - u[last], top_u[1] - v[last], top_t[0] - k0[last], top_t[1] - w0[last]];
            let wall = sst::wall_omega(nu[0], y[1]) - w0[0];
            // the rows in the viscous sublayer hold its omega: those below y+ = 2.5 with the
            // friction velocity of the rows before the step, where that omega is above the
            // top's (a wall without friction has y+ < 2.5 on every row, and the sublayer's
            // omega falls below the stream's with 1 / y^2: at rest, at a separation or
            // stagnation point; spec 14.5)
            let ut2 = nu[0] * ((u[1] * u[1] + v[1] * v[1]).sqrt() * g.below[1]);
            let edge = sst::SUBLAYER_2 * (nu[0] * nu[0]);
            let (sust_k, w_amb2) = (sst::BETA_STAR * amb.omega * amb.k, amb.omega * amb.omega);
            let [f1, f2, cross, nut, far_k, far_w] = &mut x.m;
            let (f1, f2, cross, nut) = (&mut f1[..n], &mut f2[..n], &mut cross[..n], &mut nut[..n]);
            let (far_k, far_w) = (&mut far_k[..n], &mut far_w[..n]);
            for _ in 0..2 {
                // the model's functions and the eddy viscosity at the velocity of the iteration
                blend_rows(ul, vl, kl, wl, nu, y, &g.middle, amb.cd_min, f1, f2, cross, nut);
                for k in 0..n {
                    mu[k] = rho[k] * (nu[k] + nut[k]);
                    far_k[k] = nu[k] + (sst::SIGMA_K2 + f1[k] * (sst::SIGMA_K1 - sst::SIGMA_K2)) * nut[k];
                    far_w[k] = nu[k] + (sst::SIGMA_W2 + f1[k] * (sst::SIGMA_W1 - sst::SIGMA_W2)) * nut[k];
                }
                friction_rows(
                    mu, below, above, half_mass, &off[1..last], &rate[1..last], &mut lo[1..last], &mut di[1..last], &mut up[1..last],
                );
                for k in 1..last {
                    // the drive is heavier in light fluid, and along the bent wall's own lines
                    let l = rho[last] * light[k] * one[k];
                    d[k] = [
                        gu[k] + lo[k] * next_u[k - 1] - up[k] * next_u[k],
                        gv[k] + lo[k] * next_v[k - 1] - up[k] * next_v[k],
                        l * c00[k],
                        l * 0.5 * (c01[k] + c10[k]),
                        l * c11[k],
                    ];
                    over_layer(free[k], [tu[k] - u[k], tv[k] - v[k]], &mut lo[k], &mut di[k], &mut up[k], &mut d[k]);
                }
                (lo[0], di[0], up[0], d[0]) = (0.0, 1.0, 0.0, [0.0; 5]);
                (lo[last], di[last], up[last]) = (0.0, 1.0, 0.0);
                d[last] = [ends[0], ends[1], 0.0, 0.0, 0.0];
                solve(lo, di, up, d);
                // the acceleration that gives the cells' momentum
                let mut m = [0.0f64; 5];
                for (p, d) in part.iter().zip(d.iter()).rev() {
                    for r in 0..5 {
                        m[r] += p * d[r];
                    }
                }
                let p = [want[0] - m[0], want[1] - m[1]];
                let w = m[2] * m[4] - m[3] * m[3];
                let acc = if w > 0.0 { [(m[4] * p[0] - m[3] * p[1]) / w, (m[2] * p[1] - m[3] * p[0]) / w] } else { [0.0; 2] };
                for (k, d) in d.iter().enumerate() {
                    du[k] = d[0] + acc[0] * d[2] + acc[1] * d[3];
                    dv[k] = d[1] + acc[0] * d[3] + acc[1] * d[4];
                    ul[k] = u[k] + du[k];
                    vl[k] = v[k] + dv[k];
                }
                // k at the new velocity: the production per k, limited, at the left; the
                // destruction in the row's own line
                for j in 1..last {
                    let h = 0.5 * g.middle[j];
                    let q = [(ul[j + 1] - ul[j - 1]) * h, (vl[j + 1] - vl[j - 1]) * h];
                    let s2 = q[0] * q[0] + q[1] * q[1];
                    let r = sst::rate(wl[j], s2.sqrt() * f2[j]);
                    let limit = (sst::P_LIMIT * sst::BETA_STAR) * wl[j];
                    let qk = s2 / r;
                    let qk = if qk < limit { qk } else { limit };
                    let (a, c) = spread_row(j, far_k, &g.below, &g.above, &g.middle, off);
                    let out = sst::BETA_STAR * wl[j];
                    (lo[j], up[j], di[j]) = (a, c, 1.0 - a - c + rate[j] + out);
                    e[j] = [gk[j] + ((kl[j] * qk + sust_k) - out * k0[j]) + a * next_k[j - 1] - c * next_k[j]];
                }
                (lo[0], di[0], up[0], e[0]) = (0.0, 1.0, 0.0, [0.0]);
                (lo[last], di[last], up[last], e[last]) = (0.0, 1.0, 0.0, [ends[2]]);
                solve(lo, di, up, e);
                for k in 0..n {
                    dk[k] = e[k][0];
                }
                // omega from the same values: the destruction as a Newton step around the
                // value of the iteration, the cross diffusion where it takes in proportion to
                // omega
                for j in 1..last {
                    let sub = sst::sublayer_omega(nu[j], g.square[j]);
                    if ut2 < edge * g.square[j] && sub > top_t[1] {
                        (lo[j], up[j], di[j]) = (0.0, 0.0, 1.0);
                        e[j] = [sub - w0[j]];
                        continue;
                    }
                    let h = 0.5 * g.middle[j];
                    let q = [(ul[j + 1] - ul[j - 1]) * h, (vl[j + 1] - vl[j - 1]) * h];
                    let s2 = q[0] * q[0] + q[1] * q[1];
                    let r = sst::rate(wl[j], s2.sqrt() * f2[j]);
                    let limit = (sst::P_LIMIT * sst::BETA_STAR) * wl[j] * r;
                    let beta = sst::BETA_2 + f1[j] * (sst::BETA_1 - sst::BETA_2);
                    let gamma = sst::GAMMA_2 + f1[j] * (sst::GAMMA_1 - sst::GAMMA_2);
                    let pw = gamma * if s2 < limit { s2 } else { limit };
                    let (a, c) = spread_row(j, far_w, &g.below, &g.above, &g.middle, off);
                    let bw = beta * wl[j];
                    let cr = cross[j];
                    let (give, take) = if cr > 0.0 { (cr, 0.0) } else { (0.0, cr / wl[j]) };
                    (lo[j], up[j], di[j]) = (a, c, 1.0 - a - c + rate[j] + 2.0 * bw - take);
                    let src = (pw + beta * w_amb2 + give) + take * w0[j] + bw * (wl[j] - 2.0 * w0[j]);
                    e[j] = [gw[j] + src + a * next_w[j - 1] - c * next_w[j]];
                }
                (lo[0], di[0], up[0], e[0]) = (0.0, 1.0, 0.0, [wall]);
                (lo[last], di[last], up[last], e[last]) = (0.0, 1.0, 0.0, [ends[3]]);
                solve(lo, di, up, e);
                for k in 0..n {
                    dw[k] = e[k][0];
                    let x = k0[k] + dk[k];
                    kl[k] = if x > 0.0 { x } else { 0.0 };
                    let x = w0[k] + dw[k];
                    wl[k] = if x > 0.0 { x } else { w0[k] };
                }
            }
            let h = top_theta + self.gas.half * (top_u[0] * top_u[0] + top_u[1] * top_u[1]);
            let r = top_rho * top_theta / h;
            return r * self.gas.nu(r, h);
        }
        // ==================== k-omega SST: end
        let (t, next_t, top_t) = (t[0], &next_t[0], top_t[0]);
        tl.copy_from_slice(t);
        // the change at the top
        let ends = [top_u[0] - own.u[last], top_u[1] - own.v[last], top_t - t[last]];
        for _ in 0..2 {
            viscosity_rows(rho, nu, tl, mu);
            friction_rows(mu, below, above, half_mass, &off[1..last], &rate[1..last], &mut lo[1..last], &mut di[1..last], &mut up[1..last]);
            for k in 1..last {
                // the drive is heavier in light fluid, and along the bent wall's own lines
                let l = rho[last] * light[k] * one[k];
                d[k] = [
                    gu[k] + lo[k] * next_u[k - 1] - up[k] * next_u[k],
                    gv[k] + lo[k] * next_v[k - 1] - up[k] * next_v[k],
                    l * c00[k],
                    l * 0.5 * (c01[k] + c10[k]),
                    l * c11[k],
                ];
                over_layer(free[k], [tu[k] - u[k], tv[k] - v[k]], &mut lo[k], &mut di[k], &mut up[k], &mut d[k]);
            }
            (lo[0], di[0], up[0], d[0]) = (0.0, 1.0, 0.0, [0.0; 5]);
            (lo[last], di[last], up[last]) = (0.0, 1.0, 0.0);
            d[last] = [ends[0], ends[1], 0.0, 0.0, 0.0];
            solve(lo, di, up, d);
            // the acceleration that gives the cells' momentum
            let mut m = [0.0f64; 5];
            for (p, d) in part.iter().zip(d.iter()).rev() {
                for r in 0..5 {
                    m[r] += p * d[r];
                }
            }
            let p = [want[0] - m[0], want[1] - m[1]];
            let w = m[2] * m[4] - m[3] * m[3];
            let acc = if w > 0.0 { [(m[4] * p[0] - m[3] * p[1]) / w, (m[2] * p[1] - m[3] * p[0]) / w] } else { [0.0; 2] };
            for (k, d) in d.iter().enumerate() {
                du[k] = d[0] + acc[0] * d[2] + acc[1] * d[3];
                dv[k] = d[1] + acc[0] * d[3] + acc[1] * d[4];
                ul[k] = u[k] + du[k];
                vl[k] = v[k] + dv[k];
            }
            turbulence_rows(ul, vl, middle, iy2, &nu[1..last], &tl[1..last], src, dia);
            for (f, (nu, t)) in far.iter_mut().zip(nu.iter().zip(tl.iter())) {
                *f = nu + (1.0 + sa::C_B2) * t;
            }
            spread_rows(
                &nu[1..last],
                &tl[1..last],
                far,
                below,
                above,
                middle,
                &off[1..last],
                &rate[1..last],
                dia,
                &mut lo[1..last],
                &mut di[1..last],
                &mut up[1..last],
            );
            for k in 1..last {
                e[k] = [gt[k] + (src[k - 1] - dia[k - 1] * t[k]) + lo[k] * next_t[k - 1] - up[k] * next_t[k]];
            }
            (lo[0], di[0], up[0], e[0]) = (0.0, 1.0, 0.0, [0.0]);
            (lo[last], di[last], up[last], e[last]) = (0.0, 1.0, 0.0, [ends[2]]);
            solve(lo, di, up, e);
            for k in 0..n {
                dt[k] = e[k][0];
                let x = t[k] + dt[k];
                tl[k] = if x > 0.0 { x } else { 0.0 };
            }
        }
        let h = top_theta + self.gas.half * (top_u[0] * top_u[0] + top_u[1] * top_u[1]);
        let r = top_rho * top_theta / h;
        r * self.gas.nu(r, h)
    }

    /// What the cells under the columns should hold. A field that is smooth along the wall comes
    /// back as it is (to the third order), and the momentum of the cells does not change.
    fn returns(&mut self) {
        let n = self.y.len();
        let (mut got, mut left, mut back) = (std::mem::take(&mut self.got), std::mem::take(&mut self.left), std::mem::take(&mut self.back));
        // (k-omega SST) the inverse of omega at the wall with the viscosity of the stream
        let slow = self.sst.is_some().then(|| 1.0 / sst::wall_omega(self.gas.nu, self.grid.y[1]));
        // per site and cell: the velocity (turned to the wall of the cell) over the cell's, and
        // nu~
        parts(&mut got, &self.shares.start).into_par_iter().enumerate().with_min_len(TASK).for_each_init(
            || Work::new(n),
            |x, (s, got)| {
                #[cfg(target_arch = "x86_64")]
                if self.wide {
                    // Safety: `wide` says that the machine has the instructions
                    return unsafe { self.give_wide(s, x, got) };
                }
                self.give(s, x, got);
            },
        );
        back.par_iter_mut().enumerate().with_min_len(TASK).for_each(|(i, back)| {
            let mut v = [0.0f64; CELL_BACK];
            for &(_, k) in self.of_cell.of(i) {
                let (w, g) = (self.shares.list[k as usize].w, &got[k as usize]);
                for r in 0..CELL_BACK {
                    v[r] += w * g[r];
                }
            }
            *back = v;
        });
        // the momentum this would add goes back evenly over the cells of each column, as far
        // as they are of the layer
        left.par_iter_mut().enumerate().with_min_len(TASK).for_each(|(s, left)| {
            let (mut p, mut sum) = ([0.0f64; 3], 0.0f64);
            for q in self.shares.of(s) {
                let c = &self.under[q.cell as usize];
                let (b, w) = (&back[q.cell as usize], q.w * c.mass(&self.values[c.cell as usize]));
                for r in 0..3 {
                    p[r] += w * b[r];
                }
                sum += w * b[5];
            }
            *left = if sum > 0.0 { p.map(|v| v / sum) } else { [0.0; 3] };
        });
        back.par_iter_mut().enumerate().with_min_len(TASK).for_each(|(i, back)| {
            let mut v = [0.0f64; 3];
            for &(s, k) in self.of_cell.of(i) {
                let (w, l) = (self.shares.list[k as usize].w, &left[s as usize]);
                for r in 0..3 {
                    v[r] += w * l[r];
                }
            }
            let n = &self.under[i].n;
            let f = dot(&v, n);
            let keep = back[5];
            for r in 0..3 {
                back[r] -= keep * (v[r] - f * n[r]);
            }
            back[3] = if back[3] > 0.0 { back[3] } else { 0.0 };
            // omega from the mean of its inverse, not above that of the wall
            if let Some(most) = slow {
                back[4] = 1.0 / if back[4] > most { back[4] } else { most };
            }
        });
        self.got = got;
        self.left = left;
        self.back = back;
    }

    /// What column `s` gives each cell under it, before the weight of its share.
    #[inline(always)]
    fn give(&self, s: usize, x: &mut Work, got: &mut [[f64; CELL_BACK]]) {
        let n = self.y.len();
        let l = self.lines();
        let at = |s: usize| {
            let (u, v, [t]) = lines::<1>(&self.rows[l * n * s..l * n * (s + 1)], n);
            (u, v, t)
        };
        // (k-omega SST) the line of omega
        let slow = |s: usize| &self.rows[l * n * s + 3 * n..l * n * (s + 1)];
        let own = at(s);
        let w = &mut x.w[..n];
        // velocity (over that of the top), nu~ and their gradients along the wall; with the
        // k-omega SST model k and the inverse of omega: the mean of that inverse over a cell
        // keeps the cell's eddy viscosity
        let top = [own.0[n - 1], own.1[n - 1]];
        for k in 0..n {
            w[k] = [own.0[k] - top[0], own.1[k] - top[1], own.2[k], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        }
        if self.sst.is_some() {
            for (w, o) in w.iter_mut().zip(slow(s)) {
                w[3] = 1.0 / o;
            }
        }
        for e in self.sides.of(s).iter().filter(|e| e.site != NONE) {
            slope_rows(e, at(e.site as usize), own, w);
            if self.sst.is_some() {
                slope_inverse_rows(e, slow(e.site as usize), slow(s), w);
            }
        }
        let f = &self.sites[s];
        // the cells above the layer keep what they have (wall_column.md 4.2)
        self.cells_rows(s, &mut x.cells);
        let (top_u, _, top_rho, top_theta) = self.top(s);
        let layer = &mut x.part[..n];
        layer_rows(top_u, top_rho, top_theta, &mut x.cells, layer, &mut x.own[..n]);
        for (q, got) in self.shares.of(s).iter().zip(got) {
            let c = &self.under[q.cell as usize];
            // half of the gradient: the weights are exact for linear functions and this takes
            // their second-order error away. A cell whose weights are not has no offset (`foot`)
            let e = [0.5 * q.e[0], 0.5 * q.e[1]];
            let (first, m) = self.over(c);
            let mut o = [0.0f64; 4];
            let mut keep = 0.0f64;
            for ((m, w), l) in m.iter().zip(&w[first..]).zip(&layer[first..]) {
                for a in 0..4 {
                    o[a] += m * (w[a] + (w[4 + a] * e[0] + w[8 + a] * e[1]));
                }
                keep += m * l;
            }
            let (u, v) = (o[0] + top[0], o[1] + top[1]);
            let w = turn(&[0, 1, 2].map(|k| u * f.t[0][k] + v * f.t[1][k]), &f.n, &c.n);
            let own = &self.values[c.cell as usize];
            let (z, _) = c.along(own);
            // (k-omega SST) the inverse of the cell's omega
            let other = if self.sst.is_some() {
                let slow = 1.0 / own[6];
                slow + keep * (o[3] - slow)
            } else {
                o[3]
            };
            *got = [keep * (w[0] - z[0]), keep * (w[1] - z[1]), keep * (w[2] - z[2]), own[5] + keep * (o[2] - own[5]), other, keep];
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn give_wide(&self, s: usize, x: &mut Work, got: &mut [[f64; CELL_BACK]]) {
        self.give(s, x, got);
    }
}

/// The mean over the heights `at` (from, to, share) of values linear between the rows `y`, as
/// the first row and weights of the rows from it on. A part without a height under the top
/// (from >= to: over a bent wall the distance of a cell under the columns can lie above them)
/// has the values of the top, so the weights of a cell always add up to its shares
/// (wall_column.md 4.2).
fn weights(y: &[f64], at: &[(f64, f64, f64)]) -> (u32, Vec<f64>) {
    let mut w = vec![0.0; y.len()];
    for &(p, q, s) in at {
        if p >= q {
            w[y.len() - 1] += s;
            continue;
        }
        for j in 1..y.len() {
            let (a, b) = (p.max(y[j - 1]), q.min(y[j]));
            if b > a {
                // linear: the value in the middle
                let t = (0.5 * (a + b) - y[j - 1]) / (y[j] - y[j - 1]);
                let m = s * (b - a) / (q - p);
                w[j - 1] += m * (1.0 - t);
                w[j] += m * t;
            }
        }
    }
    let first = w.iter().position(|&v| v != 0.0).unwrap_or(0);
    let last = w.iter().rposition(|&v| v != 0.0).unwrap_or(0);
    (first as u32, w[first..=last].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_row_weights_of_a_cell_add_up_to_its_shares() {
        let y = [0.0, 0.1, 0.3, 0.7, 1.5, 3.1, 6.0, 9.0];
        // under the top, cut at the top, and one part wholly above it
        let cut = vec![(6.5, 9.0, 0.5), (7.9, 9.0, 0.5)];
        let above = vec![(8.5, 9.0, 0.002), (9.4, 9.0, 0.998)];
        for at in [vec![(0.0, 2.0, 0.25), (0.4, 3.0, 0.75)], cut, above] {
            let (first, w) = weights(&y, &at);
            let sum: f64 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "{at:?}: {sum}");
            assert!(first as usize + w.len() <= y.len() && w.iter().all(|&v| v >= 0.0));
        }
        // a cell wholly above the top takes the top row alone
        assert_eq!(weights(&y, &[(9.6, 9.0, 1.0)]), (7, vec![1.0]));
    }

    #[test]
    fn the_sixth_root_is_one() {
        let mut worst = 0.0f64;
        for i in 0..2000 {
            let x = 64.0 * (1.0 + f64::from(i) * 0.001) * 10f64.powi(i % 32);
            worst = worst.max((inverse_sixth_root(x) * x.powf(1.0 / 6.0) - 1.0).abs());
        }
        println!("inverse sixth root: largest relative difference {worst:.2e}");
        assert!(worst < 2e-15);
    }
}
