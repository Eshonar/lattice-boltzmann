//! The number representations under test. Every scheme runs the same collision operator; they
//! differ in how a cell's 27 values are stored and in which arithmetic the collision uses.

use lbm_core::{Q, dir_index};
use lbm_ref::fx::{clear_overflow, take_overflow};
use lbm_ref::{
    CellForce, Dd, Gradients, Lattice, Params, Real, collide, collide_full, macroscopic,
    macroscopic_full,
};

use crate::intk::{IntGrad, IntKernel, V};

/// One representation of the lattice state together with its collision arithmetic.
pub trait Scheme: Sync {
    /// Stored type of one population.
    type Store: Copy + Send + Sync + Default + 'static;
    /// Density and velocity of a cell as the macroscopic pass stores them.
    type Mac: Copy + Send + Sync + Default + 'static;

    /// Rounds exact deviations to the stored form. `None` when a value is out of range.
    fn encode(&self, df: &[Dd; Q]) -> Option<[Self::Store; Q]>;

    /// The exact deviations that the stored values represent.
    fn decode(&self, cell: &[Self::Store; Q]) -> [Dd; Q];

    /// The macroscopic pass for one cell.
    fn macros(&self, cell: &[Self::Store; Q]) -> Self::Mac;

    /// Collision of one cell. `nb[a]` holds the macroscopic values of the neighbours at
    /// `-e_a` and `+e_a`. The flag is false when the arithmetic overflowed.
    fn collide(
        &self,
        cell: &[Self::Store; Q],
        nb: &[[Self::Mac; 2]; 3],
    ) -> ([Self::Store; Q], bool);
}

/// Central differences of section 7 of the spec from `[rho or drho, u_x, u_y, u_z]`.
fn central<R: Real>(nb: &[[[R; 4]; 2]; 3]) -> Gradients<R> {
    let mut g = Gradients::zero();
    for (a, [minus, plus]) in nb.iter().enumerate() {
        g.rho[a] = (plus[0] - minus[0]).half();
        for b in 0..3 {
            g.u[a][b] = (plus[1 + b] - minus[1 + b]).half();
        }
    }
    g
}

/// Deviations stored and collided in the number type `R`: fp64, fp32, the double-double
/// ground truth, or `Fx64<F>` for the plain all-integer transcription.
pub struct Dev<R: Real> {
    lat: Lattice<R>,
    par: Params<R>,
}

impl<R: Real> Dev<R> {
    pub fn new(par: &Params<Dd>) -> Self {
        Dev {
            lat: Lattice::new(),
            par: par.convert(),
        }
    }

    /// Section 6 alone: the operator without the correction of section 6.1.
    pub fn open(par: &Params<Dd>) -> Self {
        Dev::new(&Params {
            post_correction: false,
            ..*par
        })
    }

    /// Not the spec: section 6 with each pass of the inverse transform closed on one line
    /// (`Params::momentum_closure`) and no correction after the collision. This was the
    /// operator of the spec before the correction replaced the closing lines.
    pub fn closed(par: &Params<Dd>) -> Self {
        Dev::new(&Params {
            post_correction: false,
            momentum_closure: true,
            ..*par
        })
    }

    /// Not the spec: [`Dev::closed`] with the rest value of every line taken from the sum of
    /// the line (`Params::rest_from_sum`).
    pub fn rest_from_sum(par: &Params<Dd>) -> Self {
        Dev::new(&Params {
            post_correction: false,
            momentum_closure: true,
            rest_from_sum: true,
            ..*par
        })
    }
}

impl Dev<f64> {
    /// `[sum - 1]` of the constants of the y-momentum lines and of the z-momentum lines.
    #[cfg(test)]
    pub fn constant_sum_defects(&self) -> [f64; 2] {
        let k = &self.lat.k;
        let sum = |v: &[f64]| v.iter().fold(Dd::ZERO, |s, x| s + Dd::from_f64(*x)) - Dd::ONE;
        [sum(&k[1][0..3]).to_f64(), sum(&k[2]).to_f64()]
    }
}

impl<R: Real> Scheme for Dev<R> {
    type Store = R;
    type Mac = [R; 4];

    fn encode(&self, df: &[Dd; Q]) -> Option<[R; Q]> {
        clear_overflow();
        let v = df.map(R::from_dd);
        if take_overflow() { None } else { Some(v) }
    }

    fn decode(&self, cell: &[R; Q]) -> [Dd; Q] {
        cell.map(Real::to_dd)
    }

    fn macros(&self, cell: &[R; Q]) -> [R; 4] {
        let (drho, u) = macroscopic(cell, &CellForce::none());
        [drho, u[0], u[1], u[2]]
    }

    fn collide(&self, cell: &[R; Q], nb: &[[[R; 4]; 2]; 3]) -> ([R; Q], bool) {
        clear_overflow();
        let out = collide(
            &self.lat,
            cell,
            Some(&central(nb)),
            &CellForce::none(),
            &self.par,
        )
        .f;
        (out, !take_overflow())
    }
}

/// Full populations `f = w + df` in fp64.
pub struct Full {
    lat: Lattice<f64>,
    par: Params<f64>,
    w: [Dd; Q],
}

impl Full {
    pub fn new(par: &Params<Dd>) -> Self {
        Full {
            lat: Lattice::new(),
            par: par.convert(),
            w: Lattice::<Dd>::new().w,
        }
    }
}

impl Scheme for Full {
    type Store = f64;
    type Mac = [f64; 4];

    fn encode(&self, df: &[Dd; Q]) -> Option<[f64; Q]> {
        Some(std::array::from_fn(|q| (self.w[q] + df[q]).to_f64()))
    }

    fn decode(&self, cell: &[f64; Q]) -> [Dd; Q] {
        std::array::from_fn(|q| Dd::from_f64(cell[q]) - self.w[q])
    }

    fn macros(&self, cell: &[f64; Q]) -> [f64; 4] {
        // The density itself: the gradient only uses differences of it.
        let (rho, u) = macroscopic_full(cell, &CellForce::none());
        [rho, u[0], u[1], u[2]]
    }

    fn collide(&self, cell: &[f64; Q], nb: &[[[f64; 4]; 2]; 3]) -> ([f64; Q], bool) {
        (
            collide_full(
                &self.lat,
                cell,
                Some(&central(nb)),
                &CellForce::none(),
                &self.par,
            )
            .f,
            true,
        )
    }
}

/// How a fixed-point store with fp64 arithmetic writes the result back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteBack {
    /// Round the post-collision value: every step re-rounds the whole stored value.
    Value,
    /// Round the increment `post - pre` once and add it as an integer: bits of the stored
    /// value below the fp64 resolution survive.
    Increment,
    /// As `Increment`, then correct four of the 27 integer increments so that their sum and
    /// their three first moments vanish: mass and momentum are conserved exactly.
    ConservedIncrement,
}

/// Deviations stored as `round(df * 2^frac)` in an `i64`, collision in fp64.
pub struct FixedStore {
    frac: u32,
    scale: f64,
    inv_scale: f64,
    write: WriteBack,
    inner: Dev<f64>,
}

impl FixedStore {
    pub fn new(par: &Params<Dd>, frac: u32, write: WriteBack) -> Self {
        let scale = 2f64.powi(frac as i32);
        FixedStore {
            frac,
            scale,
            inv_scale: 1.0 / scale,
            write,
            inner: Dev::new(par),
        }
    }

    fn load(&self, cell: &[i64; Q]) -> [f64; Q] {
        cell.map(|v| v as f64 * self.inv_scale)
    }

    /// `round(v * 2^frac)`, ties to even, or `None` outside the `i64` range.
    fn quantize(&self, v: f64) -> Option<i64> {
        let r = (v * self.scale).round_ties_even();
        (r.abs() < 9_223_372_036_854_775_808.0).then_some(r as i64)
    }
}

const PLUS_X: usize = dir_index(1, 0, 0);
const PLUS_Y: usize = dir_index(0, 1, 0);
const PLUS_Z: usize = dir_index(0, 0, 1);
const REST: usize = dir_index(0, 0, 0);

/// Changes the increments of the rest direction and of `+x`, `+y`, `+z` so that the sum of
/// all increments and their first moments are zero.
fn close_increments(d: &mut [i64; Q]) {
    let mut r0 = 0i64;
    let mut r = [0i64; 3];
    for (q, &v) in d.iter().enumerate() {
        r0 += v;
        for (ra, c) in r.iter_mut().zip(lbm_core::C[q]) {
            *ra += i64::from(c) * v;
        }
    }
    d[PLUS_X] -= r[0];
    d[PLUS_Y] -= r[1];
    d[PLUS_Z] -= r[2];
    d[REST] -= r0 - r[0] - r[1] - r[2];
}

fn encode_fixed(df: &[Dd; Q], frac: u32) -> Option<[i64; Q]> {
    let mut out = [0i64; Q];
    for (o, v) in out.iter_mut().zip(df) {
        *o = v.scale2(frac as i32).round_to_i64()?;
    }
    Some(out)
}

fn decode_fixed(cell: &[i64; Q], frac: u32) -> [Dd; Q] {
    cell.map(|v| Dd::from_i64(v).scale2(-(frac as i32)))
}

impl Scheme for FixedStore {
    type Store = i64;
    type Mac = [f64; 4];

    fn encode(&self, df: &[Dd; Q]) -> Option<[i64; Q]> {
        encode_fixed(df, self.frac)
    }

    fn decode(&self, cell: &[i64; Q]) -> [Dd; Q] {
        decode_fixed(cell, self.frac)
    }

    fn macros(&self, cell: &[i64; Q]) -> [f64; 4] {
        self.inner.macros(&self.load(cell))
    }

    fn collide(&self, cell: &[i64; Q], nb: &[[[f64; 4]; 2]; 3]) -> ([i64; Q], bool) {
        let df = self.load(cell);
        let (post, _) = self.inner.collide(&df, nb);
        let mut ok = true;
        let mut out = [0i64; Q];
        if self.write == WriteBack::Value {
            for q in 0..Q {
                out[q] = self.quantize(post[q]).unwrap_or_else(|| {
                    ok = false;
                    0
                });
            }
            return (out, ok);
        }
        let mut d = [0i64; Q];
        for q in 0..Q {
            d[q] = self.quantize(post[q] - df[q]).unwrap_or_else(|| {
                ok = false;
                0
            });
        }
        if self.write == WriteBack::ConservedIncrement {
            close_increments(&mut d);
        }
        for q in 0..Q {
            let (v, wrapped) = cell[q].overflowing_add(d[q]);
            ok &= !wrapped;
            out[q] = v;
        }
        (out, ok)
    }
}

/// Deviations stored as `i64` and collided by the integer kernel.
pub struct AllInteger {
    kernel: IntKernel,
}

impl AllInteger {
    pub fn new(kernel: IntKernel) -> Self {
        AllInteger { kernel }
    }
}

impl Scheme for AllInteger {
    type Store = i64;
    type Mac = [i64; 4];

    fn encode(&self, df: &[Dd; Q]) -> Option<[i64; Q]> {
        encode_fixed(df, self.kernel.small_bits())
    }

    fn decode(&self, cell: &[i64; Q]) -> [Dd; Q] {
        decode_fixed(cell, self.kernel.small_bits())
    }

    fn macros(&self, cell: &[i64; Q]) -> [i64; 4] {
        self.kernel.macros(cell)
    }

    fn collide(&self, cell: &[i64; Q], nb: &[[[i64; 4]; 2]; 3]) -> ([i64; Q], bool) {
        clear_overflow();
        let mut g = IntGrad::default();
        for (a, [minus, plus]) in nb.iter().enumerate() {
            g.rho[a] = (V(plus[0]) - V(minus[0])).half();
            for b in 0..3 {
                g.u[a][b] = (V(plus[1 + b]) - V(minus[1 + b])).half();
            }
        }
        let (out, _) = self.kernel.collide(cell, Some(&g));
        (out, !take_overflow())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_increments_carry_no_mass_or_momentum() {
        let mut d: [i64; Q] = std::array::from_fn(|q| (q as i64 * 37 + 11) % 19 - 9);
        close_increments(&mut d);
        let sum: i64 = d.iter().sum();
        let mom = |a: usize| -> i64 { (0..Q).map(|q| i64::from(lbm_core::C[q][a]) * d[q]).sum() };
        assert_eq!((sum, mom(0), mom(1), mom(2)), (0, 0, 0, 0));
    }

    #[test]
    fn fp64_line_constants_of_the_momentum_lines_sum_to_one_minus_2_pow_minus_54() {
        let par = crate::problems::base_params();
        let defect = Dev::<f64>::new(&par).constant_sum_defects();
        let unit = 2f64.powi(-54);
        println!(
            "sum of K - 1 in units of 2^-54: y pass {} z pass {} (expected -1 -1)",
            defect[0] / unit,
            defect[1] / unit
        );
        assert_eq!(defect, [-unit, -unit]);
    }
}
