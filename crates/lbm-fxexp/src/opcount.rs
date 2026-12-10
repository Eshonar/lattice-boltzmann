//! Operation counts of one collision.

use std::cell::Cell;
use std::ops::{Add, Div, Mul, Neg, Sub};

use lbm_core::Q;
use lbm_ref::{CellForce, Dd, Gradients, Lattice, Params, Real, collide};

use crate::intk::{IntGrad, IntKernel, OpCount, Recip, V};

thread_local! {
    static MULS: Cell<u32> = const { Cell::new(0) };
    static DIVS: Cell<u32> = const { Cell::new(0) };
}

/// An `f64` that counts its multiplications and divisions. Products with small integers and
/// halvings are not counted: in fixed point they are shifts and additions.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
struct Counted(f64);

impl Add for Counted {
    type Output = Counted;
    fn add(self, o: Counted) -> Counted {
        Counted(self.0 + o.0)
    }
}

impl Sub for Counted {
    type Output = Counted;
    fn sub(self, o: Counted) -> Counted {
        Counted(self.0 - o.0)
    }
}

impl Neg for Counted {
    type Output = Counted;
    fn neg(self) -> Counted {
        Counted(-self.0)
    }
}

fn count(counter: &'static std::thread::LocalKey<Cell<u32>>) {
    counter.with(|c| c.set(c.get() + 1));
}

impl Mul for Counted {
    type Output = Counted;
    fn mul(self, o: Counted) -> Counted {
        count(&MULS);
        Counted(self.0 * o.0)
    }
}

impl Div for Counted {
    type Output = Counted;
    fn div(self, o: Counted) -> Counted {
        count(&DIVS);
        Counted(self.0 / o.0)
    }
}

impl Real for Counted {
    fn type_name() -> String {
        "counted".into()
    }

    fn from_f64(v: f64) -> Self {
        Counted(v)
    }

    fn to_f64(self) -> f64 {
        self.0
    }

    fn from_dd(v: Dd) -> Self {
        Counted(v.to_f64())
    }

    fn to_dd(self) -> Dd {
        Dd::from_f64(self.0)
    }

    fn from_ratio(num: i64, den: i64) -> Self {
        Counted(num as f64 / den as f64)
    }

    fn sqrt(self) -> Self {
        Counted(self.0.sqrt())
    }

    fn mul_int(self, k: i32) -> Self {
        Counted(self.0 * f64::from(k))
    }

    fn half(self) -> Self {
        Counted(0.5 * self.0)
    }
}

/// A state near a Mach 0.1 flow with non-zero gradients, on a 2^-40 grid.
fn sample_state() -> ([f64; Q], Gradients<f64>) {
    let lat = Lattice::<f64>::new();
    let grid = |v: f64| (v * (1u64 << 40) as f64).round() / (1u64 << 40) as f64;
    let mut df = lbm_ref::equilibrium(&lat, 1.01, &[0.04, -0.03, 0.02]);
    for (q, v) in df.iter_mut().enumerate() {
        *v = grid(*v + 1e-4 * ((q * 7 % 11) as f64 - 5.0) * lbm_core::W[q]);
    }
    let mut g = Gradients::<f64>::zero();
    for a in 0..3 {
        for (b, v) in g.u[a].iter_mut().enumerate() {
            *v = grid(1e-3 * ((3 * a + b) as f64 - 4.0));
        }
        g.rho[a] = grid(1e-4 * (a as f64 - 1.0));
    }
    (df, g)
}

/// Multiplications and divisions of the reference operator `lbm_ref::collide` as written.
pub fn reference_count(par: &Params<Dd>, with_gradient: bool) -> OpCount {
    let (df, g) = sample_state();
    let lat = Lattice::<Counted>::new();
    let par: Params<Counted> = par.convert();
    let df = df.map(Counted);
    let g = Gradients {
        u: g.u.map(|r| r.map(Counted)),
        rho: g.rho.map(Counted),
    };
    MULS.with(|c| c.set(0));
    DIVS.with(|c| c.set(0));
    let _ = collide(
        &lat,
        &df,
        with_gradient.then_some(&g),
        &CellForce::none(),
        &par,
    );
    OpCount {
        mul: MULS.with(Cell::get),
        div: DIVS.with(Cell::get),
    }
}

/// Multiplications and divisions of the integer kernel.
pub fn kernel_count(par: &Params<Dd>, recip: Recip, with_gradient: bool) -> Option<OpCount> {
    let s = 60;
    let kernel = IntKernel::new(par, s, 60, recip).ok()?;
    let (df, g) = sample_state();
    let fix = |v: f64| (v * (1u64 << s) as f64).round() as i64;
    let gi = IntGrad {
        u: g.u.map(|r| r.map(|v| V(fix(v)))),
        rho: g.rho.map(|v| V(fix(v))),
    };
    let (_, n) = kernel.collide(&df.map(fix), with_gradient.then_some(&gi));
    Some(n)
}
