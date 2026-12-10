//! Periodic box stepper for any [`Scheme`], and the comparison of a run with the ground truth.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use lbm_core::{C, Q};
use lbm_ref::{Dd, Fx64, Params, mass_and_momentum};
use rayon::prelude::*;

use crate::intk::{IntKernel, Recip};
use crate::scheme::{AllInteger, Dev, FixedStore, Full, Scheme, WriteBack};

/// Neighbour tables of a periodic box.
pub struct Grid {
    /// `src[i][q]`: the cell at `x_i - c_q`, whose direction-`q` value arrives at cell `i`.
    src: Vec<[u32; Q]>,
    /// `axis[i][a]`: the cells at `x_i - e_a` and `x_i + e_a`.
    axis: Vec<[[u32; 2]; 3]>,
}

impl Grid {
    pub fn new(n: [usize; 3]) -> Self {
        let cells = n[0] * n[1] * n[2];
        let index = |x: [i64; 3]| -> u32 {
            let w = |a: usize| x[a].rem_euclid(n[a] as i64) as usize;
            (w(0) + n[0] * (w(1) + n[1] * w(2))) as u32
        };
        let mut src = Vec::with_capacity(cells);
        let mut axis = Vec::with_capacity(cells);
        for i in 0..cells {
            let x = [
                (i % n[0]) as i64,
                ((i / n[0]) % n[1]) as i64,
                (i / (n[0] * n[1])) as i64,
            ];
            let shifted =
                |d: [i32; 3], sign: i64| index([0, 1, 2].map(|a| x[a] + sign * i64::from(d[a])));
            src.push(std::array::from_fn(|q| shifted(C[q], -1)));
            axis.push([0, 1, 2].map(|a| {
                let mut e = [0; 3];
                e[a] = 1;
                [shifted(e, -1), shifted(e, 1)]
            }));
        }
        Grid { src, axis }
    }

    pub fn cells(&self) -> usize {
        self.src.len()
    }
}

/// Boxes with fewer cells are stepped on the calling thread.
const PARALLEL_MIN_CELLS: usize = 2048;

fn fill<T: Send>(buf: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if buf.len() < PARALLEL_MIN_CELLS {
        buf.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    } else {
        buf.par_iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    }
}

/// Lattice state in the stored form of scheme `S`.
pub struct State<S: Scheme> {
    f: Vec<[S::Store; Q]>,
    post: Vec<[S::Store; Q]>,
    mac: Vec<S::Mac>,
}

impl<S: Scheme> State<S> {
    /// Encodes the exact initial deviations. `None` when a value does not fit.
    pub fn new(scheme: &S, init: &[[Dd; Q]]) -> Option<Self> {
        let f = init
            .iter()
            .map(|cell| scheme.encode(cell))
            .collect::<Option<Vec<_>>>()?;
        let post = f.clone();
        let mac = vec![S::Mac::default(); f.len()];
        Some(State { f, post, mac })
    }

    /// One time step: macroscopic pass, gradient and collision, streaming. Returns false
    /// when the arithmetic overflowed in some cell.
    pub fn step(&mut self, grid: &Grid, scheme: &S) -> bool {
        let State { f, post, mac } = self;
        fill(mac, |i, m| *m = scheme.macros(&f[i]));
        let ok = AtomicBool::new(true);
        fill(post, |i, out| {
            let nb = grid.axis[i].map(|[minus, plus]| [mac[minus as usize], mac[plus as usize]]);
            let (v, good) = scheme.collide(&f[i], &nb);
            *out = v;
            if !good {
                ok.store(false, Ordering::Relaxed);
            }
        });
        fill(f, |i, cell| {
            let src = &grid.src[i];
            for q in 0..Q {
                cell[q] = post[src[q] as usize][q];
            }
        });
        ok.into_inner()
    }

    /// `[sum df, sum c df]` over the box and `[drho, u_x, u_y, u_z]` of every cell, both
    /// evaluated in double-double from the exact stored values.
    pub fn diagnose(&self, scheme: &S) -> ([Dd; 4], Vec<[Dd; 4]>) {
        let per_cell: Vec<(Dd, [Dd; 3])> = self
            .f
            .par_iter()
            .map(|cell| mass_and_momentum(&scheme.decode(cell)))
            .collect();
        let mut totals = [Dd::ZERO; 4];
        let mut fields = Vec::with_capacity(per_cell.len());
        for (m0, j) in per_cell {
            totals[0] = totals[0] + m0;
            for a in 0..3 {
                totals[1 + a] = totals[1 + a] + j[a];
            }
            let rho = Dd::ONE + m0;
            fields.push([m0, j[0] / rho, j[1] / rho, j[2] / rho]);
        }
        (totals, fields)
    }
}

/// A test problem: a periodic box, the operator parameters and exact initial deviations.
pub struct Problem {
    pub name: String,
    pub n: [usize; 3],
    pub par: Params<Dd>,
    pub init: Vec<[Dd; Q]>,
    pub steps: usize,
    /// Steps at which the state is compared, increasing; the last one is `steps`.
    pub samples: Vec<usize>,
    /// Size of the signal, for relative errors: density amplitude of a sound wave, velocity
    /// amplitude of a vortex.
    pub signal: f64,
}

/// Fields of the ground-truth run at the sample steps.
pub struct Truth {
    fields: Vec<Vec<[Dd; 4]>>,
}

impl Truth {
    /// Root-mean-square density deviation from its mean, at every sample step: the size of
    /// the signal that is left.
    pub fn density_rms(&self) -> Vec<f64> {
        self.fields
            .iter()
            .map(|cells| {
                let n = cells.len() as f64;
                let mean = cells.iter().map(|c| c[0].to_f64()).sum::<f64>() / n;
                let var = cells
                    .iter()
                    .map(|c| (c[0].to_f64() - mean).powi(2))
                    .sum::<f64>()
                    / n;
                var.sqrt()
            })
            .collect()
    }
}

/// One comparison with the ground truth.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub step: usize,
    /// Root-mean-square and largest error of the density.
    pub l2_rho: f64,
    pub max_rho: f64,
    /// Root-mean-square and largest norm of the velocity error.
    pub l2_u: f64,
    pub max_u: f64,
    /// Change of the mean density since the start.
    pub mass_drift: f64,
    /// Change of the mean momentum since the start, by component.
    pub mom_drift: [f64; 3],
}

impl Sample {
    /// Largest component of the momentum drift.
    pub fn max_mom_drift(&self) -> f64 {
        self.mom_drift.iter().fold(0.0, |m, v| m.max(v.abs()))
    }
}

/// Result of running one scheme on one problem.
pub struct RunData {
    pub samples: Vec<Sample>,
    /// First step at which the arithmetic overflowed (0: the initial state did not fit).
    pub overflow_step: Option<usize>,
    /// Time spent in the time steps, without the comparisons.
    pub seconds: f64,
    /// The fields at the sample steps, kept only for the ground-truth run.
    pub truth: Option<Truth>,
}

fn run_scheme<S: Scheme>(
    scheme: &S,
    prob: &Problem,
    grid: &Grid,
    truth: Option<&Truth>,
    keep: bool,
) -> RunData {
    let mut data = RunData {
        samples: Vec::new(),
        overflow_step: None,
        seconds: 0.0,
        truth: None,
    };
    let Some(mut state) = State::new(scheme, &prob.init) else {
        data.overflow_step = Some(0);
        return data;
    };
    let cells = grid.cells() as f64;
    let (totals0, _) = state.diagnose(scheme);
    let mut kept = Vec::new();
    let mut next = 0;
    for step in 1..=prob.steps {
        let start = Instant::now();
        let ok = state.step(grid, scheme);
        data.seconds += start.elapsed().as_secs_f64();
        if !ok {
            data.overflow_step = Some(step);
            break;
        }
        if next < prob.samples.len() && prob.samples[next] == step {
            let (totals, fields) = state.diagnose(scheme);
            let mut s = Sample {
                step,
                l2_rho: f64::NAN,
                max_rho: f64::NAN,
                l2_u: f64::NAN,
                max_u: f64::NAN,
                mass_drift: (totals[0] - totals0[0]).to_f64() / cells,
                mom_drift: [1, 2, 3].map(|a| (totals[a] - totals0[a]).to_f64() / cells),
            };
            if let Some(t) = truth {
                let (mut sr, mut su, mut mr, mut mu) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for (got, want) in fields.iter().zip(&t.fields[next]) {
                    let er = (got[0] - want[0]).to_f64();
                    let eu2: f64 = (1..4).map(|a| (got[a] - want[a]).to_f64().powi(2)).sum();
                    sr += er * er;
                    su += eu2;
                    mr = mr.max(er.abs());
                    mu = mu.max(eu2.sqrt());
                }
                s.l2_rho = (sr / cells).sqrt();
                s.l2_u = (su / cells).sqrt();
                s.max_rho = mr;
                s.max_u = mu;
            }
            data.samples.push(s);
            if keep {
                kept.push(fields);
            }
            next += 1;
        }
    }
    if keep {
        data.truth = Some(Truth { fields: kept });
    }
    data
}

/// A scheme and its binary points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spec {
    /// Double-double deviations: the ground truth.
    Truth,
    /// fp64, full populations.
    F64Full,
    /// fp64, deviations, the operator of the spec (sections 6 and 6.1): the fp64 kernel.
    F64Dev,
    /// fp64, deviations, without the correction of section 6.1.
    F64DevOpen,
    /// fp64, deviations, not the spec: closing lines in the inverse transform instead of the
    /// correction (see `Dev::closed`).
    F64DevClosed,
    /// fp64, deviations, not the spec: closing lines and rest values from the line sums (see
    /// `Dev::rest_from_sum`).
    F64DevSum,
    /// fp32, deviations.
    F32Dev,
    /// i64 store with this many fractional bits, fp64 collision, value written back.
    Store(u32),
    /// i64 store, fp64 collision, rounded increment added.
    Delta(u32),
    /// As `Delta` with the integer conservation closure.
    DeltaCons(u32),
    /// The reference operator instantiated with `Fx64<F>`: one format for everything.
    Naive(u32),
    /// The integer kernel with `s` bits for small quantities and `w` for those of order one.
    Int { s: u32, w: u32, recip: Recip },
}

/// Binary points for which the plain fixed-point transcription is compiled.
pub const NAIVE_BITS: [u32; 14] = [32, 36, 40, 44, 48, 50, 52, 54, 56, 58, 59, 60, 61, 62];

macro_rules! run_naive {
    ($bits:expr, $prob:expr, $grid:expr, $truth:expr, $($f:literal)*) => {
        match $bits {
            $($f => run_scheme(&Dev::<Fx64<$f>>::new(&$prob.par), $prob, $grid, $truth, false),)*
            other => panic!("Fx64<{other}> is not compiled in; see NAIVE_BITS"),
        }
    };
}

impl Spec {
    /// Name of the arithmetic mode, without the binary points.
    pub fn mode(&self) -> &'static str {
        match self {
            Spec::Truth => "dd",
            Spec::F64Full => "fp64-full",
            Spec::F64Dev => "fp64-dev",
            Spec::F64DevOpen => "fp64-dev-open",
            Spec::F64DevClosed => "fp64-dev-closed",
            Spec::F64DevSum => "fp64-dev-sum",
            Spec::F32Dev => "fp32-dev",
            Spec::Store(_) => "fx-store",
            Spec::Delta(_) => "fx-delta",
            Spec::DeltaCons(_) => "fx-delta-cons",
            Spec::Naive(_) => "fx-int-naive",
            Spec::Int {
                recip: Recip::Divide,
                ..
            } => "fx-int",
            Spec::Int {
                recip: Recip::Series,
                ..
            } => "fx-int-series",
        }
    }

    /// Fractional bits of the stored values and of the working format for quantities of
    /// order one, where the scheme has them.
    pub fn bits(&self) -> (Option<u32>, Option<u32>) {
        match *self {
            Spec::Store(s) | Spec::Delta(s) | Spec::DeltaCons(s) => (Some(s), None),
            Spec::Naive(f) => (Some(f), Some(f)),
            Spec::Int { s, w, .. } => (Some(s), Some(w)),
            _ => (None, None),
        }
    }

    pub fn label(&self) -> String {
        match self.bits() {
            (Some(s), Some(w)) => format!("{}({s},{w})", self.mode()),
            (Some(s), None) => format!("{}({s})", self.mode()),
            _ => self.mode().to_string(),
        }
    }

    /// Runs the scheme on the problem and compares with the ground truth when given.
    pub fn run(&self, prob: &Problem, grid: &Grid, truth: Option<&Truth>) -> RunData {
        let par = &prob.par;
        match *self {
            Spec::Truth => run_scheme(&Dev::<Dd>::new(par), prob, grid, None, true),
            Spec::F64Full => run_scheme(&Full::new(par), prob, grid, truth, false),
            Spec::F64Dev => run_scheme(&Dev::<f64>::new(par), prob, grid, truth, false),
            Spec::F64DevOpen => run_scheme(&Dev::<f64>::open(par), prob, grid, truth, false),
            Spec::F64DevSum => {
                run_scheme(&Dev::<f64>::rest_from_sum(par), prob, grid, truth, false)
            }
            Spec::F64DevClosed => run_scheme(&Dev::<f64>::closed(par), prob, grid, truth, false),
            Spec::F32Dev => run_scheme(&Dev::<f32>::new(par), prob, grid, truth, false),
            Spec::Store(s) => run_scheme(
                &FixedStore::new(par, s, WriteBack::Value),
                prob,
                grid,
                truth,
                false,
            ),
            Spec::Delta(s) => run_scheme(
                &FixedStore::new(par, s, WriteBack::Increment),
                prob,
                grid,
                truth,
                false,
            ),
            Spec::DeltaCons(s) => run_scheme(
                &FixedStore::new(par, s, WriteBack::ConservedIncrement),
                prob,
                grid,
                truth,
                false,
            ),
            Spec::Naive(f) => {
                run_naive!(f, prob, grid, truth, 32 36 40 44 48 50 52 54 56 58 59 60 61 62)
            }
            Spec::Int { s, w, recip } => match IntKernel::new(par, s, w, recip) {
                Ok(kernel) => run_scheme(&AllInteger::new(kernel), prob, grid, truth, false),
                Err(_) => RunData {
                    samples: Vec::new(),
                    overflow_step: Some(0),
                    seconds: 0.0,
                    truth: None,
                },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_tables_wrap_around() {
        let g = Grid::new([4, 3, 2]);
        assert_eq!(g.cells(), 24);
        // cell (0, 0, 0): the value of direction (+1, 0, 0) comes from (3, 0, 0)
        assert_eq!(g.src[0][lbm_core::dir_index(1, 0, 0)], 3);
        assert_eq!(g.src[0][lbm_core::dir_index(0, 0, 0)], 0);
        assert_eq!(g.src[0][lbm_core::dir_index(-1, -1, -1)], 1 + 4 * (1 + 3));
        assert_eq!(g.axis[0], [[3, 1], [8, 4], [12, 12]]);
    }
}
