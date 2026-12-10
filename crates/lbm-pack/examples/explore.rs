//! Scratch measurements while the study is in progress.
#[path = "../devsrc/data.rs"]
mod data;

use std::time::Instant;

use data::{Kind, State};
use lbm_core::{C, PATCH_CELLS, Q};
use rayon::prelude::*;

/// Dense view of a state: fixed-point lattice values of every cell.
struct Dense {
    n: [usize; 3],
    fluid: Vec<bool>,
    /// `x[cell][q]`: value on the 2^-62 lattice.
    x: Vec<[i64; Q]>,
    /// Raw bits (fp64 or the same integer).
    raw: Vec<[u64; Q]>,
    kind: Kind,
}

fn to_fix(v: f64) -> i64 {
    (v * 4_611_686_018_427_387_904.0).round_ties_even() as i64
}

impl Dense {
    fn new(s: &State) -> Self {
        let mut n = [0usize; 3];
        for c in &s.coords {
            for a in 0..3 {
                n[a] = n[a].max((c[a] as usize + 1) * 4);
            }
        }
        let cells = n[0] * n[1] * n[2];
        let mut fluid = vec![false; cells];
        let mut x = vec![[0i64; Q]; cells];
        let mut raw = vec![[0u64; Q]; cells];
        for p in 0..s.patches() {
            let o = s.coords[p].map(|c| c as usize * 4);
            for c in 0..PATCH_CELLS {
                let [cx, cy, cz] = lbm_core::cell_coords(c);
                let i = (o[0] + cx) + n[0] * ((o[1] + cy) + n[1] * (o[2] + cz));
                fluid[i] = s.flags[p * PATCH_CELLS + c] == 0;
                for q in 0..Q {
                    let b = s.f[(p * Q + q) * PATCH_CELLS + c];
                    raw[i][q] = b;
                    x[i][q] = match s.kind {
                        Kind::Fp64 => to_fix(f64::from_bits(b)),
                        Kind::Fx62 => b as i64,
                    };
                }
            }
        }
        Dense {
            n,
            fluid,
            x,
            raw,
            kind: s.kind,
        }
    }

    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.n[0] * (y + self.n[1] * z)
    }
}

/// Order-preserving map of fp64 bits to integers.
fn fmap(bits: u64) -> u64 {
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1 << 63)
    }
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn bitlen(v: u64) -> usize {
    64 - v.leading_zeros() as usize
}

/// Histograms of residual bit lengths per class and the cost they imply.
struct Cost {
    hist: Vec<[u64; 65]>,
}

impl Cost {
    fn new(classes: usize) -> Self {
        Cost {
            hist: vec![[0; 65]; classes],
        }
    }
    fn add(&mut self, class: usize, n: usize) {
        self.hist[class][n] += 1;
    }
    fn merge(&mut self, o: &Cost) {
        for (a, b) in self.hist.iter_mut().zip(&o.hist) {
            for k in 0..65 {
                a[k] += b[k];
            }
        }
    }
    /// (values, bits for the length classes, raw bits below the leading one)
    fn bits(&self) -> (u64, f64, f64) {
        let mut count = 0;
        let mut cls = 0.0;
        let mut raw = 0.0;
        for h in &self.hist {
            let tot: u64 = h.iter().sum();
            count += tot;
            for (n, &c) in h.iter().enumerate() {
                if c > 0 {
                    cls -= c as f64 * (c as f64 / tot as f64).log2();
                    raw += c as f64 * n.saturating_sub(1) as f64;
                }
            }
        }
        (count, cls, raw)
    }
    fn per_value(&self) -> f64 {
        let (c, a, b) = self.bits();
        (a + b) / c as f64
    }
    fn mean_len(&self) -> f64 {
        let (c, _, b) = self.bits();
        b / c as f64 + 1.0
    }
}

/// Residual cost of a value with lattice prediction `p`: for fixed point the integer
/// difference, for fp64 the difference of the mapped bit patterns of the value and of the
/// prediction converted to fp64.
fn resid_len(kind: Kind, raw: u64, x: i64, p: i64) -> usize {
    match kind {
        Kind::Fx62 => bitlen(zigzag(x.wrapping_sub(p))),
        Kind::Fp64 => {
            let pf = (p as f64) * (1.0 / 4_611_686_018_427_387_904.0);
            bitlen(zigzag(fmap(raw).wrapping_sub(fmap(pf.to_bits())) as i64))
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Pred {
    None,
    Diff1,
    Lorenzo { global: bool },
    Lorenzo2 { global: bool },
}

/// Lorenzo prediction of component `get` at a cell from the cells before it. `global`
/// lets it look across patch borders. Returns the prediction and the number of dimensions
/// used.
fn lorenzo(
    d: &Dense,
    pos: [usize; 3],
    global: bool,
    max_dim: usize,
    get: &impl Fn(usize) -> i64,
) -> (i64, usize) {
    let ok = |dx: usize, dy: usize, dz: usize| -> Option<usize> {
        let off = [dx, dy, dz];
        for a in 0..3 {
            if off[a] > pos[a] {
                return None;
            }
            if !global && off[a] > pos[a] % 4 {
                return None;
            }
        }
        let i = d.idx(pos[0] - dx, pos[1] - dy, pos[2] - dz);
        d.fluid[i].then_some(i)
    };
    let v = |i: Option<usize>| get(i.unwrap());
    let (x, y, z) = (ok(1, 0, 0), ok(0, 1, 0), ok(0, 0, 1));
    let (xy, xz, yz) = (ok(1, 1, 0), ok(1, 0, 1), ok(0, 1, 1));
    let xyz = ok(1, 1, 1);
    if max_dim >= 3
        && x.is_some()
        && y.is_some()
        && z.is_some()
        && xy.is_some()
        && xz.is_some()
        && yz.is_some()
        && xyz.is_some()
    {
        let p = v(x)
            .wrapping_add(v(y))
            .wrapping_add(v(z))
            .wrapping_sub(v(xy))
            .wrapping_sub(v(xz))
            .wrapping_sub(v(yz))
            .wrapping_add(v(xyz));
        return (p, 3);
    }
    if max_dim >= 2 {
        for (a, b, ab) in [(x, y, xy), (x, z, xz), (y, z, yz)] {
            if a.is_some() && b.is_some() && ab.is_some() {
                return (v(a).wrapping_add(v(b)).wrapping_sub(v(ab)), 2);
            }
        }
    }
    for a in [x, y, z] {
        if a.is_some() {
            return (v(a), 1);
        }
    }
    (0, 0)
}

fn weight_class(q: usize) -> usize {
    C[q].iter().filter(|c| **c != 0).count()
}

fn analyze(s: &State) {
    let d = Dense::new(s);
    let cells = d.x.len();
    let fluid = d.fluid.iter().filter(|f| **f).count();
    println!(
        "== {} [{}] box {:?} fluid cells {} of {}",
        s.name,
        s.kind.name(),
        d.n,
        fluid,
        cells
    );

    // Magnitudes.
    let mut mag = Cost::new(4);
    for i in 0..cells {
        if d.fluid[i] {
            for q in 0..Q {
                mag.add(weight_class(q), bitlen(d.x[i][q].unsigned_abs()));
            }
        }
    }
    for (k, h) in mag.hist.iter().enumerate() {
        let tot: u64 = h.iter().sum();
        let mean: f64 = h
            .iter()
            .enumerate()
            .map(|(n, c)| n as f64 * *c as f64)
            .sum::<f64>()
            / tot as f64;
        let lo = h.iter().position(|c| *c > 0).unwrap();
        let hi = 64 - h.iter().rev().position(|c| *c > 0).unwrap();
        println!(
            "  |value| on the 2^-62 lattice, weight class {k}: mean bit length {mean:.1} (2^{:.1}), range {lo}..{hi}",
            mean - 62.0
        );
    }

    let preds: [(&str, Pred); 6] = [
        ("none", Pred::None),
        ("diff along x in patch", Pred::Diff1),
        ("Lorenzo 3D in patch", Pred::Lorenzo { global: false }),
        ("Lorenzo 3D across patches", Pred::Lorenzo { global: true }),
        ("Lorenzo 2D in patch", Pred::Lorenzo2 { global: false }),
        ("Lorenzo 2D across patches", Pred::Lorenzo2 { global: true }),
    ];
    for (name, pred) in preds {
        let cost = (0..d.n[2])
            .into_par_iter()
            .map(|z| {
                let mut cost = Cost::new(Q * 4);
                for y in 0..d.n[1] {
                    for x in 0..d.n[0] {
                        let i = d.idx(x, y, z);
                        if !d.fluid[i] {
                            continue;
                        }
                        for q in 0..Q {
                            let get = |j: usize| d.x[j][q];
                            let (p, dim) = match pred {
                                Pred::None => (0, 0),
                                Pred::Diff1 => lorenzo(&d, [x, y, z], false, 1, &get),
                                Pred::Lorenzo { global } => lorenzo(&d, [x, y, z], global, 3, &get),
                                Pred::Lorenzo2 { global } => {
                                    lorenzo(&d, [x, y, z], global, 2, &get)
                                }
                            };
                            cost.add(q * 4 + dim, resid_len(d.kind, d.raw[i][q], d.x[i][q], p));
                        }
                    }
                }
                cost
            })
            .reduce(
                || Cost::new(Q * 4),
                |mut a, b| {
                    a.merge(&b);
                    a
                },
            );
        let (c, cls, raw) = cost.bits();
        println!(
            "  {:28} {:6.2} bits/value (classes {:.2} + raw {:.2}), mean length {:.2}, ratio {:.3}",
            name,
            cost.per_value(),
            cls / c as f64,
            raw / c as f64,
            cost.mean_len(),
            64.0 / cost.per_value()
        );
    }
}

fn syn_state(name: &str, fx: bool) -> State {
    let n = [64usize, 64, 64];
    let init: Box<data::Field> = match name {
        "sound3" => Box::new(data::sound(n, 1e-3, [0.0; 3])),
        "sound6" => Box::new(data::sound(n, 1e-6, [0.0; 3])),
        "sound9" => Box::new(data::sound(n, 1e-9, [0.0; 3])),
        "vort" => Box::new(data::vortices(n, 0.1, [0.0; 3], false)),
        "uni" => Box::new(data::sound(n, 1e-6, data::flow(0.2))),
        _ => panic!("unknown synthetic state"),
    };
    if fx {
        data::run_fx62(name, n, 0.002, 200, init.as_ref())
    } else {
        data::run_fp64(name, n, 0.002, 200, init.as_ref())
    }
}

/// Cost of Lorenzo residuals of per-cell integer components.
fn lorenzo_cost<const K: usize>(d: &Dense, v: &[[i64; K]], global: bool) -> Vec<f64> {
    let cost = (0..d.n[2])
        .into_par_iter()
        .map(|z| {
            let mut cost: Vec<Cost> = (0..K).map(|_| Cost::new(4)).collect();
            for y in 0..d.n[1] {
                for x in 0..d.n[0] {
                    let i = d.idx(x, y, z);
                    if !d.fluid[i] {
                        continue;
                    }
                    for k in 0..K {
                        let get = |j: usize| v[j][k];
                        let (p, dim) = lorenzo(d, [x, y, z], global, 3, &get);
                        cost[k].add(dim, bitlen(zigzag(v[i][k].wrapping_sub(p))));
                    }
                }
            }
            cost
        })
        .reduce(
            || (0..K).map(|_| Cost::new(4)).collect(),
            |mut a, b| {
                for k in 0..K {
                    a[k].merge(&b[k]);
                }
                a
            },
        );
    cost.iter().map(|c| c.per_value()).collect()
}

/// What a prediction from the cell's own moments could reach, estimated with fp64
/// arithmetic on the 2^-62 lattice.
fn moment_potential(s: &State) {
    let d = Dense::new(s);
    let scale = 4_611_686_018_427_387_904.0f64;
    let cells = d.x.len();
    let mut m10 = vec![[0i64; 10]; cells];
    let mut e27 = vec![[0i64; Q]; cells];
    let mut eq27 = vec![[0i64; Q]; cells];
    m10.par_iter_mut()
        .zip(e27.par_iter_mut())
        .zip(eq27.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((m, e), eq))| {
            if !d.fluid[i] {
                return;
            }
            let df: [f64; Q] = match d.kind {
                Kind::Fp64 => d.raw[i].map(f64::from_bits),
                Kind::Fx62 => d.x[i].map(|v| v as f64 / scale),
            };
            let (drho, u, n) = lbm_init::reconstruct::moments(&df, &[0.0; 3]);
            let rec = lbm_init::reconstruct::populations(drho, &u, &n, &[0.0; 3]);
            let equ = lbm_init::reconstruct::equilibrium(drho, &u);
            m[0] = to_fix(drho);
            for a in 0..3 {
                m[1 + a] = to_fix(u[a]);
            }
            for a in 0..6 {
                m[4 + a] = to_fix(n[a]);
            }
            for q in 0..Q {
                e[q] = to_fix(df[q] - rec[q]);
                eq[q] = to_fix(df[q] - equ[q]);
            }
        });
    println!("== {} [{}] moments", s.name, s.kind.name());
    let names = [
        "drho", "ux", "uy", "uz", "nxx", "nyy", "nzz", "nxy", "nxz", "nyz",
    ];
    // Sizes.
    let mean_len = |get: &dyn Fn(usize) -> i64| -> f64 {
        let mut sum = 0.0;
        let mut n = 0.0;
        for i in 0..cells {
            if d.fluid[i] {
                sum += bitlen(get(i).unsigned_abs()) as f64;
                n += 1.0;
            }
        }
        sum / n
    };
    for global in [false, true] {
        let cm = lorenzo_cost(&d, &m10, global);
        let ce = lorenzo_cost(&d, &e27, global);
        let ceq = lorenzo_cost(&d, &eq27, global);
        let cx = lorenzo_cost(&d, &d.x, global);
        println!(
            "  Lorenzo {}:",
            if global { "across patches" } else { "in patch" }
        );
        for k in 0..10 {
            println!(
                "    {:5} size 2^{:6.1}  residual {:5.2} bits",
                names[k],
                mean_len(&|i| m10[i][k]) - 62.0,
                cm[k]
            );
        }
        let sum_m: f64 = cm.iter().sum();
        let sum_e: f64 = ce.iter().sum();
        let sum_eq: f64 = ceq.iter().sum();
        let sum_x: f64 = cx.iter().sum();
        let e_size: f64 = (0..Q).map(|q| mean_len(&|i| e27[i][q])).sum::<f64>() / 27.0;
        let eq_size: f64 = (0..Q).map(|q| mean_len(&|i| eq27[i][q])).sum::<f64>() / 27.0;
        println!("    values themselves: {:.2} bits/value", sum_x / 27.0);
        println!(
            "    f - f(rho,u,stress): mean size 2^{:.1}, Lorenzo residual {:.2} bits/value",
            e_size - 62.0,
            sum_e / 27.0
        );
        println!(
            "    f - feq(rho,u):      mean size 2^{:.1}, Lorenzo residual {:.2} bits/value",
            eq_size - 62.0,
            sum_eq / 27.0
        );
        let est = (sum_m + sum_e * 17.0 / 27.0) / 27.0;
        println!(
            "    10 moments + 17/27 of the reconstruction residual: {:.2} bits/value, ratio {:.3}",
            est,
            64.0 / est
        );
        let est2 = (cm[..4].iter().sum::<f64>() + sum_eq * 23.0 / 27.0) / 27.0;
        println!(
            "    4 moments + 23/27 of the equilibrium residual: {:.2} bits/value, ratio {:.3}",
            est2,
            64.0 / est2
        );
    }
}

const BINOM: [[i64; 7]; 7] = [
    [1, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 0, 0, 0],
    [1, 3, 3, 1, 0, 0, 0],
    [1, 4, 6, 4, 1, 0, 0],
    [1, 5, 10, 10, 5, 1, 0],
    [1, 6, 15, 20, 15, 6, 1],
];

/// Prediction by the tensor product of backward differences of order up to `k` per axis.
/// Along each axis the order is the largest for which every cell of the stencil is fluid
/// (and, unless `global`, lies in the patch). Returns the prediction and the orders.
fn tensor_predict(
    d: &Dense,
    pos: [usize; 3],
    k: usize,
    global: bool,
    get: &impl Fn(usize) -> i64,
) -> (i64, [usize; 3]) {
    // Largest order per axis by reach.
    let mut ord = [0usize; 3];
    for a in 0..3 {
        let reach = if global { pos[a] } else { pos[a] % 4 };
        ord[a] = k.min(reach);
    }
    // Shrink until the whole stencil is fluid.
    loop {
        let mut ok = true;
        'scan: for l in 0..=ord[2] {
            for j in 0..=ord[1] {
                for i in 0..=ord[0] {
                    if !d.fluid[d.idx(pos[0] - i, pos[1] - j, pos[2] - l)] {
                        ok = false;
                        break 'scan;
                    }
                }
            }
        }
        if ok {
            break;
        }
        // Reduce the largest order.
        let a = (0..3).max_by_key(|a| ord[*a]).unwrap();
        if ord[a] == 0 {
            break;
        }
        ord[a] -= 1;
    }
    let mut p = 0i64;
    for l in 0..=ord[2] {
        for j in 0..=ord[1] {
            for i in 0..=ord[0] {
                if i + j + l == 0 {
                    continue;
                }
                let c = BINOM[ord[0]][i] * BINOM[ord[1]][j] * BINOM[ord[2]][l];
                let sign = if (i + j + l) % 2 == 1 { 1 } else { -1 };
                let v = get(d.idx(pos[0] - i, pos[1] - j, pos[2] - l));
                p = p.wrapping_add(v.wrapping_mul(c * sign));
            }
        }
    }
    (p, ord)
}

fn order_scan(s: &State) {
    let d = Dense::new(s);
    println!("== {} [{}] tensor differences", s.name, s.kind.name());
    for global in [false, true] {
        for k in 0..=6usize {
            if !global && k >= 4 {
                continue;
            }
            let cost = (0..d.n[2])
                .into_par_iter()
                .map(|z| {
                    let mut cost = Cost::new(Q * 343);
                    for y in 0..d.n[1] {
                        for x in 0..d.n[0] {
                            let i = d.idx(x, y, z);
                            if !d.fluid[i] {
                                continue;
                            }
                            for q in 0..Q {
                                let get = |j: usize| d.x[j][q];
                                let (p, o) = tensor_predict(&d, [x, y, z], k, global, &get);
                                cost.add(
                                    q * 343 + o[0] + 7 * o[1] + 49 * o[2],
                                    resid_len(d.kind, d.raw[i][q], d.x[i][q], p),
                                );
                            }
                        }
                    }
                    cost
                })
                .reduce(
                    || Cost::new(Q * 343),
                    |mut a, b| {
                        a.merge(&b);
                        a
                    },
                );
            println!(
                "  order {k} {:15} {:6.2} bits/value, ratio {:.3}",
                if global { "across patches" } else { "in patch" },
                cost.per_value(),
                64.0 / cost.per_value()
            );
        }
    }
}

/// Correction of the spatial prediction of every direction from the spatial prediction
/// errors of the rest, face and three edge directions of the same cell: the error divided
/// by the lattice weight is taken to be a polynomial of total degree two in the velocity.
/// `e[q]` is the error `X - P` of the directions decoded so far; returns the correction
/// for direction `q` in lattice units.
fn cross_correction(e: &[i64; Q], q: usize) -> i64 {
    let c = C[q];
    let nz = c.iter().filter(|v| **v != 0).count();
    if nz < 2 {
        return 0;
    }
    let dir = |c: [i32; 3]| lbm_core::dir_index(c[0], c[1], c[2]);
    let g0 = e[13];
    // Errors divided by the weight, in units of the rest weight: faces times 4.
    let face = |a: usize, s: i32| {
        let mut v = [0; 3];
        v[a] = s;
        e[dir(v)].wrapping_mul(4)
    };
    // Mixed coefficient of the plane (a, b) from its (+, +) edge.
    let mixed = |a: usize, b: usize| {
        let mut v = [0; 3];
        v[a] = 1;
        v[b] = 1;
        e[dir(v)]
            .wrapping_mul(16)
            .wrapping_sub(face(a, 1))
            .wrapping_sub(face(b, 1))
            .wrapping_add(g0)
    };
    let mut g = g0;
    let axes: Vec<usize> = (0..3).filter(|a| c[*a] != 0).collect();
    for &a in &axes {
        g = g.wrapping_add(face(a, c[a]).wrapping_sub(g0));
    }
    for i in 0..axes.len() {
        for j in i + 1..axes.len() {
            let (a, b) = (axes[i], axes[j]);
            if nz == 2 && c[a] == 1 && c[b] == 1 {
                return 0;
            }
            let m = mixed(a, b);
            g = if c[a] * c[b] > 0 {
                g.wrapping_add(m)
            } else {
                g.wrapping_sub(m)
            };
        }
    }
    let shift = 2 * nz as u32;
    // Rounded division by 4^nz.
    (g.wrapping_add(1 << (shift - 1))) >> shift
}

fn cross_scan(s: &State) {
    let d = Dense::new(s);
    println!(
        "== {} [{}] spatial order x direction correction",
        s.name,
        s.kind.name()
    );
    for k in 1..=4usize {
        for cross in [false, true] {
            let cost = (0..d.n[2])
                .into_par_iter()
                .map(|z| {
                    let mut cost = Cost::new(Q * 125);
                    for y in 0..d.n[1] {
                        for x in 0..d.n[0] {
                            let i = d.idx(x, y, z);
                            if !d.fluid[i] {
                                continue;
                            }
                            let mut p = [0i64; Q];
                            let mut e = [0i64; Q];
                            let mut cls = 0;
                            for q in 0..Q {
                                let get = |j: usize| d.x[j][q];
                                let (pq, o) = tensor_predict(&d, [x, y, z], k, true, &get);
                                p[q] = pq;
                                e[q] = d.x[i][q].wrapping_sub(pq);
                                cls = o[0] + 5 * o[1] + 25 * o[2];
                            }
                            for q in 0..Q {
                                let corr = if cross { cross_correction(&e, q) } else { 0 };
                                cost.add(
                                    q * 125 + cls,
                                    resid_len(
                                        d.kind,
                                        d.raw[i][q],
                                        d.x[i][q],
                                        p[q].wrapping_add(corr),
                                    ),
                                );
                            }
                        }
                    }
                    cost
                })
                .reduce(
                    || Cost::new(Q * 125),
                    |mut a, b| {
                        a.merge(&b);
                        a
                    },
                );
            // Per weight class.
            let mut per = [0.0f64; 4];
            let mut cnt = [0.0f64; 4];
            for q in 0..Q {
                let mut c = Cost::new(125);
                c.hist.copy_from_slice(&cost.hist[q * 125..(q + 1) * 125]);
                let (n, a, b) = c.bits();
                per[weight_class(q)] += a + b;
                cnt[weight_class(q)] += n as f64;
            }
            println!(
                "  order {k} across patches, correction {:5}: {:6.2} bits/value, ratio {:.3}   by class rest/face/edge/corner {:.1} {:.1} {:.1} {:.1}",
                cross,
                cost.per_value(),
                64.0 / cost.per_value(),
                per[0] / cnt[0],
                per[1] / cnt[1],
                per[2] / cnt[2],
                per[3] / cnt[3]
            );
        }
    }
}

/// Prediction of a point from its neighbours along one axis at distance `s` and `3 s`:
/// cubic through four points, linear through the two nearest, or one-sided when one side
/// is missing. `get(offset)` returns the value at the signed offset in units of `s`, or
/// `None` where there is no usable cell. Returns the prediction and a class.
fn interp_predict(get: &impl Fn(i64) -> Option<i64>, cubic: bool) -> (i64, usize) {
    let (a, b) = (get(-1), get(1));
    match (a, b) {
        (Some(a), Some(b)) => {
            if cubic && let (Some(aa), Some(bb)) = (get(-3), get(3)) {
                // (-1, 9, 9, -1) / 16 in 128-bit arithmetic.
                let v = 9 * (a as i128 + b as i128) - (aa as i128 + bb as i128);
                (((v + 8) >> 4) as i64, 3)
            } else {
                ((((a as i128) + (b as i128)) >> 1) as i64, 2)
            }
        }
        (Some(a), None) => match get(-3) {
            // Linear extrapolation from two points on one side: a + (a - aa) / 2.
            Some(aa) if cubic => ((a as i128 + ((a as i128 - aa as i128) >> 1)) as i64, 1),
            _ => (a, 1),
        },
        (None, Some(b)) => match get(3) {
            Some(bb) if cubic => ((b as i128 + ((b as i128 - bb as i128) >> 1)) as i64, 1),
            _ => (b, 1),
        },
        (None, None) => (0, 0),
    }
}

/// Multi-level interpolation inside cubes of `block` cells (0: the whole box).
fn interp_scan(s: &State, block: usize) {
    let d = Dense::new(s);
    println!(
        "== {} [{}] multi-level interpolation, block {}",
        s.name,
        s.kind.name(),
        block
    );
    let nmax = d.n.iter().copied().max().unwrap();
    let bsize = if block == 0 {
        nmax.next_power_of_two()
    } else {
        block
    };
    let levels = bsize.trailing_zeros() as usize;
    for cubic in [false, true] {
        for cross in [false, true] {
            // Spatial prediction of every cell and direction.
            let cells = d.x.len();
            let mut pred = vec![[0i64; Q]; cells];
            let mut class = vec![0u8; cells];
            // Coarsest points: predicted from nothing.
            for lev in (0..levels).rev() {
                let st = 1usize << lev;
                for axis in 0..3 {
                    // Points whose coordinate along `axis` (inside the block) is an odd multiple of st,
                    // along earlier axes a multiple of st, along later axes a multiple of 2 st.
                    let res: Vec<(usize, [i64; Q], u8)> = (0..cells)
                        .into_par_iter()
                        .filter_map(|i| {
                            if !d.fluid[i] {
                                return None;
                            }
                            let pos = [i % d.n[0], (i / d.n[0]) % d.n[1], i / (d.n[0] * d.n[1])];
                            let loc = pos.map(|v| v % bsize);
                            for a in 0..3 {
                                let need = if a < axis {
                                    st
                                } else if a == axis {
                                    st
                                } else {
                                    2 * st
                                };
                                if loc[a] % need != 0 {
                                    return None;
                                }
                            }
                            if (loc[axis] / st) % 2 != 1 {
                                return None;
                            }
                            let mut p = [0i64; Q];
                            let mut cl = 0;
                            for q in 0..Q {
                                let get = |o: i64| -> Option<i64> {
                                    let t = loc[axis] as i64 + o * st as i64;
                                    if t < 0 || t >= bsize as i64 {
                                        return None;
                                    }
                                    let mut np = pos;
                                    let g = pos[axis] as i64 + o * st as i64;
                                    if g < 0 || g >= d.n[axis] as i64 {
                                        return None;
                                    }
                                    np[axis] = g as usize;
                                    let j = d.idx(np[0], np[1], np[2]);
                                    d.fluid[j].then(|| d.x[j][q])
                                };
                                let (v, c) = interp_predict(&get, cubic);
                                p[q] = v;
                                cl = c;
                            }
                            Some((i, p, (1 + lev.min(4) * 4 + cl) as u8))
                        })
                        .collect();
                    for (i, p, c) in res {
                        pred[i] = p;
                        class[i] = c;
                    }
                }
            }
            let mut cost = Cost::new(Q * 32);
            for i in 0..cells {
                if !d.fluid[i] {
                    continue;
                }
                let mut e = [0i64; Q];
                for q in 0..Q {
                    e[q] = d.x[i][q].wrapping_sub(pred[i][q]);
                }
                for q in 0..Q {
                    let corr = if cross { cross_correction(&e, q) } else { 0 };
                    cost.add(
                        q * 32 + class[i] as usize,
                        resid_len(
                            d.kind,
                            d.raw[i][q],
                            d.x[i][q],
                            pred[i][q].wrapping_add(corr),
                        ),
                    );
                }
            }
            println!(
                "  {} interpolation, correction {:5}: {:6.2} bits/value, ratio {:.3}",
                if cubic { "cubic " } else { "linear" },
                cross,
                cost.per_value(),
                64.0 / cost.per_value()
            );
        }
    }
}

/// Empirical entropy in bits per sample of integer samples.
fn entropy_bits(v: &mut [i64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable();
    let n = v.len() as f64;
    let mut h = 0.0;
    let mut run = 1usize;
    for k in 1..=v.len() {
        if k < v.len() && v[k] == v[k - 1] {
            run += 1;
        } else {
            let p = run as f64 / n;
            h -= p * p.log2();
            run = 1;
        }
    }
    h
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// Cells whose six face neighbours are fluid cells inside the box.
fn interior_cells(d: &Dense) -> Vec<usize> {
    (0..d.x.len())
        .filter(|&i| {
            if !d.fluid[i] {
                return false;
            }
            let p = [i % d.n[0], (i / d.n[0]) % d.n[1], i / (d.n[0] * d.n[1])];
            (0..3).all(|a| {
                if p[a] == 0 || p[a] + 1 >= d.n[a] {
                    return false;
                }
                let mut m = p;
                m[a] -= 1;
                let mut q = p;
                q[a] += 1;
                d.fluid[d.idx(m[0], m[1], m[2])] && d.fluid[d.idx(q[0], q[1], q[2])]
            })
        })
        .collect()
}

/// Rounding noise of one collision: every interior cell is collided in fp64 and with the
/// integer kernel (S = W = 62), and in double-double from the same inputs. The difference
/// is the error the step adds to each value: in units of the last place for fp64 and of
/// 2^-62 for fixed point.
fn noise_scan(s: &State, nu: f64, bulk: f64) {
    use lbm_fxexp::intk::{IntGrad, IntKernel, IntNb, Recip};
    use lbm_ref::{
        CellForce, Dd, Lattice, Neighbor, Params, Real, collide, density_slope, gradient_row,
        macroscopic,
    };
    fn grad<R: Real>(
        lat: &Lattice<R>,
        mac: &[(R, [R; 3])],
        i: usize,
        nb: &dyn Fn(usize, usize, i64) -> usize,
    ) -> lbm_ref::Gradients<R> {
        let mut g = lbm_ref::Gradients::zero();
        for a in 0..3 {
            let (m, p) = (mac[nb(i, a, -1)], mac[nb(i, a, 1)]);
            let minus = Neighbor::Fluid { drho: m.0, u: m.1 };
            let plus = Neighbor::Fluid { drho: p.0, u: p.1 };
            g.u[a] = gradient_row(lat, &mac[i].1, &minus, &plus);
            g.rho[a] = density_slope(mac[i].0, &minus, &plus);
        }
        g
    }
    let d = Dense::new(s);
    let par_f = Params {
        sigma: 0.98,
        c_wale: 0.0,
        ..Params::<f64>::new(nu, bulk)
    };
    let par_d: Params<Dd> = par_f.convert();
    let lat_f = Lattice::<f64>::new();
    let lat_d = Lattice::<Dd>::new();
    let kernel = IntKernel::new(&par_d, 62, 62, Recip::Divide).expect("kernel");
    let cells = interior_cells(&d);
    let scale = 4_611_686_018_427_387_904.0f64;
    // Inputs of both paths for every cell.
    let in_f: Vec<[f64; Q]> =
        d.x.par_iter()
            .zip(d.raw.par_iter())
            .map(|(x, r)| match d.kind {
                Kind::Fp64 => r.map(f64::from_bits),
                Kind::Fx62 => x.map(|v| v as f64 / scale),
            })
            .collect();
    let mac_f: Vec<(f64, [f64; 3])> = in_f
        .par_iter()
        .map(|c| macroscopic(c, &CellForce::none()))
        .collect();
    let in_fd: Vec<[Dd; Q]> = in_f.par_iter().map(|c| c.map(Dd::from_f64)).collect();
    let mac_fd: Vec<(Dd, [Dd; 3])> = in_fd
        .par_iter()
        .map(|c| macroscopic(c, &CellForce::none()))
        .collect();
    let in_xd: Vec<[Dd; Q]> =
        d.x.par_iter()
            .map(|c| c.map(|v| Dd::from_i64(v).scale2(-62)))
            .collect();
    let mac_xd: Vec<(Dd, [Dd; 3])> = in_xd
        .par_iter()
        .map(|c| macroscopic(c, &CellForce::none()))
        .collect();
    let mac_x: Vec<[i64; 4]> = d.x.par_iter().map(|c| kernel.macros(c)).collect();
    let nb = |i: usize, a: usize, s: i64| -> usize {
        let mut p = [i % d.n[0], (i / d.n[0]) % d.n[1], i / (d.n[0] * d.n[1])];
        p[a] = (p[a] as i64 + s) as usize;
        d.idx(p[0], p[1], p[2])
    };
    // Per cell and direction: (fp64 error in ulps, fp64 error in 2^-62, fixed error, |value| bits).
    let rows: Vec<[(i64, f64, i64, u32); Q]> = cells
        .par_iter()
        .map(|&i| {
            let gf = grad(&lat_f, &mac_f, i, &nb);
            let post_f = collide(&lat_f, &in_f[i], Some(&gf), &CellForce::none(), &par_f).f;
            let gfd = grad(&lat_d, &mac_fd, i, &nb);
            let post_fd = collide(&lat_d, &in_fd[i], Some(&gfd), &CellForce::none(), &par_d).f;
            let mut gi = IntGrad::default();
            for a in 0..3 {
                let (u, r) = kernel.gradient_axis(
                    &mac_x[i],
                    &IntNb::Fluid(mac_x[nb(i, a, -1)]),
                    &IntNb::Fluid(mac_x[nb(i, a, 1)]),
                );
                gi.u[a] = u;
                gi.rho[a] = r;
            }
            let post_x = kernel.collide(&d.x[i], Some(&gi)).0;
            let gxd = grad(&lat_d, &mac_xd, i, &nb);
            let post_xd = collide(&lat_d, &in_xd[i], Some(&gxd), &CellForce::none(), &par_d).f;
            let mut out = [(0i64, 0.0f64, 0i64, 0u32); Q];
            for q in 0..Q {
                let exact = post_fd[q].to_f64();
                let ulps = fmap(post_f[q].to_bits()).wrapping_sub(fmap(exact.to_bits())) as i64;
                let lat_err = (Dd::from_f64(post_f[q]) - post_fd[q]).scale2(62).to_f64();
                let xd = post_xd[q].scale2(62).round_to_i64().unwrap_or(0);
                out[q] = (
                    ulps,
                    lat_err,
                    post_x[q].wrapping_sub(xd),
                    bitlen(post_x[q].unsigned_abs()) as u32,
                );
            }
            out
        })
        .collect();
    println!(
        "== {} [{}] rounding noise of one collision, {} interior cells, nu {nu}, bulk ratio {bulk}",
        s.name,
        s.kind.name(),
        cells.len()
    );
    println!(
        "  class  |value| bits on 2^-62 | fp64: rms ulps  H(ulps)  rms x 2^-62 | fixed: rms x 2^-62  H  max"
    );
    let mut tot = [0.0f64; 2];
    for k in 0..4 {
        let mut ulps = Vec::new();
        let mut lat = Vec::new();
        let mut fx = Vec::new();
        let mut mag = 0.0;
        for row in &rows {
            for q in 0..Q {
                if weight_class(q) == k {
                    ulps.push(row[q].0);
                    lat.push(row[q].1);
                    fx.push(row[q].2);
                    mag += f64::from(row[q].3);
                }
            }
        }
        let n = ulps.len() as f64;
        let ulps_f: Vec<f64> = ulps.iter().map(|v| *v as f64).collect();
        let fx_f: Vec<f64> = fx.iter().map(|v| *v as f64).collect();
        let max = fx.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let hf = entropy_bits(&mut ulps);
        let hx = entropy_bits(&mut fx);
        tot[0] += hf * n;
        tot[1] += hx * n;
        println!(
            "  {k}      {:6.1}               | {:8.2}  {:6.2}  {:10.3e}  | {:8.2}  {:5.2}  {max}",
            mag / n,
            rms(&ulps_f),
            hf,
            rms(&lat),
            rms(&fx_f),
            hx
        );
    }
    let n = (rows.len() * Q) as f64;
    println!(
        "  noise entropy per value: fp64 {:.2} bits, fixed point {:.2} bits",
        tot[0] / n,
        tot[1] / n
    );
}

/// Accumulated rounding error: the box is advanced from the same initial state in fp64 and
/// in double-double, and with the integer kernel and in double-double.
fn drift_scan(name: &str, n: usize, steps: usize, init: &data::Field) {
    use lbm_ref::{Dd, Sim};
    let dims = [n; 3];
    let nu = 0.002;
    let par = data::params(nu);
    let mut sf = Sim::<f64>::new(n, n, n, par).expect("box");
    sf.set_equilibrium(|x, y, z| {
        let (drho, u) = init(x as f64, y as f64, z as f64);
        (1.0 + drho, u)
    });
    let mut sd = Sim::<Dd>::new(n, n, n, par.convert()).expect("box");
    for (a, b) in sd.populations_mut().iter_mut().zip(sf.populations()) {
        *a = b.map(Dd::from_f64);
    }
    let mut bx = data::PeriodicIntBox::new(dims, nu, init);
    let mut sx = Sim::<Dd>::new(n, n, n, par.convert()).expect("box");
    for (a, b) in sx.populations_mut().iter_mut().zip(&bx.f) {
        *a = b.map(|v| Dd::from_i64(v).scale2(-62));
    }
    for _ in 0..steps {
        sf.step();
        sd.step();
        bx.step();
        sx.step();
    }
    let mut ulps = Vec::new();
    let mut lat_f = Vec::new();
    let mut fx = Vec::new();
    for i in 0..sf.populations().len() {
        for q in 0..Q {
            let a = sf.populations()[i][q];
            let b = sd.populations()[i][q];
            ulps.push(fmap(a.to_bits()).wrapping_sub(fmap(b.to_f64().to_bits())) as i64 as f64);
            lat_f.push((Dd::from_f64(a) - b).scale2(62).to_f64());
            fx.push(bx.f[i][q] as f64 - sx.populations()[i][q].scale2(62).to_f64());
        }
    }
    println!(
        "== {name}, {n}^3, {steps} steps: accumulated error rms fp64 {:.3e} ulps = {:.3e} x 2^-62 (2^{:.1}), fixed {:.3e} x 2^-62 (2^{:.1})",
        rms(&ulps),
        rms(&lat_f),
        rms(&lat_f).log2(),
        rms(&fx),
        rms(&fx).log2()
    );
}

/// Bits per value of the tensor prediction with order `kl` for the ten free directions and
/// order `kh` for the other 17, corrected across directions with the errors of order `kh`.
fn hsplit_scan(s: &State) {
    let d = Dense::new(s);
    println!(
        "== {} [{}] separate orders for the free and the corrected directions",
        s.name,
        s.kind.name()
    );
    let free = lbm_pack::predict::FREE;
    for kl in 1..=4usize {
        let mut line = format!("  free order {kl}:");
        for kh in 0..=4usize {
            let cost = (0..d.n[2])
                .into_par_iter()
                .map(|z| {
                    let mut cost = Cost::new(Q);
                    for y in 0..d.n[1] {
                        for x in 0..d.n[0] {
                            let i = d.idx(x, y, z);
                            if !d.fluid[i] {
                                continue;
                            }
                            let mut pl = [0i64; Q];
                            let mut ph = [0i64; Q];
                            let mut eh = [0i64; Q];
                            for q in 0..Q {
                                let get = |j: usize| d.x[j][q];
                                pl[q] = tensor_predict(&d, [x, y, z], kl, true, &get).0;
                                ph[q] = if kh == 0 {
                                    0
                                } else {
                                    tensor_predict(&d, [x, y, z], kh, true, &get).0
                                };
                                eh[q] = d.x[i][q].wrapping_sub(ph[q]);
                            }
                            for q in 0..Q {
                                let p = if free.contains(&q) {
                                    pl[q]
                                } else {
                                    ph[q].wrapping_add(cross_correction(&eh, q))
                                };
                                cost.add(q, resid_len(d.kind, d.raw[i][q], d.x[i][q], p));
                            }
                        }
                    }
                    cost
                })
                .reduce(
                    || Cost::new(Q),
                    |mut a, b| {
                        a.merge(&b);
                        a
                    },
                );
            line += &format!("  corrected order {kh}: {:5.2}", cost.per_value());
        }
        println!("{line}");
    }
}

/// Least-squares prediction of what the order-4 tensor prediction misses, from its misses
/// at the causal neighbours of radius `r` (same direction), fitted on the data itself: the
/// gain any linear correction of that reach could bring. `weighted` divides every sample
/// by the local size of the misses, so the fit minimises something closer to bits.
fn ls_scan(s: &State, r: i64, weighted: bool, cross_feat: bool) {
    let d = Dense::new(s);
    let mut offs: Vec<[i64; 3]> = Vec::new();
    for dz in -r..=r {
        for dy in -r..=r {
            for dx in -r..=r {
                if dz < 0 || (dz == 0 && dy < 0) || (dz == 0 && dy == 0 && dx < 0) {
                    offs.push([dx, dy, dz]);
                }
            }
        }
    }
    let m = offs.len();
    let pos = |i: usize| [i % d.n[0], (i / d.n[0]) % d.n[1], i / (d.n[0] * d.n[1])];
    let at = |i: usize, o: &[i64; 3]| -> Option<usize> {
        let p = pos(i);
        let c = [0, 1, 2].map(|a| p[a] as i64 + o[a]);
        (0..3)
            .all(|a| c[a] >= 0 && c[a] < d.n[a] as i64)
            .then(|| d.idx(c[0] as usize, c[1] as usize, c[2] as usize))
    };
    // Order-4 prediction and its miss wherever the stencil is complete.
    let p4: Vec<Option<[i64; Q]>> = (0..d.x.len())
        .into_par_iter()
        .map(|i| {
            if !d.fluid[i] || tensor_predict(&d, pos(i), 4, true, &|_| 0).1 != [4, 4, 4] {
                return None;
            }
            Some(std::array::from_fn(|q| {
                tensor_predict(&d, pos(i), 4, true, &|j| d.x[j][q]).0
            }))
        })
        .collect();
    let e4 = |i: usize, q: usize| d.x[i][q].wrapping_sub(p4[i].expect("complete stencil")[q]);
    let cells: Vec<usize> = (0..d.x.len())
        .into_par_iter()
        .filter(|&i| {
            p4[i].is_some()
                && offs
                    .iter()
                    .all(|o| at(i, o).is_some_and(|j| p4[j].is_some()))
        })
        .collect();
    // Rank of every direction in the coding order; with `cross_feat` the misses of the
    // directions before it in the same cell are features too.
    let rank: [usize; Q] = std::array::from_fn(|q| {
        lbm_pack::predict::ORDER
            .iter()
            .position(|&o| o == q)
            .expect("permutation")
    });
    let m_of = |q: usize| m + if cross_feat { rank[q] } else { 0 };
    let features = |i: usize, q: usize, f: &mut [f64]| {
        for (fi, o) in f.iter_mut().zip(&offs) {
            *fi = e4(at(i, o).expect("checked"), q) as f64;
        }
        if cross_feat {
            for (k, &qq) in lbm_pack::predict::ORDER[..rank[q]].iter().enumerate() {
                f[m + k] = e4(i, qq) as f64;
            }
        }
    };
    let coef: Vec<Vec<f64>> = (0..Q)
        .into_par_iter()
        .map(|q| {
            let m = m_of(q);
            let mut a = vec![0.0f64; m * m];
            let mut b = vec![0.0f64; m];
            let mut f = vec![0.0f64; m];
            for &i in cells.iter().step_by(2) {
                features(i, q, &mut f);
                let y = e4(i, q) as f64;
                let w = if weighted {
                    1.0 / (f.iter().map(|v| v * v).sum::<f64>() / m as f64 + 1.0)
                } else {
                    1.0
                };
                for u in 0..m {
                    let fu = f[u] * w;
                    b[u] += fu * y;
                    for v in 0..=u {
                        a[u * m + v] += fu * f[v];
                    }
                }
            }
            for u in 0..m {
                for v in 0..u {
                    a[v * m + u] = a[u * m + v];
                }
            }
            let tr: f64 = (0..m).map(|u| a[u * m + u]).sum::<f64>() / m as f64;
            for u in 0..m {
                a[u * m + u] += 1e-9 * tr;
            }
            cholesky_solve(&mut a, &mut b, m);
            b
        })
        .collect();
    if std::env::var_os("LS_COEF").is_some() {
        for q in [13usize, 14, 17, 26] {
            let mut line = format!("  q {q:2}:");
            for (cv, o) in coef[q].iter().zip(&offs) {
                if cv.abs() > 0.05 {
                    line += &format!(" ({},{},{}) {:+.2}", o[0], o[1], o[2], cv);
                }
            }
            println!("{line}");
        }
    }
    let parts: Vec<[Cost; 4]> = cells
        .par_chunks(4096)
        .map(|list| {
            let mut c = [Cost::new(Q), Cost::new(Q), Cost::new(Q), Cost::new(Q)];
            let mut f = vec![0.0f64; m + Q];
            for &i in list {
                let base = p4[i].expect("checked");
                let mut pl = [0i64; Q];
                let mut el = [0i64; Q];
                let mut ea = [0i64; Q];
                for q in 0..Q {
                    features(i, q, &mut f[..m_of(q)]);
                    let acc: f64 = coef[q].iter().zip(&f).map(|(cv, fv)| cv * fv).sum();
                    pl[q] = base[q].wrapping_add(acc.round() as i64);
                    el[q] = d.x[i][q].wrapping_sub(pl[q]);
                    ea[q] = e4(i, q);
                }
                for q in 0..Q {
                    let (raw, x) = (d.raw[i][q], d.x[i][q]);
                    c[0].add(q, resid_len(d.kind, raw, x, base[q]));
                    c[1].add(q, resid_len(d.kind, raw, x, pl[q]));
                    c[2].add(
                        q,
                        resid_len(
                            d.kind,
                            raw,
                            x,
                            base[q].wrapping_add(cross_correction(&ea, q)),
                        ),
                    );
                    c[3].add(
                        q,
                        resid_len(d.kind, raw, x, pl[q].wrapping_add(cross_correction(&el, q))),
                    );
                }
            }
            c
        })
        .collect();
    let mut costs = [Cost::new(Q), Cost::new(Q), Cost::new(Q), Cost::new(Q)];
    for p in &parts {
        for k in 0..4 {
            costs[k].merge(&p[k]);
        }
    }
    println!(
        "== {} [{}] order 4 + least squares on its misses, radius {r} ({m} neighbours{}, {}), {} cells: order 4 {:.2}, + LS {:.2}; with correction across directions: {:.2}, + LS {:.2} bits/value",
        s.name,
        s.kind.name(),
        if cross_feat {
            " and the directions before it"
        } else {
            ""
        },
        if weighted { "weighted" } else { "unweighted" },
        cells.len(),
        costs[0].per_value(),
        costs[1].per_value(),
        costs[2].per_value(),
        costs[3].per_value()
    );
}

/// Solves `a x = b` in place (`a` symmetric positive definite, `m x m`); `b` receives `x`.
fn cholesky_solve(a: &mut [f64], b: &mut [f64], m: usize) {
    for j in 0..m {
        let mut s = a[j * m + j];
        for k in 0..j {
            s -= a[j * m + k] * a[j * m + k];
        }
        let l = s.max(1e-300).sqrt();
        a[j * m + j] = l;
        for i in j + 1..m {
            let mut s = a[i * m + j];
            for k in 0..j {
                s -= a[i * m + k] * a[j * m + k];
            }
            a[i * m + j] = s / l;
        }
    }
    for i in 0..m {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * m + k] * b[k];
        }
        b[i] = s / a[i * m + i];
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in i + 1..m {
            s -= a[k * m + i] * b[k];
        }
        b[i] = s / a[i * m + i];
    }
}

fn timed<T>(mut work: impl FnMut() -> T) -> (T, f64) {
    let t = Instant::now();
    let mut r = work();
    let mut best = t.elapsed().as_secs_f64();
    let mut spent = best;
    while spent < 1.0 {
        let t = Instant::now();
        r = work();
        let dt = t.elapsed().as_secs_f64();
        spent += dt;
        best = best.min(dt);
    }
    (r, best)
}

fn bench(s: &State, block: usize) {
    use lbm_pack::{Group, Method, Options, Order, Stage, Transform};
    let kind = match s.kind {
        Kind::Fp64 => lbm_pack::Kind::Fp64,
        Kind::Fx62 => lbm_pack::Kind::Fixed,
    };
    let mb = s.f_bytes() as f64 / 1e6;
    println!(
        "== {} [{}] {:.1} MB, {} patches, blocks of {} patches",
        s.name,
        s.kind.name(),
        mb,
        s.patches(),
        block
    );
    let tr = |order: [u8; 3], cross: bool, neighbours: bool| {
        Some(Transform {
            order: Order::Fixed(order),
            cross,
            neighbours,
        })
    };
    let methods: Vec<(&str, Method)> = vec![
        ("zlib-1 as stored", Method::deflate(1, Group::None)),
        ("zlib-1 bytes", Method::deflate(1, Group::Bytes)),
        ("zlib-6 bytes", Method::deflate(6, Group::Bytes)),
        (
            "d1 in patch + zlib-1 bytes",
            Method {
                transform: tr([1, 1, 1], false, false),
                stage: Stage::Deflate {
                    level: 1,
                    group: Group::Bytes,
                },
            },
        ),
        (
            "d1 in patch + lengths",
            Method {
                transform: tr([1, 1, 1], false, false),
                stage: Stage::Lengths,
            },
        ),
        (
            "d3 in patch + lengths",
            Method {
                transform: tr([3, 3, 3], false, false),
                stage: Stage::Lengths,
            },
        ),
        (
            "d1 + lengths",
            Method {
                transform: tr([1, 1, 1], false, true),
                stage: Stage::Lengths,
            },
        ),
        (
            "d2 + lengths",
            Method {
                transform: tr([2, 2, 2], false, true),
                stage: Stage::Lengths,
            },
        ),
        (
            "d3 + lengths",
            Method {
                transform: tr([3, 3, 3], false, true),
                stage: Stage::Lengths,
            },
        ),
        (
            "d4 + lengths",
            Method {
                transform: tr([4, 4, 4], false, true),
                stage: Stage::Lengths,
            },
        ),
        ("d1 + cross + lengths", Method::predictive(1)),
        ("d2 + cross + lengths", Method::predictive(2)),
        ("d3 + cross + lengths", Method::predictive(3)),
        ("d4 + cross + lengths", Method::predictive(4)),
        (
            "best<=4 + cross + lengths",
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
            "d4 + cross + zlib-1 bytes",
            Method {
                transform: tr([4, 4, 4], true, true),
                stage: Stage::Deflate {
                    level: 1,
                    group: Group::Bytes,
                },
            },
        ),
        (
            "d4 + cross + zlib-6 bits",
            Method {
                transform: tr([4, 4, 4], true, true),
                stage: Stage::Deflate {
                    level: 6,
                    group: Group::Bits,
                },
            },
        ),
    ];
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for (name, method) in methods {
        let opt = Options::new(method, block);
        let (packed, t_all) = timed(|| lbm_pack::pack(&s.f, kind, Some(&s.nbr), &opt).unwrap());
        let (_, t_one) =
            timed(|| one.install(|| lbm_pack::pack(&s.f, kind, Some(&s.nbr), &opt).unwrap()));
        let mut back = vec![0u64; s.f.len()];
        let (_, u_all) = timed(|| lbm_pack::unpack_into(&packed, &mut back).unwrap());
        let (_, u_one) =
            timed(|| one.install(|| lbm_pack::unpack_into(&packed, &mut back).unwrap()));
        assert!(back == s.f, "round trip failed for {name}");
        println!(
            "  {:28} ratio {:6.3}  {:5.2} bits/value  pack {:6.0} / {:6.0} MB/s  unpack {:6.0} / {:6.0} MB/s (1 thread / all)",
            name,
            s.f_bytes() as f64 / packed.len() as f64,
            packed.len() as f64 * 8.0 / s.f.len() as f64,
            mb / t_one,
            mb / t_all,
            mb / u_one,
            mb / u_all
        );
    }
}

fn load(name: &str) -> State {
    for p in data::checkpoint_paths() {
        if p.to_string_lossy()
            .replace('\\', "/")
            .contains(&format!("/{name}/"))
        {
            return data::load_checkpoint(&p).expect("load");
        }
    }
    panic!("no checkpoint {name}");
}

fn main() {
    let arg: Vec<String> = std::env::args().collect();
    let what = arg.get(1).map(String::as_str).unwrap_or("list");
    match what {
        "speed" => {
            let n = [64usize, 64, 64];
            let init = data::vortices(n, 0.1, data::flow(0.1), false);
            let t = Instant::now();
            let s = data::run_fp64("vort", n, 0.002, 20, &init);
            let dt = t.elapsed().as_secs_f64();
            println!(
                "fp64 ref: {:.2} s for 20 steps of 64^3 = {:.2} MLUPS; {} patches",
                dt,
                20.0 * 262144.0 / dt / 1e6,
                s.patches()
            );
        }
        "chk" => {
            let s = load(&arg[2]);
            analyze(&s);
            analyze(&s.to_fixed());
            analyze(&s.to_fixed_dithered());
        }
        "syn" => {
            let n = [64usize, 64, 64];
            let steps = 200;
            let cases: Vec<(&str, Box<data::Field>)> = vec![
                ("sound 1e-3", Box::new(data::sound(n, 1e-3, [0.0; 3]))),
                ("sound 1e-6", Box::new(data::sound(n, 1e-6, [0.0; 3]))),
                ("sound 1e-9", Box::new(data::sound(n, 1e-9, [0.0; 3]))),
                (
                    "vortices Ma 0.1",
                    Box::new(data::vortices(n, 0.1, [0.0; 3], false)),
                ),
                (
                    "uniform Ma 0.2 + sound 1e-6",
                    Box::new(data::sound(n, 1e-6, data::flow(0.2))),
                ),
            ];
            for (name, init) in &cases {
                let a = data::run_fp64(name, n, 0.002, steps, init.as_ref());
                analyze(&a);
                let b = data::run_fx62(name, n, 0.002, steps, init.as_ref());
                analyze(&b);
                if arg.get(2).is_some() {
                    analyze(&a.to_fixed());
                    analyze(&a.to_fixed_dithered());
                }
            }
        }
        "dup" => {
            let s = load(&arg[2]);
            let d = Dense::new(&s);
            // Trailing zeros of the fp64 mantissa and absolute position of the lowest set bit.
            let mut tz = [0u64; 65];
            let mut low = std::collections::BTreeMap::<i32, u64>::new();
            let mut all: Vec<u64> = Vec::new();
            for i in 0..d.x.len() {
                if !d.fluid[i] {
                    continue;
                }
                for q in 0..Q {
                    let b = d.raw[i][q];
                    all.push(b);
                    let m = b & ((1u64 << 52) - 1) | (1u64 << 52);
                    let t = m.trailing_zeros() as usize;
                    tz[t] += 1;
                    let e = ((b >> 52) & 0x7ff) as i32 - 1023;
                    *low.entry(e - 52 + t as i32).or_default() += 1;
                }
            }
            let tot = all.len() as f64;
            println!("trailing zeros of the mantissa (share of values):");
            for (t, c) in tz.iter().enumerate() {
                if *c as f64 / tot > 0.002 {
                    println!("  {t:2}: {:.4}", *c as f64 / tot);
                }
            }
            let mean_tz: f64 = tz
                .iter()
                .enumerate()
                .map(|(t, c)| t as f64 * *c as f64)
                .sum::<f64>()
                / tot;
            println!("  mean {mean_tz:.2}");
            println!("absolute exponent of the lowest set bit:");
            for (e, c) in &low {
                if *c as f64 / tot > 0.002 {
                    println!("  2^{e}: {:.4}", *c as f64 / tot);
                }
            }
            all.sort_unstable();
            let mut uniq = 0u64;
            for k in 0..all.len() {
                if k == 0 || all[k] != all[k - 1] {
                    uniq += 1;
                }
            }
            println!(
                "distinct values {uniq} of {} ({:.4})",
                all.len(),
                uniq as f64 / tot
            );
            // Mirror symmetry across each axis.
            for axis in 0..3 {
                let mut same = 0u64;
                let mut n = 0u64;
                let (mut lo, mut hi) = (usize::MAX, 0usize);
                for i in 0..d.x.len() {
                    if d.fluid[i] {
                        let c = [i % d.n[0], (i / d.n[0]) % d.n[1], i / (d.n[0] * d.n[1])][axis];
                        lo = lo.min(c);
                        hi = hi.max(c);
                    }
                }
                for z in 0..d.n[2] {
                    for y in 0..d.n[1] {
                        for x in 0..d.n[0] {
                            let i = d.idx(x, y, z);
                            if !d.fluid[i] {
                                continue;
                            }
                            let mut m = [x, y, z];
                            m[axis] = lo + hi - m[axis];
                            let j = d.idx(m[0], m[1], m[2]);
                            for q in 0..Q {
                                let mut c = C[q];
                                c[axis] = -c[axis];
                                let qm = lbm_core::dir_index(c[0], c[1], c[2]);
                                n += 1;
                                if d.raw[i][q] == d.raw[j][qm] {
                                    same += 1;
                                }
                            }
                        }
                    }
                }
                println!(
                    "mirror across axis {axis}: {:.4} of values equal bit for bit",
                    same as f64 / n as f64
                );
                // Cost of coding the upper half from the mirrored lower half.
                let mut cost = Cost::new(Q);
                let mut agree = [0u64; 65];
                for z in 0..d.n[2] {
                    for y in 0..d.n[1] {
                        for x in 0..d.n[0] {
                            let i = d.idx(x, y, z);
                            if !d.fluid[i] {
                                continue;
                            }
                            let mut m = [x, y, z];
                            m[axis] = lo + hi - m[axis];
                            if m[axis] >= [x, y, z][axis] {
                                continue;
                            }
                            let j = d.idx(m[0], m[1], m[2]);
                            for q in 0..Q {
                                let mut c = C[q];
                                c[axis] = -c[axis];
                                let qm = lbm_core::dir_index(c[0], c[1], c[2]);
                                cost.add(
                                    q,
                                    bitlen(zigzag(
                                        fmap(d.raw[i][q]).wrapping_sub(fmap(d.raw[j][qm])) as i64,
                                    )),
                                );
                                agree[(d.raw[i][q] ^ d.raw[j][qm]).leading_zeros() as usize] += 1;
                            }
                        }
                    }
                }
                let tot: u64 = agree.iter().sum();
                let mean: f64 = agree
                    .iter()
                    .enumerate()
                    .map(|(k, c)| k as f64 * *c as f64)
                    .sum::<f64>()
                    / tot as f64;
                println!(
                    "   upper half predicted from its mirror image: {:.2} bits/value; leading bits in common: mean {:.1} of 64",
                    cost.per_value(),
                    mean
                );
            }
            let mut same = 0u64;
            let mut n = 0u64;
            for z in 1..d.n[2] {
                for y in 0..d.n[1] {
                    for x in 0..d.n[0] {
                        let (i, j) = (d.idx(x, y, z), d.idx(x, y, z - 1));
                        if d.fluid[i] && d.fluid[j] {
                            for q in 0..Q {
                                n += 1;
                                if d.raw[i][q] == d.raw[j][q] {
                                    same += 1;
                                }
                            }
                        }
                    }
                }
            }
            println!(
                "equal to the cell below in z: {:.4}",
                same as f64 / n.max(1) as f64
            );
        }
        "mom" => {
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some())
            } else {
                load(&arg[2])
            };
            moment_potential(&s);
        }
        "line" => {
            let s = load(&arg[2]);
            let d = Dense::new(&s);
            let q: usize = arg[3].parse().unwrap();
            let (y, z) = (d.n[1] / 2 + 1, d.n[2] / 2 + 1);
            for x in 0..d.n[0] {
                let i = d.idx(x, y, z);
                if d.fluid[i] {
                    let v = f64::from_bits(d.raw[i][q]);
                    let (drho, u, _) =
                        lbm_init::reconstruct::moments(&d.raw[i].map(f64::from_bits), &[0.0; 3]);
                    println!(
                        "{x:3} f[{q}] = {v:+.17e}  drho {drho:+.6e} u {:+.6e} {:+.6e} {:+.6e}",
                        u[0], u[1], u[2]
                    );
                }
            }
        }
        "eline" => {
            let s = load(&arg[2]);
            let d = Dense::new(&s);
            let q: usize = arg[3].parse().unwrap();
            let axis: usize = arg[4].parse().unwrap();
            let mut pos = [d.n[0] / 2 + 1, d.n[1] / 2 + 1, d.n[2] / 2 + 1];
            for t in 0..d.n[axis].min(40) {
                pos[axis] = t;
                let i = d.idx(pos[0], pos[1], pos[2]);
                if d.fluid[i] {
                    let df = d.raw[i].map(f64::from_bits);
                    let (drho, u, n) = lbm_init::reconstruct::moments(&df, &[0.0; 3]);
                    let rec = lbm_init::reconstruct::populations(drho, &u, &n, &[0.0; 3]);
                    let equ = lbm_init::reconstruct::equilibrium(drho, &u);
                    println!(
                        "{t:3} f {:+.6e} f-feq {:+.6e} f-frec {:+.6e} | nxx {:+.4e} nxy {:+.4e}",
                        df[q],
                        df[q] - equ[q],
                        df[q] - rec[q],
                        n[0],
                        n[3]
                    );
                }
            }
        }
        "order" => {
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some())
            } else {
                load(&arg[2])
            };
            order_scan(&s);
            if s.kind == Kind::Fp64 {
                order_scan(&s.to_fixed_dithered());
            }
        }
        "cross" => {
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some())
            } else {
                load(&arg[2])
            };
            cross_scan(&s);
            if s.kind == Kind::Fp64 {
                cross_scan(&s.to_fixed_dithered());
            }
        }
        "interp" => {
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some())
            } else {
                load(&arg[2])
            };
            let block: usize = arg
                .iter()
                .find_map(|a| a.strip_prefix("block="))
                .map(|v| v.parse().unwrap())
                .unwrap_or(0);
            interp_scan(&s, block);
            if s.kind == Kind::Fp64 {
                interp_scan(&s.to_fixed_dithered(), block);
            }
        }
        "noise" => {
            let nu: f64 = arg
                .iter()
                .find_map(|a| a.strip_prefix("nu="))
                .map(|v| v.parse().unwrap())
                .unwrap_or(0.002);
            let bulk: f64 = arg
                .iter()
                .find_map(|a| a.strip_prefix("bulk="))
                .map(|v| v.parse().unwrap())
                .unwrap_or(0.625);
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some_and(|a| a == "fx"))
            } else {
                load(&arg[2])
            };
            noise_scan(&s, nu, bulk);
        }
        "drift" => {
            let n: usize = arg[3].parse().unwrap();
            let steps: usize = arg[4].parse().unwrap();
            let dims = [n; 3];
            let init: Box<data::Field> = match arg[2].as_str() {
                "sound3" => Box::new(data::sound(dims, 1e-3, [0.0; 3])),
                "sound6" => Box::new(data::sound(dims, 1e-6, [0.0; 3])),
                "sound9" => Box::new(data::sound(dims, 1e-9, [0.0; 3])),
                "vort" => Box::new(data::vortices(dims, 0.1, [0.0; 3], false)),
                "uni" => Box::new(data::sound(dims, 1e-6, data::flow(0.2))),
                _ => panic!("unknown"),
            };
            drift_scan(&arg[2], n, steps, init.as_ref());
        }
        "hsplit" => {
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some_and(|a| a == "fx"))
            } else {
                load(&arg[2])
            };
            hsplit_scan(&s);
            if s.kind == Kind::Fp64 {
                hsplit_scan(&s.to_fixed_dithered());
            }
        }
        "ls" => {
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some_and(|a| a == "fx"))
            } else {
                load(&arg[2])
            };
            let r: i64 = arg
                .iter()
                .find_map(|a| a.strip_prefix("r="))
                .map(|v| v.parse().unwrap())
                .unwrap_or(2);
            let cross_feat = arg.iter().any(|a| a == "cross");
            for weighted in [false, true] {
                ls_scan(&s, r, weighted, cross_feat);
                if s.kind == Kind::Fp64 {
                    ls_scan(&s.to_fixed_dithered(), r, weighted, cross_feat);
                }
            }
        }
        "bench" => {
            let s = if arg[2] == "syn" {
                syn_state(&arg[3], arg.get(4).is_some_and(|a| a == "fx"))
            } else {
                load(&arg[2])
            };
            let block: usize = arg
                .iter()
                .find_map(|a| a.strip_prefix("block="))
                .map(|v| v.parse().unwrap())
                .unwrap_or(512);
            let fluid = arg.iter().any(|a| a == "fluid");
            let fixed = arg.iter().any(|a| a == "tofix");
            let s = if fixed { s.to_fixed_dithered() } else { s };
            let s = if fluid { s.fluid_patches() } else { s };
            bench(&s, block);
        }
        _ => eprintln!("unknown"),
    }
}
