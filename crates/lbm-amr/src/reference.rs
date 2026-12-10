//! Fine-to-coarse operators written in Rust, for experiments and as references for the
//! kernels: [`restrict_average`] is the operator of `coupling.md` section 4 as the kernels
//! compute it (to rounding), [`restrict_curved`] the same with a correction of the average
//! for the curvature of the fine field. Plug either in with
//! [`MultiLevel::set_restriction`](crate::MultiLevel::set_restriction).

use lbm_core::{FLAG_FLUID, PATCH_CELLS};
use lbm_kernels::coupling::rebuild_cell_about;

use crate::{Level, Result, forced};

/// Density deviation and velocity of the fine cell at `ijk` (fine cells from the origin of
/// fine patch `p`, -4 ..= 7 per axis), if it is fluid and holds the solution of this time:
/// a cell of a real or covered patch. Ghost patches are spoilt after the two fine steps.
fn fine_at(fine: &Level, p: usize, ijk: [i32; 3]) -> Option<[f64; 4]> {
    let mut slot = 0usize;
    let mut cell = 0usize;
    for a in 0..3 {
        let d = ijk[a].div_euclid(4);
        if !(-1..=1).contains(&d) {
            return None;
        }
        slot += (d + 1) as usize * [1, 3, 9][a];
        cell += ijk[a].rem_euclid(4) as usize * [1, 4, 16][a];
    }
    let q = fine.host.nbr()[p * 27 + slot];
    if q < 0 {
        return None;
    }
    let q = q as usize;
    if !(fine.real.contains(&q) || fine.covered.contains(&q)) {
        return None;
    }
    if fine.host.flags()[q * PATCH_CELLS + cell] != FLAG_FLUID {
        return None;
    }
    Some(fine.macro_now(q, cell))
}

/// The operator of `coupling.md` section 4, as the kernels compute it.
pub fn restrict_average(fine: &Level, coarse: &mut Level) -> Result<()> {
    restrict_with(fine, coarse, false)
}

/// [`restrict_average`] with the average corrected for curvature: the mean of the eight
/// fine cells is the value at the coarse centre plus `(1/8) sum_a d2f/dx_a^2` (fine
/// units), so each axis takes off an eighth of its second difference along the four lines
/// of the block, from the fine cells on both sides of the block where they hold the
/// solution (`(f[-1] - f[0] - f[1] + f[2]) / 2`) or on one side (`f[0] - 2 f[1] + f[2]`).
pub fn restrict_curved(fine: &Level, coarse: &mut Level) -> Result<()> {
    restrict_with(fine, coarse, true)
}

fn restrict_with(fine: &Level, coarse: &mut Level, curved: bool) -> Result<()> {
    let n = coarse.covered_links.len();
    let first = coarse.covered_links.first as usize;
    for i in 0..n {
        let pc = first + i;
        for c in 0..PATCH_CELLS {
            if coarse.host.flags()[pc * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            let cc = [c & 3, (c >> 2) & 3, c >> 4];
            let oct = (cc[0] >> 1) + 2 * (cc[1] >> 1) + 4 * (cc[2] >> 1);
            let child = coarse.covered_links.children[8 * i + oct];
            if child < 0 {
                continue;
            }
            let child = child as usize;
            let base = cc.map(|v| 2 * (v & 1) as i32);
            let at = |k: usize| {
                [
                    base[0] + (k & 1) as i32,
                    base[1] + ((k >> 1) & 1) as i32,
                    base[2] + (k >> 2) as i32,
                ]
            };
            // the children's u (macro_now) and, with a force, V = pend(w) at their centres
            // (docs/spec/force.md 3, 5.3)
            let on = forced(&fine.params.force) || forced(&coarse.params.force);
            let block: Vec<Option<([f64; 4], [f64; 3])>> = (0..8)
                .map(|k| {
                    let ijk = at(k);
                    let cell = (ijk[0] + 4 * ijk[1] + 16 * ijk[2]) as usize;
                    (fine.host.flags()[child * PATCH_CELLS + cell] == FLAG_FLUID).then(|| {
                        let m = fine.macro_now(child, cell);
                        let v = if on {
                            fine.velocity_now(child, cell)
                        } else {
                            [m[1], m[2], m[3]]
                        };
                        (m, v)
                    })
                })
                .collect();
            let n_fluid = block.iter().flatten().count();
            if n_fluid == 0 {
                continue;
            }
            let (mut sum_drho, mut sum_rho, mut mom) = (0.0, 0.0, [0.0f64; 3]);
            for (m, v) in block.iter().flatten() {
                let rho = 1.0 + m[0];
                sum_drho += m[0];
                sum_rho += rho;
                for a in 0..3 {
                    mom[a] += rho * v[a];
                }
            }
            // drho and the mean V (the mean u without a force)
            let mut q = [
                sum_drho / n_fluid as f64,
                mom[0] / sum_rho,
                mom[1] / sum_rho,
                mom[2] / sum_rho,
            ];
            let mut grad = [[0.0f64; 3]; 3];
            let mut grho = [0.0f64; 3];
            if n_fluid == 8 {
                let v: Vec<[f64; 4]> = block.iter().map(|m| m.unwrap().0).collect();
                for a in 0..3 {
                    let (mut lo, mut hi) = ([0.0f64; 4], [0.0f64; 4]);
                    for (k, m) in v.iter().enumerate() {
                        let side = if (k >> a) & 1 == 1 { &mut hi } else { &mut lo };
                        for x in 0..4 {
                            side[x] += m[x];
                        }
                    }
                    grho[a] = 0.5 * (hi[0] - lo[0]);
                    for b in 0..3 {
                        grad[a][b] = 0.5 * (hi[1 + b] - lo[1 + b]);
                    }
                }
                if curved {
                    for a in 0..3 {
                        // the four lines of the block along a: k with bit a clear is the low cell
                        let mut d2 = [0.0f64; 4];
                        let mut lines = 0;
                        for k in (0..8).filter(|k| (k >> a) & 1 == 0) {
                            let (b0, b1) = (v[k], v[k | (1 << a)]);
                            let mut below = at(k);
                            below[a] -= 1;
                            let mut above = at(k | (1 << a));
                            above[a] += 1;
                            let (f_lo, f_hi) =
                                (fine_at(fine, child, below), fine_at(fine, child, above));
                            let line: Option<[f64; 4]> = match (f_lo, f_hi) {
                                (Some(l), Some(h)) => Some(std::array::from_fn(|x| {
                                    0.5 * (l[x] - b0[x] - b1[x] + h[x])
                                })),
                                (None, Some(h)) => {
                                    Some(std::array::from_fn(|x| b0[x] - 2.0 * b1[x] + h[x]))
                                }
                                (Some(l), None) => {
                                    Some(std::array::from_fn(|x| l[x] - 2.0 * b0[x] + b1[x]))
                                }
                                (None, None) => None,
                            };
                            if let Some(line) = line {
                                for x in 0..4 {
                                    d2[x] += line[x];
                                }
                                lines += 1;
                            }
                        }
                        if lines > 0 {
                            for x in 0..4 {
                                q[x] -= d2[x] / lines as f64 / 8.0;
                            }
                        }
                    }
                }
            }
            // ==================== level coupling keeps V: begin (force.md 3, 5.3)
            // written as w = unpend_c(V), u = kick_c(w) at the coarse centre; no force: w = u
            let vbar = [q[1], q[2], q[3]];
            let (w, u) = if on {
                let f = &coarse.params.force;
                let (cp, cn) = f.fields(coarse.centre(pc, c));
                let w = f.unpend(cp, vbar);
                (w, f.kick(cp, cn, w))
            } else {
                (vbar, vbar)
            };
            // ==================== level coupling keeps V: end
            let df = rebuild_cell_about(&coarse.params, q[0], u, w, &grad, grho)?;
            coarse.host.set_cell_df(pc, c, &df);
        }
    }
    Ok(())
}
