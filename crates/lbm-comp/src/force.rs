//! The body force in the compressible reference (`docs/spec/force.md`): the maps of
//! [`lbm_core::force`] at one cell, in the operation order of `lbm/comp.h`.
//!
//! The stored distribution of a cell carries the stored velocity `w = j / rho`, the one the
//! total energy pairs with (`E = rho e + rho |w|^2 / 2`, force.md 2.3). The collision runs
//! about `u = kick(w)`, the velocity of M; the physical velocity at the start of the step is
//! `V = pend(w)`. Without a force all three are `w` (the kick adds `0`, which keeps the bits
//! of the former `j / rho + 0 / 2`).

pub use lbm_core::force::{
    Force, ForceStep, LBM_FORCE_FIELD, LBM_FORCE_SPIN, LBM_FORCE_SPIN_PREV, LbmForce, LbmForceStep,
};

use crate::thermo::{ENERGY_NONE, energy_to_fix_checked, kinetic_energy};

/// `comp::forced`: the step carries a force (a kind bit, or a nonzero `a0` now or before).
pub fn forced(s: &ForceStep) -> bool {
    s.kind != 0 || s.now.a0.iter().chain(s.prev.a0.iter()).any(|&v| v != 0.0)
}

/// `comp::owes`: the stored distributions carry half a step of the previous force, so
/// `pend(w) != w` somewhere.
pub fn owes(s: &ForceStep) -> bool {
    s.kind & (LBM_FORCE_FIELD | LBM_FORCE_SPIN_PREV) != 0 || s.prev.a0.iter().any(|&v| v != 0.0)
}

/// `u = kick(w)` of the cell at `x` (level-0 cells, read only with [`LBM_FORCE_FIELD`]).
pub fn kick_velocity(s: &ForceStep, x: [f64; 3], w: [f64; 3]) -> [f64; 3] {
    let (cp, cn) = s.fields(x);
    s.kick(cp, cn, w)
}

/// `w = unkick(u)`: the stored velocity of a cell whose collision velocity is `u`.
pub fn stored_velocity(s: &ForceStep, x: [f64; 3], u: [f64; 3]) -> [f64; 3] {
    let (cp, cn) = s.fields(x);
    s.unkick(cp, cn, u)
}

/// `V = pend(w)`: the velocity at the start of the step.
pub fn pend_velocity(s: &ForceStep, x: [f64; 3], w: [f64; 3]) -> [f64; 3] {
    let (cp, _) = s.fields(x);
    s.pend(cp, w)
}

/// `w = unpend(V)`.
pub fn unpend_velocity(s: &ForceStep, x: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let (cp, _) = s.fields(x);
    s.unpend(cp, v)
}

/// `comp::work_of`: the work of the force on a cell, `KE(rho, u) - KE(rho, w)`, and the same
/// in the units of `E` ([`ENERGY_NONE`] when not representable).
pub fn work_of(rho: f64, w: &[f64; 3], u: &[f64; 3]) -> (f64, i64) {
    let work = kinetic_energy(rho, u) - kinetic_energy(rho, w);
    (work, energy_to_fix_checked(work).unwrap_or(ENERGY_NONE))
}

/// `comp::add_work`: `E + W_e`; a cell without `E` stays without, a work that could not be
/// represented takes `E` away.
pub fn add_work(e: i64, work_e: i64) -> i64 {
    if e == ENERGY_NONE {
        e
    } else if work_e == ENERGY_NONE {
        ENERGY_NONE
    } else {
        e.wrapping_add(work_e)
    }
}

/// The centre of a cell `c` of a box at level `l = force.level()` in level-0 cells, in the
/// frame of the patch tree (decision F-D2): `x = (c + pad0 + 1/2) h` with `pad0 = 4` on an
/// open axis and 0 on a periodic one, `h` the level's cell width. The same bits as
/// `force::centre` of a patch whose origin is `(c + pad0) / 4`.
pub fn box_centre(s: &ForceStep, c: [usize; 3], open: [bool; 3]) -> [f64; 3] {
    [0, 1, 2].map(|a| {
        let n = c[a] as i64 + if open[a] { 4 } else { 0 };
        (n as f64 + 0.5) * s.cell
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_centre_is_the_patch_centre() {
        let s = ForceStep::new(&Force::uniform([1e-4, 0.0, 0.0]), &Force::NONE, 1).unwrap();
        for (c, open) in [([0usize, 5, 9], [true, false, true]), ([7, 0, 3], [false, true, false])] {
            let x = box_centre(&s, c, open);
            let n = [0, 1, 2].map(|a| c[a] as i32 + if open[a] { 4 } else { 0 });
            let o = n.map(|v| v.div_euclid(4));
            let i = n.map(|v| v.rem_euclid(4) as u32);
            let want = s.centre(o, i[0] + 4 * i[1] + 16 * i[2]);
            for a in 0..3 {
                assert_eq!(x[a].to_bits(), want[a].to_bits());
            }
        }
    }

    #[test]
    fn no_force_keeps_w() {
        let s = ForceStep::NONE;
        assert!(!forced(&s) && !owes(&s));
        let w = [0.1, -0.0, 3e-17];
        let u = kick_velocity(&s, [0.0; 3], w);
        assert_eq!(u.map(f64::to_bits), [0.1, 0.0, 3e-17].map(f64::to_bits));
    }
}
