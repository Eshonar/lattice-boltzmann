//! The body force of the kernels (`docs/spec/force.md` sections 2.1, 2.4 and 5): the force of
//! a cell is `a(x, u) = a0 + g (x - x0) + m u` (lattice units of the level, `x` the cell centre
//! in level-0 cells). A [`ForceStep`] holds the force of a step, that of the level's previous
//! step, and the matrices of the two half steps; the kernels apply it with the maps of
//! `lbm/force.h`, of which this module holds the Rust copy, operation for operation:
//!
//! * `kick(w)`: `u = P (Q w + (c_prev + c_now) / 2)`, the collision velocity;
//! * `pend(w)`: `V = Q w + c_prev / 2`, the velocity at time n;
//! * `unpend(V)`: `w = Q^-1 (V - c_prev / 2)`;
//! * `unkick(u)`: `w = Q^-1 (P^-1 u - (c_prev + c_now) / 2)`;
//!
//! with `c = field(x) = a0 + g (x - x0)`, `P = (I - m_now / 2)^-1`, `Q = I + m_prev / 2`.

//!
//! This module lives in `lbm-core` so that the kernels (`lbm_kernels::force`, which re-exports
//! it with the C ABI), the Rust references (`lbm-ref`, `lbm-comp`, the boundary references) and
//! the wall references (`lbm-wall`) share one copy.

/// `lbm_force` (`lbm_force.h`): `a(x, u) = a0 + g (x - x0) + m u` (`docs/spec/force.md` 2.4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LbmForce {
    pub a0: [f64; 3],
    pub g: [[f64; 3]; 3],
    pub x0: [f64; 3],
    pub m: [[f64; 3]; 3],
}

/// `lbm_force_step` (`lbm_force.h`): see the module documentation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LbmForceStep {
    pub now: LbmForce,
    pub prev: LbmForce,
    pub p: [[f64; 3]; 3],
    pub p_inv: [[f64; 3]; 3],
    pub q: [[f64; 3]; 3],
    pub q_inv: [[f64; 3]; 3],
    pub cell: f64,
    pub kind: i32,
    pub reserved: i32,
}

/// `lbm_force_kind`: `now.g` or `prev.g` nonzero, the cell position is read.
pub const LBM_FORCE_FIELD: i32 = 1;
/// `now.m` nonzero: `P`, `P^-1` are applied.
pub const LBM_FORCE_SPIN: i32 = 2;
/// `prev.m` nonzero: `Q`, `Q^-1` are applied.
pub const LBM_FORCE_SPIN_PREV: i32 = 4;

/// Why a [`ForceStep`] could not be made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForceError(pub String);

impl std::fmt::Display for ForceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ForceError {}

impl ForceError {
    fn invalid(message: impl Into<String>) -> Self {
        ForceError(message.into())
    }
}

/// The force of one step at one level (`lbm_force`).
pub type Force = LbmForce;
/// The forces of a step and of the level's previous step with the matrices of the half steps
/// (`lbm_force_step`).
pub type ForceStep = LbmForceStep;

type M3 = [[f64; 3]; 3];

const ZERO3: M3 = [[0.0; 3]; 3];
const IDENTITY: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn nonzero(m: &M3) -> bool {
    m.iter().flatten().any(|&v| v != 0.0)
}

/// `[omega x]`: the matrix of `v -> omega x v`.
fn cross_matrix(o: [f64; 3]) -> M3 {
    [[0.0, -o[2], o[1]], [o[2], 0.0, -o[0]], [-o[1], o[0], 0.0]]
}

/// The inverse by the adjugate and the determinant, in a fixed order; `None` if singular or not
/// finite.
pub fn inverse(a: &M3) -> Option<M3> {
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let c10 = a[0][2] * a[2][1] - a[0][1] * a[2][2];
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = a[0][1] * a[2][0] - a[0][0] * a[2][1];
    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = a[0][2] * a[1][0] - a[0][0] * a[1][2];
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let det = (a[0][0] * c00 + a[0][1] * c01) + a[0][2] * c02;
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let inv = [
        [c00 / det, c10 / det, c20 / det],
        [c01 / det, c11 / det, c21 / det],
        [c02 / det, c12 / det, c22 / det],
    ];
    inv.iter().flatten().all(|v| v.is_finite()).then_some(inv)
}

impl LbmForce {
    /// No force.
    pub const NONE: LbmForce = LbmForce {
        a0: [0.0; 3],
        g: ZERO3,
        x0: [0.0; 3],
        m: ZERO3,
    };

    /// A uniform acceleration (a ramp, gravity).
    pub fn uniform(a: [f64; 3]) -> Self {
        LbmForce { a0: a, ..LbmForce::NONE }
    }

    /// The forces of a frame (`force.md` 5.1) in the lattice units of level 0: `accel` the
    /// acceleration the frame's own linear acceleration gives (`-dA/dt`), `omega` the rotation
    /// per step (the mid-step value, 5.4), `omega_dot` its change over the step, `x0` the axis
    /// point in level-0 cells. `g = -[omega_dot x] - [omega x]^2`, `m = -2 [omega x]`.
    pub fn frame(accel: [f64; 3], omega: [f64; 3], omega_dot: [f64; 3], x0: [f64; 3]) -> Self {
        let k = cross_matrix(omega);
        let kd = cross_matrix(omega_dot);
        let mut g = ZERO3;
        let mut m = ZERO3;
        for a in 0..3 {
            for b in 0..3 {
                // [omega x]^2 = omega omega^T - |omega|^2 I
                let k2 = (k[a][0] * k[0][b] + k[a][1] * k[1][b]) + k[a][2] * k[2][b];
                g[a][b] = -kd[a][b] - k2;
                m[a][b] = -2.0 * k[a][b];
            }
        }
        LbmForce { a0: accel, g, x0, m }
    }

    /// The same force in the lattice units of level `l` (`force.md` 5.2): `a0`, `g` and `m`
    /// times `2^-l` (exact); `x0` stays in level-0 cells.
    pub fn at_level(&self, l: usize) -> Self {
        let s = 1.0 / (1u64 << l) as f64;
        LbmForce {
            a0: self.a0.map(|v| v * s),
            g: self.g.map(|r| r.map(|v| v * s)),
            x0: self.x0,
            m: self.m.map(|r| r.map(|v| v * s)),
        }
    }

    /// Whether the force depends on the position.
    pub fn has_field(&self) -> bool {
        nonzero(&self.g)
    }

    /// Whether the force depends on the velocity.
    pub fn has_spin(&self) -> bool {
        nonzero(&self.m)
    }

    fn finite(&self) -> bool {
        self.a0.iter().chain(self.x0.iter()).all(|v| v.is_finite())
            && self.g.iter().flatten().chain(self.m.iter().flatten()).all(|v| v.is_finite())
    }

    /// `field(x) = a0 + g (x - x0)` of `lbm/force.h`; with `pos` false only `a0`.
    pub fn field(&self, pos: bool, x: [f64; 3]) -> [f64; 3] {
        if !pos {
            return self.a0;
        }
        let d = [x[0] - self.x0[0], x[1] - self.x0[1], x[2] - self.x0[2]];
        let g = &self.g;
        [0, 1, 2].map(|a| self.a0[a] + ((g[a][0] * d[0] + g[a][1] * d[1]) + g[a][2] * d[2]))
    }
}

fn mat(m: &M3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|a| (m[a][0] * v[0] + m[a][1] * v[1]) + m[a][2] * v[2])
}

/// `fx_mul` of `lbm/fx64.h`: `(a b + 2^(n-1)) >> n`, the low 64 bits.
fn fx_mul(a: i64, b: i64, n: u32) -> i64 {
    (((a as i128) * (b as i128) + (1i128 << (n - 1))) >> n) as i64
}

/// `fx_from_f64` of `lbm/fx64.h`: nearest, ties to even.
pub fn fx_from_f64(v: f64, bits: u32) -> i64 {
    (v * (1u64 << bits) as f64).round_ties_even() as i64
}

/// `half` of `fixedpoint.md` 2: nearest, ties to even.
pub fn half(v: i64) -> i64 {
    let q = v >> 1;
    q + (v & q & 1)
}

/// `half2(x, y) = half(x + y)` without forming the sum (`force.md` 2.4).
pub fn half2(x: i64, y: i64) -> i64 {
    let s = (x >> 1) + (y >> 1);
    let r = (x & 1) + (y & 1);
    s + (r >> 1) + ((r & 1) & s)
}

fn mat_fix(m: &[[i64; 3]; 3], v: [i64; 3], bits: u32) -> [i64; 3] {
    [0, 1, 2].map(|a| {
        fx_mul(v[0], m[a][0], bits)
            .wrapping_add(fx_mul(v[1], m[a][1], bits))
            .wrapping_add(fx_mul(v[2], m[a][2], bits))
    })
}

fn fix_mat(m: &M3, bits: u32) -> [[i64; 3]; 3] {
    m.map(|r| r.map(|v| fx_from_f64(v, bits)))
}

impl LbmForceStep {
    /// No force (zero-filled).
    pub const NONE: LbmForceStep = LbmForceStep {
        now: LbmForce::NONE,
        prev: LbmForce::NONE,
        p: ZERO3,
        p_inv: ZERO3,
        q: ZERO3,
        q_inv: ZERO3,
        cell: 0.0,
        kind: 0,
        reserved: 0,
    };

    /// The step of level `level` with the force `now` after `prev` (both in the units of that
    /// level, [`LbmForce::at_level`]): the matrices `P = (I - m_now / 2)^-1`, `P^-1`,
    /// `Q = I + m_prev / 2`, `Q^-1`, the cell width `2^-level` and the kind.
    pub fn new(now: &Force, prev: &Force, level: usize) -> Result<Self, ForceError> {
        if level > 62 {
            return Err(ForceError::invalid(format!("ForceStep: level {level} above 62")));
        }
        if !now.finite() || !prev.finite() {
            return Err(ForceError::invalid("ForceStep: a force coefficient is not finite"));
        }
        let mut p_inv = IDENTITY;
        let mut q = IDENTITY;
        for a in 0..3 {
            for b in 0..3 {
                p_inv[a][b] = IDENTITY[a][b] - now.m[a][b] * 0.5;
                q[a][b] = IDENTITY[a][b] + prev.m[a][b] * 0.5;
            }
        }
        let p = inverse(&p_inv)
            .ok_or_else(|| ForceError::invalid("ForceStep: I - m / 2 has no inverse"))?;
        let q_inv = inverse(&q)
            .ok_or_else(|| ForceError::invalid("ForceStep: I + m_prev / 2 has no inverse"))?;
        let mut kind = 0;
        if now.has_field() || prev.has_field() {
            kind |= LBM_FORCE_FIELD;
        }
        if now.has_spin() {
            kind |= LBM_FORCE_SPIN;
        }
        if prev.has_spin() {
            kind |= LBM_FORCE_SPIN_PREV;
        }
        Ok(LbmForceStep {
            now: *now,
            prev: *prev,
            p,
            p_inv,
            q,
            q_inv,
            cell: 1.0 / (1u64 << level) as f64,
            kind,
            reserved: 0,
        })
    }

    /// A uniform force `now` after `prev` at level 0 (the ramp of `compressible.md` 19).
    pub fn uniform(now: [f64; 3], prev: [f64; 3]) -> Self {
        // cannot fail: no matrix, finite or not is checked by the kernels' parameter checks
        Self::new(&Force::uniform(now), &Force::uniform(prev), 0).unwrap_or(LbmForceStep {
            now: Force::uniform(now),
            prev: Force::uniform(prev),
            ..LbmForceStep::NONE
        })
    }

    /// The level the step was made for (`None` for the zero-filled [`LbmForceStep::NONE`]).
    pub fn level(&self) -> Option<usize> {
        (self.cell > 0.0).then(|| (1.0 / self.cell).log2().round() as usize)
    }

    /// This level-0 step (or [`LbmForceStep::NONE`]) at level `l`: both forces scaled by
    /// `2^-l` and the matrices made anew (`force.md` 5.2).
    pub fn at_level(&self, l: usize) -> Result<Self, ForceError> {
        if self.cell != 0.0 && self.cell != 1.0 {
            return Err(ForceError::invalid(
                "ForceStep::at_level: the step is not one of level 0",
            ));
        }
        Self::new(&self.now.at_level(l), &self.prev.at_level(l), l)
    }

    /// The step after this one at the same level: `prev` becomes this step's `now`.
    pub fn then(&self, now: &Force) -> Result<Self, ForceError> {
        Self::new(now, &self.now, self.level().unwrap_or(0))
    }

    pub fn has(&self, bit: i32) -> bool {
        self.kind & bit != 0
    }

    /// The centre of cell `c` (`x + 4 y + 16 z`) of the patch with origin `o` (patch
    /// coordinates at the level), in level-0 cells.
    pub fn centre(&self, o: [i32; 3], c: u32) -> [f64; 3] {
        let i = [(c & 3) as i32, ((c >> 2) & 3) as i32, (c >> 4) as i32];
        [0, 1, 2].map(|a| ((o[a] * 4 + i[a]) as f64 + 0.5) * self.cell)
    }

    /// `(c_prev, c_now)` of the cell at `x` (not read without [`LBM_FORCE_FIELD`]).
    pub fn fields(&self, x: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        let pos = self.has(LBM_FORCE_FIELD);
        (self.prev.field(pos, x), self.now.field(pos, x))
    }

    pub fn kick(&self, cp: [f64; 3], cn: [f64; 3], w: [f64; 3]) -> [f64; 3] {
        let mut y = w;
        if self.has(LBM_FORCE_SPIN_PREV) {
            y = mat(&self.q, y);
        }
        for a in 0..3 {
            y[a] += (cp[a] + cn[a]) * 0.5;
        }
        if self.has(LBM_FORCE_SPIN) {
            y = mat(&self.p, y);
        }
        y
    }

    pub fn pend(&self, cp: [f64; 3], w: [f64; 3]) -> [f64; 3] {
        let y = if self.has(LBM_FORCE_SPIN_PREV) { mat(&self.q, w) } else { w };
        [0, 1, 2].map(|a| y[a] + cp[a] * 0.5)
    }

    pub fn unpend(&self, cp: [f64; 3], v: [f64; 3]) -> [f64; 3] {
        let y = [0, 1, 2].map(|a| v[a] - cp[a] * 0.5);
        if self.has(LBM_FORCE_SPIN_PREV) { mat(&self.q_inv, y) } else { y }
    }

    pub fn unkick(&self, cp: [f64; 3], cn: [f64; 3], u: [f64; 3]) -> [f64; 3] {
        let mut y = if self.has(LBM_FORCE_SPIN) { mat(&self.p_inv, u) } else { u };
        for a in 0..3 {
            y[a] -= (cp[a] + cn[a]) * 0.5;
        }
        if self.has(LBM_FORCE_SPIN_PREV) { mat(&self.q_inv, y) } else { y }
    }

    /// The integer maps (`kick_fix`, `pend_fix`, `unpend_fix`, `unkick_fix` of `lbm/force.h`)
    /// with the matrices in `bits` fractional bits; `cp`, `cn` already in the velocity format.
    pub fn kick_fix(&self, bits: u32, cp: [i64; 3], cn: [i64; 3], w: [i64; 3]) -> [i64; 3] {
        let mut y = w;
        if self.has(LBM_FORCE_SPIN_PREV) {
            y = mat_fix(&fix_mat(&self.q, bits), y, bits);
        }
        for a in 0..3 {
            y[a] = y[a].wrapping_add(half2(cp[a], cn[a]));
        }
        if self.has(LBM_FORCE_SPIN) {
            y = mat_fix(&fix_mat(&self.p, bits), y, bits);
        }
        y
    }

    pub fn pend_fix(&self, bits: u32, cp: [i64; 3], w: [i64; 3]) -> [i64; 3] {
        let y = if self.has(LBM_FORCE_SPIN_PREV) {
            mat_fix(&fix_mat(&self.q, bits), w, bits)
        } else {
            w
        };
        [0, 1, 2].map(|a| y[a].wrapping_add(half(cp[a])))
    }

    pub fn unpend_fix(&self, bits: u32, cp: [i64; 3], v: [i64; 3]) -> [i64; 3] {
        let y = [0, 1, 2].map(|a| v[a].wrapping_sub(half(cp[a])));
        if self.has(LBM_FORCE_SPIN_PREV) {
            mat_fix(&fix_mat(&self.q_inv, bits), y, bits)
        } else {
            y
        }
    }

    pub fn unkick_fix(&self, bits: u32, cp: [i64; 3], cn: [i64; 3], u: [i64; 3]) -> [i64; 3] {
        let mut y = if self.has(LBM_FORCE_SPIN) {
            mat_fix(&fix_mat(&self.p_inv, bits), u, bits)
        } else {
            u
        };
        for a in 0..3 {
            y[a] = y[a].wrapping_sub(half2(cp[a], cn[a]));
        }
        if self.has(LBM_FORCE_SPIN_PREV) {
            mat_fix(&fix_mat(&self.q_inv, bits), y, bits)
        } else {
            y
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half2_is_half_of_the_sum() {
        for x in -9i64..=9 {
            for y in -9i64..=9 {
                assert_eq!(half2(x, y), half(x + y), "{x} {y}");
            }
        }
        let big = i64::MAX - 3;
        assert_eq!(half2(big, big), big);
        assert_eq!(half2(0, 7), half(7));
    }

    #[test]
    fn inverse_of_a_rotation_generator() {
        // (I + [o x])^-1 = (I - [o x] + o o^T) / (1 + |o|^2)
        let o = [0.01, -0.02, 0.03];
        let k = cross_matrix(o);
        let a = [0, 1, 2].map(|i| [0, 1, 2].map(|j| IDENTITY[i][j] + k[i][j]));
        let inv = inverse(&a).unwrap();
        let n2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
        for i in 0..3 {
            for j in 0..3 {
                let want = (IDENTITY[i][j] - k[i][j] + o[i] * o[j]) / (1.0 + n2);
                assert!((inv[i][j] - want).abs() < 1e-15, "{i} {j}");
            }
        }
    }

    #[test]
    fn uniform_kick_is_the_mean_of_the_two_forces() {
        let s = LbmForceStep::uniform([1e-3, -2e-4, 0.0], [3e-4, 0.0, 5e-5]);
        assert_eq!(s.kind, 0);
        let w = [0.1, -0.05, 0.02];
        let (cp, cn) = s.fields([0.0; 3]);
        let u = s.kick(cp, cn, w);
        for a in 0..3 {
            assert_eq!(u[a].to_bits(), (w[a] + (s.prev.a0[a] + s.now.a0[a]) * 0.5).to_bits());
        }
    }

    #[test]
    fn coriolis_alone_keeps_the_speed() {
        let f = Force::frame([0.0; 3], [0.0, 0.0, 1e-3], [0.0; 3], [0.0; 3]);
        let f = Force { g: ZERO3, ..f };
        let s = LbmForceStep::new(&f, &f, 0).unwrap();
        let w = [0.1, 0.07, -0.02];
        let (cp, cn) = s.fields([0.0; 3]);
        let u = s.kick(cp, cn, w);
        let n = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        assert!((n(u) - n(w)).abs() < 1e-16, "{} {}", n(u), n(w));
        let back = s.unkick(cp, cn, u);
        for a in 0..3 {
            assert!((back[a] - w[a]).abs() < 1e-16);
        }
    }
}
