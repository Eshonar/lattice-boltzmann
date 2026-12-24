//! The k-omega SST model in the reference stepper (`docs/spec/turbulence.md` 14.4 to 14.6): what
//! every node holds, the step of the nodes that carry `k` and `omega`, and the values the nodes
//! of the wall function and the boundary nodes are given. The model's functions of one node are
//! [`crate::sst`].
//!
//! The eddy viscosity of a step is `a1 k / max(a1 omega, S F2)` with `S F2` of the step before
//! (spec T-D11): the collision, the diffusion of the two values and the conduction all read that
//! one value of the node, which the kernels write with the macroscopic values.

use super::{Face, Nbr, SA_CUBIC, SA_GHOST, SA_QUADRATIC, SA_WALL, WallRule, WallSim, for_each_node};
use crate::sst::{self, Ambient, Around, Node, Stepped};

/// Menter's k-omega SST model (`docs/spec/turbulence.md` 14). The nodes that see a wall hold
/// the values of the log layer of their wall function, or what the wall columns give them, and
/// keep the eddy viscosity of the wall law in the collision; the others carry `k` and `omega`
/// with [`crate::sst::step`].
pub struct MenterSst {
    /// Wall distance at a position (lattice coordinates), for the nodes without a wall
    /// function. Infinity where there is no wall.
    pub distance: Box<dyn Fn([f64; 3]) -> f64 + Send + Sync>,
    /// `k` and `omega` of the start, of far-field faces and of the sustaining terms.
    pub ambient: Ambient,
    /// DDES (spec 14.7): the strength `C` of the shielding
    /// `f_d = 1 - tanh((C beta r_d)^3)`, `beta` from the angle between the velocity and the
    /// wall ([`crate::sa::flow_alignment`]; walls at rest), which sets the length in the
    /// destruction of `k` ([`crate::sst::destruction`]). The nodes at the wall (cut cells,
    /// those that collect particles from it and the nodes that share a cell) have no
    /// shielding function: the model as it is. The kernels have
    /// [`crate::sst::C_SHIELD_ALIGNED`]. `None`: the model everywhere (RANS).
    pub shield: Option<f64>,
}

impl WallSim {
    /// Sets the k-omega SST model and starts `k` and `omega` at their free-stream values. Needs
    /// the velocity gradient; it replaces the subgrid model and the mixing-length model.
    pub fn set_sst(&mut self, model: Option<MenterSst>) {
        let Some(model) = model else {
            self.sst = None;
            return;
        };
        assert!(self.sa.is_none(), "one turbulence model at a time");
        assert!(self.use_gradient, "the SST model needs the gradient");
        let amb = model.ambient;
        assert!(amb.k >= 0.0 && amb.omega > 0.0 && amb.cd_min > 0.0, "SST free stream {amb:?}");
        assert!(model.shield.is_none_or(|c| c > 0.0), "SST shielding {:?}", model.shield);
        // every node that sees the wall holds a given value
        self.set_model_tables(&model.distance, false);
        let nn = self.geo.nodes.len();
        self.sa_normal = if model.shield.is_some() { self.wall_normals(&*model.distance) } else { Vec::new() };
        self.sa_fd = vec![0.0; nn];
        self.sst_k = vec![amb.k; nn];
        self.sst_w = vec![amb.omega; nn];
        self.sst_sf = vec![0.0; nn];
        self.sst_nut = vec![amb.k / amb.omega; nn];
        self.sst_kept = vec![false; nn];
        self.sst_scratch = vec![(Stepped { k: 0.0, omega: 0.0, sf: 0.0 }, 0.0); nn];
        self.sst = Some(model);
    }

    /// The k-omega SST model, when it is on.
    pub fn sst(&self) -> Option<&MenterSst> {
        self.sst.as_ref()
    }

    /// `k` of the SST model per node (empty without the model).
    pub fn turbulent_energy(&self) -> &[f64] {
        &self.sst_k
    }

    /// `omega` of the SST model per node (empty without the model).
    pub fn specific_dissipation(&self) -> &[f64] {
        &self.sst_w
    }

    /// The model's eddy viscosity per node as the last step read it (the collision of a node
    /// that sees the wall took the wall law's instead).
    pub fn sst_eddy_viscosity(&self) -> &[f64] {
        &self.sst_nut
    }

    /// `S F2` per node: what the last step left for the eddy viscosity of the next one.
    pub fn sst_limit(&self) -> &[f64] {
        &self.sst_sf
    }

    /// Sets `[k, omega]` of every node from the position of its centroid (after
    /// [`WallSim::set_sst`]). The nodes of the wall function and the boundary nodes get their
    /// own values at the start of the next step.
    pub fn set_sst_values(&mut self, value: impl Fn([f64; 3]) -> [f64; 2]) {
        assert!(self.sst.is_some(), "set_sst_values needs the SST model");
        for (b, node) in self.geo.nodes.iter().enumerate() {
            let [k, w] = value(node.centroid);
            assert!(k >= 0.0 && w > 0.0, "k {k}, omega {w} at node {b}");
            (self.sst_k[b], self.sst_w[b], self.sst_sf[b]) = (k, w, 0.0);
        }
    }

    /// The values that are given, before the collision (spec 14.5, 14.6), and then the eddy
    /// viscosity of every node for this step. A node that sees the wall has the log layer's
    /// values of its wall function, unless the wall columns gave it theirs in this step; a
    /// boundary node of a far-field face has the free stream's, another boundary node its
    /// inner node's. `local[b] = [nu, u_tau^2]`: the molecular viscosity of the node and the
    /// wall stress over the node's density (`None`: those of the isothermal model).
    pub(crate) fn sst_boundary_with(&mut self, local: Option<&[[f64; 2]]>) {
        let Some(model) = &self.sst else {
            return;
        };
        let amb = model.ambient;
        let nn = self.sst_k.len();
        for b in 0..nn {
            if self.sa_class[b] != SA_WALL || self.sst_kept[b] {
                continue;
            }
            let [nu, ut2] = match local {
                Some(l) => l[b],
                None => [self.params.nu, self.wall[b].u_tau * self.wall[b].u_tau],
            };
            let [k, w] = sst::wall_values(nu, ut2, self.sa_dist[b]);
            (self.sst_k[b], self.sst_w[b], self.sst_sf[b]) = (k, w, 0.0);
        }
        for b in 0..nn {
            if self.sa_class[b] == SA_GHOST
                && let Some(g) = self.ghost[b]
            {
                let p = g.partner as usize;
                (self.sst_k[b], self.sst_w[b], self.sst_sf[b]) = match g.face {
                    Face::FarField { .. } => (amb.k, amb.omega, 0.0),
                    _ => (self.sst_k[p], self.sst_w[p], self.sst_sf[p]),
                };
            }
        }
        for b in 0..nn {
            self.sst_nut[b] = sst::eddy_viscosity(self.sst_k[b], self.sst_w[b], self.sst_sf[b]);
        }
    }

    /// True for the nodes whose collision keeps the eddy viscosity of the wall law with the SST
    /// model: those that see the wall (`docs/spec/wall.md` 5.3).
    pub(crate) fn sst_keeps_wall_law(&self, b: usize) -> bool {
        self.sa_class[b] == SA_WALL && matches!(self.rule, WallRule::WallModel { .. })
    }

    /// Eddy viscosity of node `b` in the collision with the SST model (isothermal stepper).
    pub(super) fn sst_eddy(&self, b: usize) -> f64 {
        if self.sst_keeps_wall_law(b)
            && let WallRule::WallModel { law, .. } = self.rule
        {
            let (w, nu) = (&self.wall[b], self.params.nu);
            return nu * law.eddy_ratio(w.distance.max(0.0) * w.u_tau / nu);
        }
        self.sst_nut[b]
    }

    /// The model's eddy viscosity of node `b` for this step.
    pub(crate) fn sst_model_eddy(&self, b: usize) -> f64 {
        self.sst_nut[b]
    }

    /// Node `b` after the step (spec 14.4) and its shielding function (0 without DDES), with
    /// its molecular viscosity `nu`: the values at the departure point, the diffusion over the
    /// six neighbours and the sources. Nodes that see the wall and boundary nodes keep what
    /// [`WallSim::sst_boundary_with`] gave them.
    fn sst_node_with(&self, b: usize, nu: f64) -> (Stepped, f64) {
        let (k, w) = (self.sst_k[b], self.sst_w[b]);
        let class = self.sa_class[b];
        let Some(model) = &self.sst else {
            return (Stepped { k, omega: w, sf: 0.0 }, 0.0);
        };
        if class == SA_GHOST || class == SA_WALL {
            return (Stepped { k, omega: w, sf: self.sst_sf[b] }, 0.0);
        }
        let grad = self.gradient(b);
        let g = &grad.u;
        // the shielding function of DDES (spec 14.7), as the kernels: U_ab U_ab in their order
        let fd = match (model.shield, self.sa_normal.get(b)) {
            (Some(strength), Some(&Some(normal))) => {
                let mut gg = 0.0;
                for a in 0..3 {
                    for c in 0..3 {
                        gg += g[a][c] * g[a][c];
                    }
                }
                let m = &self.mac[b];
                let beta = crate::sa::flow_alignment([m[1], m[2], m[3]], normal);
                crate::sa::shield(self.sst_nut[b], nu, gg.sqrt(), self.sa_dist[b], strength * beta)
            }
            _ => 0.0,
        };
        // S^2 = 2 S_ab S_ab and the divergence
        let (s01, s02, s12) = (g[0][1] + g[1][0], g[0][2] + g[2][0], g[1][2] + g[2][1]);
        let s2 = 2.0 * (g[0][0] * g[0][0] + g[1][1] * g[1][1] + g[2][2] * g[2][2]) + (s01 * s01 + s02 * s02 + s12 * s12);
        let div = g[0][0] + g[1][1] + g[2][2];
        // departure point (compressible.md 6.2)
        let m = &self.mac[b];
        let u = [m[1], m[2], m[3]];
        let dep = [0, 1, 2].map(|k| -u[k] + 0.5 * (u[0] * g[0][k] + u[1] * g[1][k] + u[2] * g[2][k]));
        let st = &self.sa_stencil[b];
        // [k, omega, nu_t] of a cell of the stencil: a full node in the classes that read it
        let at = |dx: i32, dy: i32, dz: i32| {
            let n = st[((dz + 2) * 25 + (dy + 2) * 5 + (dx + 2)) as usize] as usize;
            [self.sst_k[n], self.sst_w[n], self.sst_nut[n]]
        };
        let six = |r: i32| [at(-r, 0, 0), at(r, 0, 0), at(0, -r, 0), at(0, r, 0), at(0, 0, -r), at(0, 0, r)];
        let split = |v: [[f64; 3]; 6]| [0, 1, 2].map(|c| v.map(|x| x[c]));
        // the 2 x 2 x 2 nodes around the departure point bound the interpolated values: the
        // bounded values and the lower bounds
        let bound = |v: [f64; 2], i0: [i32; 3]| {
            let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for kz in 0..2 {
                for ky in 0..2 {
                    for kx in 0..2 {
                        let a = at(i0[0] + kx, i0[1] + ky, i0[2] + kz);
                        for c in 0..2 {
                            // comparisons, not min and max: the same zero on every machine
                            if a[c] < lo[c] {
                                lo[c] = a[c];
                            }
                            if a[c] > hi[c] {
                                hi[c] = a[c];
                            }
                        }
                    }
                }
            }
            let mut v = v;
            for c in 0..2 {
                if v[c] < lo[c] {
                    v[c] = lo[c];
                }
                if v[c] > hi[c] {
                    v[c] = hi[c];
                }
            }
            (v, lo)
        };
        let own = [k, w];
        let (advected, low, nb, far) = match class {
            SA_CUBIC => {
                let (fx, wx) = crate::sa::cubic_weights(dep[0]);
                let (fy, wy) = crate::sa::cubic_weights(dep[1]);
                let (fz, wz) = crate::sa::cubic_weights(dep[2]);
                let mut acc = [0.0; 2];
                for kz in 0..4 {
                    for ky in 0..4 {
                        let wyz = wy[ky] * wz[kz];
                        for kx in 0..4 {
                            let v = at(fx + kx as i32, fy + ky as i32, fz + kz as i32);
                            let wt = wx[kx] * wyz;
                            acc[0] += wt * (v[0] - k);
                            acc[1] += wt * (v[1] - w);
                        }
                    }
                }
                let (v, lo) = bound([k + acc[0], w + acc[1]], [fx + 1, fy + 1, fz + 1]);
                (v, lo, split(six(1)), Some(split(six(2))))
            }
            SA_QUADRATIC => {
                let wq = dep.map(crate::sa::quadratic_weights);
                let mut acc = [0.0; 2];
                for kz in 0..3 {
                    for ky in 0..3 {
                        let wyz = wq[1][ky] * wq[2][kz];
                        for kx in 0..3 {
                            let v = at(kx as i32 - 1, ky as i32 - 1, kz as i32 - 1);
                            let wt = wq[0][kx] * wyz;
                            acc[0] += wt * (v[0] - k);
                            acc[1] += wt * (v[1] - w);
                        }
                    }
                }
                let i0 = dep.map(|v| (v.floor() as i32).clamp(-1, 0));
                let (v, lo) = bound([k + acc[0], w + acc[1]], i0);
                (v, lo, split(six(1)), None)
            }
            _ => {
                // six neighbours of the node graph; a wall face passes nothing
                let val = |a: usize, side: usize| match self.nbr[b][a][side] {
                    Nbr::Node(n) => {
                        let n = n as usize;
                        [self.sst_k[n], self.sst_w[n], self.sst_nut[n]]
                    }
                    Nbr::Wall(_) => [k, w, self.sst_nut[b]],
                };
                let mut v = own;
                for a in 0..3 {
                    let up = val(a, if u[a] > 0.0 { 0 } else { 1 });
                    v[0] -= u[a].abs() * (k - up[0]);
                    v[1] -= u[a].abs() * (w - up[1]);
                }
                let nb = [val(0, 0), val(0, 1), val(1, 0), val(1, 1), val(2, 0), val(2, 1)];
                (v, own, split(nb), None)
            }
        };
        let node = Node { nu, k, omega: w, d: self.sa_dist[b], sf: self.sst_sf[b], nut: self.sst_nut[b], s2, div, fd };
        let around = Around {
            advected,
            low,
            k: &nb[0],
            omega: &nb[1],
            nut: &nb[2],
            far: far.as_ref().map(|f| [&f[0], &f[1], &f[2]]),
        };
        (sst::step(&node, &model.ambient, &around), fd)
    }

    /// The step of `k` and `omega` in every node, from the values of the collision of this
    /// step. `local[b] = [nu, u_tau^2]` as in [`WallSim::sst_boundary_with`] (`None`: the
    /// viscosity of the isothermal model).
    pub(crate) fn sst_step_with(&mut self, local: Option<&[[f64; 2]]>) {
        if self.sst.is_none() {
            return;
        }
        let mut next = std::mem::take(&mut self.sst_scratch);
        for_each_node(&mut next, |b, o| {
            *o = self.sst_node_with(b, local.map_or(self.params.nu, |l| l[b][0]));
        });
        for (b, (s, fd)) in next.iter().enumerate() {
            (self.sst_k[b], self.sst_w[b], self.sst_sf[b], self.sa_fd[b]) = (s.k, s.omega, s.sf, *fd);
        }
        self.sst_scratch = next;
    }
}
