//! The table of wall nodes that the C++ kernels step (`docs/spec/wall_kernel.md` 3), built
//! from a [`WallSim`]: the geometry in the order and form the kernels read it, with every
//! value that `WallSim` derives from the geometry alone computed here by the same
//! operations, so that the kernels' wall stages give the same bits as `WallSim::step`.
//!
//! Also the values of the last step that the stage-by-stage comparison needs (post-collision
//! values, reflected values, density increment of the mass exchange).

use super::{Face, Nbr, WallModelVariant, WallNodeEddy, WallRule, WallSim};
use crate::wallmodel::Spalding;
use lbm_core::{C, OPP, Q};
use std::collections::HashMap;

/// Kind bits of a table node (`lbm/wall_step.h`).
/// The node collects particles in some direction.
pub const KIND_COLLECT: u8 = 1;
/// The node belongs to a wall-model wall (`WallRule::WallModel`): reflection of
/// `docs/spec/wall.md` 5.2, one-sided gradient next to a solid.
pub const KIND_WALL_MODEL: u8 = 2;
/// Wall-model node with a wall area of its own (`A_b > 0`): wall function and wall-law
/// eddy viscosity (5.3).
pub const KIND_WALL_LAW: u8 = 4;
/// Cut node of a no-slip wall: bounce-back with the mass-neutral term (5.1).
pub const KIND_CUT: u8 = 8;
/// Node of the mass exchange of 5.2a (appendix A.2 of `docs/spec/wall.md`).
pub const KIND_MASS: u8 = 16;
/// Wall-model node reflected by the wall elements (`docs/spec/wall.md` 5.2,
/// [`WallModelVariant::SURFEL`]): its reflected values are the overlap-weighted mean of those of
/// the surfels it gives particles to.
pub const KIND_SURFEL: u8 = 32;

/// `node_surfel` of a node without a wall element.
pub const NO_SURFEL: i64 = -1;

/// How a table node receives a direction (`in_case`, `wall_kernel.md` 4, step 6).
/// A regular cell wrote the value (a copy, `docs/spec/wall_kernel.md` 2.2).
pub const IN_REGULAR: u8 = 0;
/// One link of the whole volume: copy of the sender's post-collision value.
pub const IN_COPY: u8 = 1;
/// No link, all collected: copy of the node's own reflected value.
pub const IN_REFLECT: u8 = 2;
/// General sum over the links plus the collected part.
pub const IN_SUM: u8 = 3;

/// `grad_wall` of a gradient neighbour that is a node.
pub const NO_WALL: u32 = u32::MAX;
/// `adj_node` of an edge to an open boundary.
pub const ADJ_OPEN: i64 = -1;
/// `out_slot` of a direction that does not go to a regular cell.
pub const NO_SLOT: i64 = -1;

/// Values of the geometry block `geom` per node: `W = sum C_p w_p` and the collected second
/// moment `M_ik = sum C_p w_p c_i c_k` in the order xx, yy, zz, xy, xz, yz.
pub const GEOM: usize = 7;

/// The wall-node table of one level (`docs/spec/wall_kernel.md` 3). Arrays are indexed by
/// the table node `t` (`0..n`), per direction `t * 27 + q`, or through the CSR offsets.
#[derive(Clone, Debug, Default)]
pub struct KernelTable {
    /// `WallSim` node of each table node.
    pub node: Vec<u32>,
    /// Table node of each `WallSim` node, or -1 (a regular cell).
    pub table_of: Vec<i64>,
    /// Where each `WallSim` node keeps F and M: `patch * 64 + cell` (first node of its cell)
    /// or `-1 - k` (node `k` of the secondary buffer).
    pub storage: Vec<i64>,
    /// Patches of the level's F and M buffers (the largest slot plus one, in patches).
    pub n_patches: usize,
    /// Nodes in the secondary buffer.
    pub n_secondary: usize,
    /// `storage` of each table node.
    pub node_slot: Vec<i64>,
    pub kind: Vec<u8>,
    pub volume: Vec<f64>,
    /// `[n * 27]`
    pub in_case: Vec<u8>,
    /// `[n * 27 + 1]` offsets into `in_node` and `in_w`.
    pub in_start: Vec<i64>,
    /// Sending table node and `O / V_b` of each in-link.
    pub in_node: Vec<i64>,
    pub in_w: Vec<f64>,
    /// `[n * 27]`: `C_opp(q) / V_b` where `C_opp(q) > 0`, else 0.
    pub refl_w: Vec<f64>,
    /// `[n + 1]` offsets of the collected directions (ascending `p`).
    pub col_start: Vec<i64>,
    pub col_dir: Vec<u8>,
    pub col_vol: Vec<f64>,
    /// Wall velocity row of each collected direction (5.1).
    pub col_uw: Vec<u32>,
    /// Wall velocity row of the node (5.2).
    pub uw_node: Vec<u32>,
    /// Wall velocity table.
    pub uw: Vec<[f64; 3]>,
    /// `[W, M_xx, M_yy, M_zz, M_xy, M_xz, M_yz]` of each node.
    pub geom: Vec<[f64; GEOM]>,
    /// `[n, t1, t2]` of each node.
    pub frame: Vec<[f64; 9]>,
    /// `P(n)^-1` of each node in the basis `(t1, t2)`, as `(11, 12, 22)` (5.2).
    pub cap_inv: Vec<[f64; 3]>,
    /// Wall distance of the node, `max(y, 0)`.
    pub wall_y: Vec<f64>,
    /// Wall area of the collected volumes, `max(A, 0)`.
    pub area: Vec<f64>,
    /// M reference (`storage` form) and wall distance of the sampling node.
    pub sample_ref: Vec<i64>,
    pub sample_y: Vec<f64>,
    /// Gradient neighbour per (axis, side), `[n][6]` with index `2 axis + side`: M reference
    /// of a node, or a wall velocity row in `grad_wall` (`NO_WALL` for a node).
    pub grad_ref: Vec<[i64; 6]>,
    pub grad_wall: Vec<[u32; 6]>,
    /// 5.2a: `g` and `V-bar` of each node, and its edges (`[n + 1]` offsets, neighbour table
    /// node or `ADJ_OPEN`, `h` oriented into the node).
    pub mass_g: Vec<[f64; 3]>,
    pub mass_vbar: Vec<f64>,
    pub adj_start: Vec<i64>,
    pub adj_node: Vec<i64>,
    pub adj_h: Vec<[f64; 3]>,
    /// `[n * 27]`: slot of the regular cell a direction goes to, or `NO_SLOT`.
    pub out_slot: Vec<i64>,
    /// Wall elements (`docs/spec/wall.md` 5.2, `wall_kernel.md` 3), empty without them: the
    /// table node whose wall each surfel is, its unit normal and its wall area.
    pub sf_owner: Vec<i64>,
    pub sf_normal: Vec<[f64; 3]>,
    pub sf_area: Vec<f64>,
    /// `[n_surfels + 1]` offsets of each surfel's overlaps, in the order of
    /// `WallGeometry::surfel_entries` (by direction and node): table node, direction, volume.
    pub sf_start: Vec<i64>,
    pub sf_node: Vec<i64>,
    pub sf_dir: Vec<u8>,
    pub sf_vol: Vec<f64>,
    /// `[n + 1]` offsets of each table node's overlaps, in the order of
    /// `WallGeometry::node_surfel_entries` (by direction and surfel): surfel, direction, volume.
    pub nd_start: Vec<i64>,
    pub nd_surfel: Vec<i64>,
    pub nd_dir: Vec<u8>,
    pub nd_vol: Vec<f64>,
    /// `[n]`: the surfel of the node's own wall, or `NO_SURFEL`.
    pub node_surfel: Vec<i64>,
    /// `[n * 3]`: the node's cell in the frame of the patch origins of the level (a node of
    /// a cut cell's secondary buffer has its cell's), through [`CellFrame`]: the position of
    /// the body force, `x = (node_cell + 1/2) 2^-l` (`docs/spec/force.md` 2.4, F-D2).
    pub node_cell: Vec<i32>,
    /// Law of the wall (Spalding's constants; the default for no-slip walls).
    pub law: Spalding,
    /// Gradients computed and passed to the collision.
    pub use_gradient: bool,
}

/// Where the cells of a box sit in the frame of the patch origins of their level
/// (`docs/spec/force.md` 2.4, F-D2): the frame cell of box cell `c` is
/// `wrap(lo + c) + pad`, wrapped modulo `cells` on the periodic axes. `cells` are the cells
/// of the level without the boundary layers and `pad` the boundary layer of an open axis
/// (0 on a periodic one), so the frame cell is `patch origin * 4 + cell` of the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellFrame {
    pub lo: [i64; 3],
    pub cells: [i64; 3],
    pub periodic: [bool; 3],
    pub pad: [i64; 3],
}

impl CellFrame {
    /// The box is the frame (the default).
    pub const IDENTITY: CellFrame = CellFrame { lo: [0; 3], cells: [0; 3], periodic: [false; 3], pad: [0; 3] };

    /// The frame cell of box cell `c`.
    pub fn cell(&self, c: [i64; 3]) -> [i64; 3] {
        std::array::from_fn(|a| {
            let x = self.lo[a] + c[a];
            let x = if self.periodic[a] { x.rem_euclid(self.cells[a]) } else { x };
            x + self.pad[a]
        })
    }

    /// The centre of a frame cell (`node_cell`, `ring_cell`) in level-0 cells, `cell` the
    /// width of a cell of the level (`ForceStep::cell`): `(cell + 1/2) cell`, the bits of
    /// `ForceStep::centre` and `lbm::force::centre` (`docs/spec/force.md` 2.4).
    pub fn centre(c: &[i32], cell: f64) -> [f64; 3] {
        [0, 1, 2].map(|a| (c[a] as f64 + 0.5) * cell)
    }
}

impl Default for CellFrame {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl KernelTable {
    /// Table nodes.
    pub fn len(&self) -> usize {
        self.node.len()
    }

    /// Gives back the spare capacity of every array (a table kept for long).
    pub fn shrink_to_fit(&mut self) {
        self.node.shrink_to_fit();
        self.table_of.shrink_to_fit();
        self.storage.shrink_to_fit();
        self.node_slot.shrink_to_fit();
        self.kind.shrink_to_fit();
        self.volume.shrink_to_fit();
        self.in_case.shrink_to_fit();
        self.in_start.shrink_to_fit();
        self.in_node.shrink_to_fit();
        self.in_w.shrink_to_fit();
        self.refl_w.shrink_to_fit();
        self.col_start.shrink_to_fit();
        self.col_dir.shrink_to_fit();
        self.col_vol.shrink_to_fit();
        self.col_uw.shrink_to_fit();
        self.uw_node.shrink_to_fit();
        self.uw.shrink_to_fit();
        self.geom.shrink_to_fit();
        self.frame.shrink_to_fit();
        self.cap_inv.shrink_to_fit();
        self.wall_y.shrink_to_fit();
        self.area.shrink_to_fit();
        self.sample_ref.shrink_to_fit();
        self.sample_y.shrink_to_fit();
        self.grad_ref.shrink_to_fit();
        self.grad_wall.shrink_to_fit();
        self.mass_g.shrink_to_fit();
        self.mass_vbar.shrink_to_fit();
        self.adj_start.shrink_to_fit();
        self.adj_node.shrink_to_fit();
        self.adj_h.shrink_to_fit();
        self.out_slot.shrink_to_fit();
        self.sf_owner.shrink_to_fit();
        self.sf_normal.shrink_to_fit();
        self.sf_area.shrink_to_fit();
        self.sf_start.shrink_to_fit();
        self.sf_node.shrink_to_fit();
        self.sf_dir.shrink_to_fit();
        self.sf_vol.shrink_to_fit();
        self.nd_start.shrink_to_fit();
        self.nd_surfel.shrink_to_fit();
        self.nd_dir.shrink_to_fit();
        self.nd_vol.shrink_to_fit();
        self.node_surfel.shrink_to_fit();
        self.node_cell.shrink_to_fit();
    }

    /// Wall elements.
    pub fn n_surfels(&self) -> usize {
        self.sf_owner.len()
    }

    /// True when there are no table nodes.
    pub fn is_empty(&self) -> bool {
        self.node.is_empty()
    }
}

impl WallSim {
    /// The wall-node table of this box (`docs/spec/wall_kernel.md` 3). `slot` gives the
    /// patch slot (`patch * 64 + cell`) of every cell of the box that holds fluid; the
    /// first node of a cell is stored there, further nodes in the secondary buffer. With
    /// `all_nodes` every node is a table node (the kernels then step the whole box without
    /// the regular kernel), otherwise only the wall nodes of 2.1 and 2.2.
    ///
    /// Refused (the kernels do not have it yet): boundary faces other than periodic (12, D8),
    /// groups, the wall blend, the mixing-length model, a wall-model variant other than
    /// [`WallModelVariant::SURFEL`] and [`WallModelVariant::SPEC`] (a no-slip wall: the
    /// default variant), and a wall-model eddy viscosity other than [`WallNodeEddy::WallLaw`].
    pub fn kernel_table(
        &self,
        slot: impl Fn([i64; 3]) -> i64,
        all_nodes: bool,
    ) -> Result<KernelTable, String> {
        self.table_of_box(slot, all_nodes, false, false)
    }

    /// The wall-node table of this box as a part of a larger level (W2): the box is the
    /// neighbourhood of the bodies, cut out of the level with a margin of plain fluid, and
    /// `slot` maps every cell of the box, the boundary layers of its open axes included, to
    /// the level's patch slots. The faces of the box are not boundaries of the level, so
    /// they are not looked at; instead every wall node must lie inside the box (not in a
    /// boundary layer) and no wall-model mass exchange may reach a face. The cells of the
    /// boundary layers are regular cells of the level that wall nodes may read and send to.
    /// `n_patches` of the result is the largest slot plus one; set it to the level's.
    pub fn kernel_table_part(&self, slot: impl Fn([i64; 3]) -> i64) -> Result<KernelTable, String> {
        self.table_of_box(slot, false, true, false)
    }

    /// The table of the compressible kernels (`docs/spec/wall_kernel.md` 8.9): the table nodes
    /// are the wall nodes of [`super::comp::CompWallSim`] (cut nodes, collecting nodes and the
    /// nodes of cells with more than one), so a full cell next to a no-slip wall is one too;
    /// every other node must have regular links only. `part` as in [`Self::kernel_table_part`].
    pub(crate) fn kernel_table_comp(
        &self,
        slot: impl Fn([i64; 3]) -> i64,
        part: bool,
    ) -> Result<KernelTable, String> {
        self.table_of_box(slot, false, part, true)
    }

    fn table_of_box(
        &self,
        slot: impl Fn([i64; 3]) -> i64,
        all_nodes: bool,
        part: bool,
        comp: bool,
    ) -> Result<KernelTable, String> {
        let geo = &self.geo;
        let nn = geo.nodes.len();
        let modelled = matches!(self.rule, WallRule::WallModel { .. });
        // what the kernels do not have yet
        if !part
            && (geo.nodes.iter().any(|n| n.ghost)
                || self.faces.iter().flatten().any(|f| *f != Face::Periodic))
        {
            return Err("only periodic boxes: boundary faces are refused at first (D8)".into());
        }
        if self.owner.iter().enumerate().any(|(b, &o)| o as usize != b) {
            return Err("groups of the wall model are not in the kernels".into());
        }
        if self.blend.is_some() || self.eddy.is_some() {
            return Err("the wall blend and the mixing-length model are not in the kernels".into());
        }
        let surfel = modelled && self.variant == WallModelVariant::SURFEL;
        if modelled {
            if !surfel && (self.variant != WallModelVariant::SPEC || self.mass_graph.is_none()) {
                return Err(
                    "the kernels have the wall-model reflections of the spec only (SURFEL, SPEC)".into(),
                );
            }
            if comp && !surfel {
                return Err(
                    "the compressible kernels have the wall-element reflection only (SURFEL, wall_kernel.md 8.9)".into(),
                );
            }
            if self.wall_eddy != WallNodeEddy::WallLaw {
                return Err("the kernels have the wall-law eddy viscosity only (5.3)".into());
            }
        } else if self.variant != WallModelVariant::default() {
            return Err("no-slip walls: the kernels have the default reflection only".into());
        }
        let law = match self.rule {
            WallRule::WallModel { law, .. } => law,
            WallRule::BounceBack => Spalding::default(),
        };

        // storage of every node: the first node of a cell in the patch slot, the others in
        // the secondary buffer
        let mut storage = vec![0i64; nn];
        let mut n_secondary = 0usize;
        let mut max_slot = -1i64;
        for (b, node) in geo.nodes.iter().enumerate() {
            let first = geo.nodes_of(node.cell).start;
            if first == b {
                let s = slot(node.cell);
                if s < 0 {
                    return Err(format!("cell {:?}: no slot", node.cell));
                }
                storage[b] = s;
                max_slot = max_slot.max(s);
            } else {
                storage[b] = -1 - n_secondary as i64;
                n_secondary += 1;
            }
        }
        let n_patches = ((max_slot + 64) / 64) as usize;

        // 2.1 and 2.2: which nodes are wall nodes
        let cell_plus = |cell: [i64; 3], q: usize| [0, 1, 2].map(|a| cell[a] + i64::from(C[q][a]));
        let regular_links = |a: usize| -> bool {
            let cell = geo.nodes[a].cell;
            (0..Q).filter(|&q| q != Q / 2).all(|q| {
                let links = geo.out_links(a, q);
                let target = geo.nodes_of(cell_plus(cell, q));
                if links.is_empty() {
                    // bounce-back towards a solid cell
                    target.is_empty()
                } else {
                    links.len() == 1 && links[0].volume == 1.0 && target.len() == 1
                }
            })
        };
        // A part of a level: the boundary layer of the box (or the ghost ring of a band,
        // `WallGeometry::from_surface_band`) holds cells of the level whose neighbours outside
        // the geometry are fluid. A link that leaves the geometry is a regular link of the level
        // there (the geometry has no link and no node beyond its ghosts, and lets such a node
        // collect); every other link of a ghost node must be regular.
        let in_box = |c: [i64; 3]| geo.cell_slot(c).is_some();
        let plain_boundary_node = |a: usize| -> bool {
            let cell = geo.nodes[a].cell;
            !geo.nodes[a].cut
                && geo.nodes_of(cell).len() == 1
                && (0..Q).filter(|&q| q != Q / 2).all(|q| {
                    let to = cell_plus(cell, q);
                    let links = geo.out_links(a, q);
                    if !in_box(to) {
                        return links.is_empty();
                    }
                    links.len() == 1 && links[0].volume == 1.0 && geo.nodes_of(to).len() == 1
                })
        };
        let in_table: Vec<bool> = (0..nn)
            .map(|b| {
                let node = &geo.nodes[b];
                if part && node.ghost {
                    return !plain_boundary_node(b);
                }
                if comp {
                    // the wall nodes of CompWallSim (wall_kernel.md 8.9)
                    return node.cut || self.collects[b] || geo.nodes_of(node.cell).len() > 1;
                }
                all_nodes
                    || node.cut
                    || (modelled && self.collects[b])
                    || geo.nodes_of(node.cell).len() > 1
                    || !regular_links(b)
            })
            .collect();
        let mut table_of = vec![-1i64; nn];
        let mut t = KernelTable {
            storage: storage.clone(),
            n_patches,
            n_secondary,
            law,
            use_gradient: self.use_gradient,
            ..KernelTable::default()
        };
        for b in 0..nn {
            if in_table[b] {
                if part && geo.nodes[b].ghost {
                    return Err(format!(
                        "cell {:?}: a wall node in the boundary layer of the box; widen the margin around the bodies",
                        geo.nodes[b].cell
                    ));
                }
                table_of[b] = t.node.len() as i64;
                t.node.push(b as u32);
            }
        }
        for b in 0..nn {
            if !in_table[b] && storage[b] < 0 {
                return Err(format!("node {b}: a node of the secondary buffer must be a wall node"));
            }
            if comp && !in_table[b] && !geo.nodes[b].ghost && !regular_links(b) {
                return Err(format!("node {b}: not a wall node but its links are not regular"));
            }
        }
        let mut rows: HashMap<[u64; 3], u32> = HashMap::new();
        let mut row = |t: &mut KernelTable, u: [f64; 3]| -> u32 {
            *rows.entry(u.map(f64::to_bits)).or_insert_with(|| {
                t.uw.push(u);
                (t.uw.len() - 1) as u32
            })
        };
        let lat = &self.lat;
        t.in_start.push(0);
        t.col_start.push(0);
        t.adj_start.push(0);
        t.sf_start.push(0);
        t.nd_start.push(0);
        for ti in 0..t.node.len() {
            let b = t.node[ti] as usize;
            let node = &geo.nodes[b];
            let w = &self.wall[b];
            let collects = self.collects[b];
            t.node_slot.push(storage[b]);
            let mut kind = 0u8;
            if collects {
                kind |= KIND_COLLECT;
            }
            if modelled {
                kind |= KIND_WALL_MODEL;
                if w.area > 0.0 {
                    kind |= KIND_WALL_LAW;
                }
                if surfel {
                    kind |= KIND_SURFEL;
                } else if collects {
                    kind |= KIND_MASS;
                }
            } else if node.cut {
                kind |= KIND_CUT;
            }
            t.kind.push(kind);
            let v = node.volume;
            t.volume.push(v);
            // streaming (`WallSim::stream`), case by case
            for q in 0..Q {
                let links = geo.in_links(b, q);
                let cp = geo.collected[b][OPP[q]];
                let case = if cp == 0.0 && links.len() == 1 && links[0].volume == v {
                    let a = links[0].node as usize;
                    if in_table[a] {
                        t.in_node.push(table_of[a]);
                        t.in_w.push(1.0);
                        IN_COPY
                    } else {
                        IN_REGULAR
                    }
                } else if links.is_empty() && cp == v {
                    IN_REFLECT
                } else {
                    for l in links {
                        let a = l.node as usize;
                        if !in_table[a] {
                            return Err(format!(
                                "node {b}, direction {q}: a regular cell takes part in a sum"
                            ));
                        }
                        t.in_node.push(table_of[a]);
                        t.in_w.push(l.volume / v);
                    }
                    IN_SUM
                };
                t.in_case.push(case);
                t.in_start.push(t.in_node.len() as i64);
                t.refl_w.push(if cp > 0.0 { cp / v } else { 0.0 });
                // a value this node sends to a regular cell, written by the wall kernel
                let out = geo.out_links(b, q);
                let mut os = NO_SLOT;
                if q != Q / 2 {
                    if let Some(l) = out.iter().find(|l| !in_table[l.node as usize]) {
                        if out.len() != 1 {
                            return Err(format!("node {b}, direction {q}: split send to a regular cell"));
                        }
                        os = storage[l.node as usize];
                    }
                }
                t.out_slot.push(os);
            }
            // collected directions and their wall velocities
            for p in 0..Q {
                let cp = geo.collected[b][p];
                if cp > 0.0 {
                    t.col_dir.push(p as u8);
                    t.col_vol.push(cp);
                    let r = row(&mut t, self.refl_uw[b][p]);
                    t.col_uw.push(r);
                }
            }
            t.col_start.push(t.col_dir.len() as i64);
            let r = row(&mut t, node.u_wall);
            t.uw_node.push(r);
            // W and M as `wm3` sums them
            let cvol = &geo.collected[b];
            let mut wsum = 0.0;
            let mut mm = [[0.0; 3]; 3];
            for p in 0..Q {
                let cp = cvol[p];
                if cp <= 0.0 {
                    continue;
                }
                let c = C[p].map(f64::from);
                let wp = lat.w[p];
                wsum += cp * wp;
                for i in 0..3 {
                    for k in 0..3 {
                        mm[i][k] += cp * wp * c[i] * c[k];
                    }
                }
            }
            t.geom.push([wsum, mm[0][0], mm[1][1], mm[2][2], mm[0][1], mm[0][2], mm[1][2]]);
            let (t1, t2) = self.basis[b];
            let n = w.normal;
            t.frame.push([n[0], n[1], n[2], t1[0], t1[1], t1[2], t2[0], t2[1], t2[2]]);
            t.cap_inv.push(self.cap_inv[b]);
            t.wall_y.push(w.distance.max(0.0));
            t.area.push(w.area.max(0.0));
            let (sn, ys) = w.sample;
            t.sample_ref.push(storage[sn as usize]);
            t.sample_y.push(ys);
            let mut gr = [0i64; 6];
            let mut gw = [NO_WALL; 6];
            for a in 0..3 {
                for side in 0..2 {
                    match self.nbr[b][a][side] {
                        Nbr::Node(o) => gr[2 * a + side] = storage[o as usize],
                        Nbr::Wall(u) => gw[2 * a + side] = row(&mut t, u),
                    }
                }
            }
            t.grad_ref.push(gr);
            t.grad_wall.push(gw);
            // 5.2a
            match &self.mass_graph {
                Some(g) if kind & KIND_MASS != 0 => {
                    t.mass_g.push(g.st[b]);
                    t.mass_vbar.push(g.vbar[b]);
                    for &(j, h) in &g.adj[b] {
                        let tj = if j == u32::MAX {
                            if part {
                                return Err(format!(
                                    "node {b}: the wall-model mass exchange reaches a face of the box; widen the margin around the bodies"
                                ));
                            }
                            ADJ_OPEN
                        } else {
                            let tj = table_of[j as usize];
                            if tj < 0 {
                                return Err(format!("node {b}: mass-exchange neighbour {j} is not a wall node"));
                            }
                            tj
                        };
                        t.adj_node.push(tj);
                        t.adj_h.push(h);
                    }
                }
                _ => {
                    t.mass_g.push([0.0; 3]);
                    t.mass_vbar.push(0.0);
                }
            }
            t.adj_start.push(t.adj_node.len() as i64);
            // 5.2: the overlaps this node gives to wall elements
            if surfel && collects {
                for e in geo.node_surfel_entries(b) {
                    t.nd_surfel.push(i64::from(e.surfel));
                    t.nd_dir.push(e.p);
                    t.nd_vol.push(e.volume);
                }
            }
            t.nd_start.push(t.nd_surfel.len() as i64);
            let s = geo.surfel_of.get(b).copied().unwrap_or(u32::MAX);
            t.node_surfel.push(if surfel && s != u32::MAX { i64::from(s) } else { NO_SURFEL });
            for v in self.cell_frame.cell(geo.nodes[b].cell) {
                t.node_cell.push(i32::try_from(v).map_err(|_| format!("node {b}: cell {v} is out of the 32-bit frame"))?);
            }
        }
        // 5.2: the wall elements and their overlaps
        if surfel {
            for (s, sf) in geo.surfels.iter().enumerate() {
                let owner = table_of[sf.node as usize];
                if owner < 0 {
                    return Err(format!("surfel {s}: its node {} is not a wall node", sf.node));
                }
                t.sf_owner.push(owner);
                t.sf_normal.push(sf.normal);
                t.sf_area.push(sf.area);
                for e in geo.surfel_entries(s) {
                    let tn = table_of[e.node as usize];
                    if tn < 0 {
                        return Err(format!("surfel {s}: node {} it gathers from is not a wall node", e.node));
                    }
                    t.sf_node.push(tn);
                    t.sf_dir.push(e.p);
                    t.sf_vol.push(e.volume);
                }
                t.sf_start.push(t.sf_node.len() as i64);
            }
        }
        t.table_of = table_of;
        Ok(t)
    }

    /// Post-collision values of the last step.
    pub fn last_post_collision(&self) -> &[[f64; Q]] {
        &self.post
    }

    /// Reflected values of the last step (directions a node collects; zero elsewhere).
    pub fn last_reflection(&self) -> &[[f64; Q]] {
        &self.refl
    }

    /// Density increment of the mass exchange of the last step (`docs/spec/wall.md` 5.2a),
    /// added as `w_q drho` to every direction after streaming.
    pub fn last_mass_increment(&self) -> &[f64] {
        &self.mass_fix
    }
}
