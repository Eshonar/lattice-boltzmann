//! The part of the wall columns that a device works on ([`ColumnTable`], `docs/spec/wall_column.md`
//! 6). A device solves every column that reaches one of its cells, and those its own need within
//! a step, so that nothing but the values at the start of a step goes between devices.

use crate::column::ColumnMesh;
use lbm_core::column_table::{ColumnCounts, ColumnTable, FRAME, NO_SITE, SIDE};

/// How a device holds a cell the columns read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Held {
    /// Not at all.
    #[default]
    Away,
    /// It owns it: it gives its values.
    Own,
    /// A copy of another device's cell that it steps itself: it gets populations too.
    Again,
    /// Any other copy.
    Copy,
}

/// A device's columns.
#[derive(Clone, Debug, Default)]
pub struct ColumnSplit {
    pub table: ColumnTable,
    /// The cell of [`ColumnMesh::cells`] and the site of [`ColumnMesh::sites`] that each of the
    /// table's is (both ascending among those of one kind).
    pub cells: Vec<u32>,
    pub sites: Vec<u32>,
    /// The first `with_f` cells get populations, the `copies` after them do not; the others are
    /// only read.
    pub with_f: usize,
    pub copies: usize,
}

impl ColumnSplit {
    /// The table's cells whose values the device does not own.
    pub fn cells_away(&self, held: &[Held]) -> Vec<u32> {
        (0..self.cells.len() as u32).filter(|&i| held[self.cells[i as usize] as usize] != Held::Own).collect()
    }
    /// The sites of which the device needs the rows before a step and does not solve.
    pub fn sites_away(&self) -> Vec<u32> {
        (0..self.sites.len() as u32).filter(|&i| self.table.ring[i as usize] > 2).collect()
    }
}

impl ColumnMesh {
    /// The columns of a device that holds the cells ([`ColumnMesh::cells`]) as `held` says and
    /// the wall nodes for which `node` has a number (its own for a node of the geometry).
    pub fn split(&self, held: &[Held], node: impl Fn(u32) -> Option<u32>) -> ColumnSplit {
        assert_eq!(held.len(), self.cells().len(), "wall columns: how every cell is held");
        let (ns, nu) = (self.sites.len(), self.under.len());
        const OUT: u8 = u8::MAX;
        // the sites over the cells that get something (the stress of a wall node without a site of
        // its own is that of its cell), then those over the other cells under
        // them: the momentum that goes back to a cell is that of all cells of its sites
        let walls: Vec<(u32, u32, u32)> = self.walls.iter().filter_map(|w| node(w.0).map(|i| (i, w.1, w.2))).collect();
        let mut gets: Vec<bool> = held[..nu].iter().map(|h| *h != Held::Away).collect();
        for w in walls.iter().filter(|w| w.1 == NO_SITE) {
            gets[w.2 as usize] = true;
        }
        let mut ring = vec![OUT; ns];
        for i in (0..nu).filter(|&i| gets[i]) {
            for q in self.of_cell.of(i) {
                ring[q.0 as usize] = 0;
            }
        }
        let mut full = vec![false; nu];
        for s in (0..ns).filter(|&s| ring[s] == 0) {
            for q in self.shares.of(s) {
                full[q.cell as usize] = true;
            }
        }
        for i in (0..nu).filter(|&i| full[i]) {
            for q in self.of_cell.of(i) {
                let r = &mut ring[q.0 as usize];
                *r = (*r).min(1);
            }
        }
        // the stress of a wall node is that of its site after the step
        for w in walls.iter().filter(|w| w.1 != NO_SITE) {
            let r = &mut ring[w.1 as usize];
            *r = (*r).min(2);
        }
        // the neighbours along the wall: after the step for the gradients, before it for the
        // exchange
        for (from, to) in [(1u8, 2u8), (2, 3)] {
            for s in 0..ns {
                if ring[s] > from {
                    continue;
                }
                for e in self.sides.of(s).iter().filter(|e| e.site != NO_SITE) {
                    let r = &mut ring[e.site as usize];
                    *r = (*r).min(to);
                }
            }
        }
        let sites: Vec<u32> = (0..ns as u32).filter(|&s| ring[s as usize] != OUT).collect();
        let mut site_of = vec![NO_SITE; ns];
        for (i, &s) in sites.iter().enumerate() {
            site_of[s as usize] = i as u32;
        }
        let solved = |s: u32| ring[s as usize] <= 2;
        // the cells: those that get something, the others under a column that is solved, and
        // what the tops read and the device owns
        let mut kind = vec![OUT; held.len()];
        for (k, h) in kind[..nu].iter_mut().zip(held) {
            *k = match h {
                Held::Own | Held::Again => 0,
                Held::Copy => 1,
                Held::Away => OUT,
            };
        }
        for (k, _) in kind[nu..].iter_mut().zip(&held[nu..]).filter(|v| *v.1 == Held::Own) {
            *k = 3;
        }
        for &s in &sites {
            if solved(s) {
                for q in self.shares.of(s as usize) {
                    let k = &mut kind[q.cell as usize];
                    *k = (*k).min(2);
                }
            }
        }
        for &s in &sites {
            for t in self.tops.of(s as usize) {
                let k = &mut kind[t.0 as usize];
                *k = (*k).min(3);
            }
        }
        let mut cells = Vec::new();
        let mut count = [0usize; 4];
        for (want, n) in (0u8..).zip(&mut count) {
            cells.extend(kind.iter().enumerate().filter(|k| *k.1 == want).map(|k| k.0 as u32));
            *n = cells.len();
        }
        let mut cell_of = vec![u32::MAX; held.len()];
        for (i, &c) in cells.iter().enumerate() {
            cell_of[c as usize] = i as u32;
        }
        let mut t = self.numbers();
        t.n_cells = cells.len();
        let start = |v: &mut Vec<u32>, n: usize| v.push(n as u32);
        // sites; where the shares of each begin here
        let mut first = vec![0u32; ns];
        for v in [&mut t.side_start, &mut t.top_start, &mut t.share_start] {
            v.push(0);
        }
        for &s in &sites {
            let i = s as usize;
            t.ring.push(ring[i]);
            let f = &self.sites[i];
            for v in f.n.iter().chain(f.t.as_flattened()).chain(f.bend.as_flattened()) {
                t.frame.push(*v);
            }
            first[i] = t.share_cell.len() as u32;
            if solved(s) {
                for e in self.sides.of(i) {
                    t.side_site.push(if e.site == NO_SITE { NO_SITE } else { site_of[e.site as usize] });
                    for v in e.edge.iter().chain(&e.grad).chain(e.turn.as_flattened()) {
                        t.side.push(*v);
                    }
                }
                for q in self.shares.of(i) {
                    t.share_cell.push(cell_of[q.cell as usize]);
                    t.share.extend([q.w, q.e[0], q.e[1]]);
                }
            }
            for q in self.tops.of(i) {
                t.top_cell.push(cell_of[q.0 as usize]);
                t.top_w.push(q.1);
            }
            start(&mut t.side_start, t.side_site.len());
            start(&mut t.share_start, t.share_cell.len());
            start(&mut t.top_start, t.top_cell.len());
        }
        debug_assert!(t.frame.len() == FRAME * sites.len() && t.side.len() == SIDE * t.side_site.len());
        // cells under the columns; who stands over those of the sites that give
        t.weight_start.push(0);
        t.entry_start.push(0);
        for &c in &cells[..count[2]] {
            let i = c as usize;
            let u = &self.under[i];
            t.under.extend([u.n[0], u.n[1], u.n[2], u.volume]);
            t.first_row.push(u.row);
            t.weights.extend_from_slice(self.over(u).1);
            if full[i] {
                for q in self.of_cell.of(i) {
                    let s = q.0 as usize;
                    t.entry_site.push(site_of[s]);
                    t.entry_share.push(first[s] + (q.1 - self.shares.start[s]));
                }
            }
            start(&mut t.weight_start, t.weights.len());
            start(&mut t.entry_start, t.entry_site.len());
        }
        for (i, s, c) in walls {
            t.wall_node.push(i);
            t.wall_site.push(if s == NO_SITE { NO_SITE } else { site_of[s as usize] });
            t.wall_cell.push(if c == NO_SITE { NO_SITE } else { cell_of[c as usize] });
        }
        ColumnSplit { table: t, cells, sites, with_f: count[0], copies: count[1] - count[0] }
    }

    /// A table without sites and cells: the rows and the fluid.
    fn numbers(&self) -> ColumnTable {
        let (g, q) = (&self.gas, &self.grid);
        let lines = [&q.y, &q.step, &q.below, &q.above, &q.middle, &q.square];
        ColumnTable {
            n_rows: self.y.len(),
            law: g.law,
            half: g.half,
            nu: g.nu,
            theta_ref: g.theta_ref,
            suth: g.s,
            one_s: g.one_s,
            stream: self.free,
            model: i32::from(self.sst.is_some()),
            ambient: self.sst.map_or([0.0; 3], |a| [a.k, a.omega, a.cd_min]),
            grid: lines.into_iter().flatten().copied().collect(),
            ..ColumnTable::default()
        }
    }

    /// The counts of the table of a device that holds every cell: no device's has more.
    pub fn counts(&self) -> ColumnCounts {
        ColumnCounts {
            rows: self.y.len(),
            lines: self.lines(),
            sites: self.sites.len(),
            cells: self.cells().len(),
            under: self.under.len(),
            walls: self.walls.len(),
            sides: self.sides.list.len(),
            tops: self.tops.list.len(),
            shares: self.shares.list.len(),
            weights: self.weights.len(),
            entries: self.of_cell.list.len(),
        }
    }
}
