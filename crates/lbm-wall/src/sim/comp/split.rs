//! The part of the compressible kernel table that one device of several computes
//! (`docs/spec/wall_kernel.md` 8.11).
//!
//! A device steps its own masked cells (table nodes and ring cells whose cell it owns) and,
//! again, every masked cell of another device whose values its own ones read within the step:
//! three tiers by the last stage they need, found by closing the reads of the kernels over the
//! table. The repeated cells see the same inputs as on their owner, so every value, the
//! integer sums of E and the range record are those of one device. Between steps the owners
//! give the other tiers their F, A and E (the wall exchange).
//!
//! | tier | stages | which cells |
//! | --- | --- | --- |
//! | T0 | C1 to C7 | the device's own |
//! | T3 | C1, C2, C3 | the senders of the own nodes' gathers, the ends of the own cells' links, the overlap and owner nodes of the needed wall elements, the ring neighbours of own ring faces |
//! | T1 | C1 | the cells whose M the stages above read (gradient neighbours, sampling nodes, the nodes behind and ahead of links, mixing nodes, the masked neighbours of ring cells), and every masked cell within two cells of a cell the device owns (the regular passes read M there: gradients, the defect source, the stencil of the entropy step) |
//!
//! The needed links are those with an end in T0, the needed wall elements those that overlap an
//! own node, are an own node's own wall or put a mixing slot on an own cell.
//!
//! With the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4) the step of `nu~` runs in
//! C3 of the device's own cells only; the other tiers get `nu~` from their owners with the wall
//! exchange. The step reads `nu~` in M of its stencil, so those masked cells are in T1: the
//! 5 x 5 x 5 cells around a cubic ring cell, the full cells of the 3 x 3 x 3 around a node
//! that sees the wall. An upwind step reads its six gradient neighbours, and one of them that
//! is a node of the wall function holds the value C2 of this very step gives it: such a
//! neighbour is in T3 (C2 runs where C3 does).
//!
//! With the k-omega SST model (`docs/spec/turbulence.md` 14.8) every node that sees the wall
//! holds given values, the full cells among them, which the stencils of the cells around read:
//! those of the own masked cells and those of the regular cells the device owns, whose step
//! runs in the collision of the level. Such a node has the values of this step from C2 (the
//! log layer's of its wall function, or what the wall columns gave it), so every one within
//! two cells of a cell the device owns is in T3. The other tiers get `k`, `omega` and `S F2`
//! from their owners with the wall exchange.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use lbm_core::{C, Q};
use rayon::prelude::*;

use super::{CompKernelTable, CompWallSim, EG_FROM, EG_INTO, EG_MIX_FROM, EG_MIX_INTO, FACE_NONE, FACE_PLAIN, SA_K_CURVE};
use crate::sim::{SA_CUBIC, SA_NEAR, SA_QUADRATIC, SA_UPWIND};
use crate::sim::kernel_table::{
    IN_COPY, IN_REGULAR, IN_SUM, KIND_WALL_LAW, KernelTable, NO_SLOT, NO_SURFEL, NO_WALL,
};
use crate::{AxisKind, WallGeometry};

/// The tables of one device's part (`docs/spec/wall_kernel.md` 8.11): the [`KernelTable`] and
/// the [`CompKernelTable`] in the device's slots, the table nodes and the ring cells each in
/// tier order (T0, T3, T1), the links and wall elements the part needs.
#[derive(Clone, Debug, Default)]
pub struct TablePart {
    pub table: KernelTable,
    pub comp: CompKernelTable,
    /// Table node of the whole table of each table node of the part.
    pub node_global: Vec<u32>,
    /// Ring cell of the whole table of each ring cell of the part.
    pub ring_global: Vec<u32>,
    /// Table nodes in T0, and in T0 and T3.
    pub n_own: usize,
    pub n_col: usize,
    /// Ring cells in T0, and in T0 and T3.
    pub ring_own: usize,
    pub ring_col: usize,
    /// Link and wall element of the whole table of each of the part.
    pub link_global: Vec<u32>,
    pub surfel_global: Vec<u32>,
}

impl TablePart {
    /// Masked cells of the part whose state the wall exchange brings from their owners: the
    /// table nodes and ring cells of T3 and T1, as masked cells of the part (table node `i`,
    /// ring cell `n + r`).
    pub fn received(&self) -> Vec<i64> {
        let n = self.node_global.len();
        (self.n_own..n)
            .map(|i| i as i64)
            .chain((self.ring_own..self.ring_global.len()).map(|r| (n + r) as i64))
            .collect()
    }

    /// Masked cells of the part that are its own (T0).
    pub fn owned(&self) -> Vec<i64> {
        let n = self.node_global.len();
        (0..self.n_own).map(|i| i as i64).chain((0..self.ring_own).map(|r| (n + r) as i64)).collect()
    }
}

/// A masked cell of the whole table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Entry {
    Node(usize),
    Ring(usize),
}

/// What a stored-value reference (`patch * 64 + cell` or `-1 - k`) of the whole table points
/// at: a masked cell, or a cell of the level outside the mask.
#[derive(Clone, Copy, Debug)]
enum Target {
    Mask(Entry),
    Level([i64; 3]),
}

// ==================== fast split: begin (amr_pool.md 14.44, C-D73)
/// Indices in a chunk of the closure's work on one thread.
const CLOSURE_CHUNK: usize = 1024;

/// A set of indices below `len` that the threads fill together.
struct Bits {
    words: Vec<AtomicU64>,
    len: usize,
}

impl Bits {
    fn new(len: usize) -> Bits {
        Bits { words: (0..len.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(), len }
    }

    /// Puts `i` in; true when it was not in yet.
    fn set(&self, i: usize) -> bool {
        let (w, m) = (&self.words[i >> 6], 1u64 << (i & 63));
        w.load(Ordering::Relaxed) & m == 0 && w.fetch_or(m, Ordering::Relaxed) & m == 0
    }

    fn get(&self, i: usize) -> bool {
        self.words[i >> 6].load(Ordering::Relaxed) & (1u64 << (i & 63)) != 0
    }

    fn bools(&self) -> Vec<bool> {
        (0..self.len).map(|i| self.get(i)).collect()
    }
}

/// The reads of the stages, closed over the whole table, as the threads find them.
struct Closure {
    c1_t: Bits,
    c1_r: Bits,
    c3_t: Bits,
    c3_r: Bits,
    links: Bits,
    surfels: Bits,
    /// Cells of the level the part reads or writes besides its masked cells.
    level: LevelCells,
}

impl Closure {
    fn c1(&self, e: Entry) {
        match e {
            Entry::Node(i) => self.c1_t.set(i),
            Entry::Ring(r) => self.c1_r.set(r),
        };
    }

    /// C3 of `e`, which goes to `work` when it is new.
    fn c3(&self, e: Entry, work: &mut Vec<Entry>) {
        let fresh = match e {
            Entry::Node(i) => self.c3_t.set(i),
            Entry::Ring(r) => self.c3_r.set(r),
        };
        self.c1(e);
        if fresh {
            work.push(e);
        }
    }

    fn read(&self, target: Target) {
        match target {
            Target::Mask(e) => self.c1(e),
            Target::Level(c) => self.level.insert(c),
        }
    }

    fn done(self) -> Closed {
        Closed {
            c1_t: self.c1_t.bools(),
            c1_r: self.c1_r.bools(),
            c3_t: self.c3_t.bools(),
            c3_r: self.c3_r.bools(),
            links: self.links.bools(),
            surfels: self.surfels.bools(),
            level: self.level,
        }
    }
}

/// The reads of the stages, closed over the whole table.
struct Closed {
    c1_t: Vec<bool>,
    c1_r: Vec<bool>,
    c3_t: Vec<bool>,
    c3_r: Vec<bool>,
    links: Vec<bool>,
    surfels: Vec<bool>,
    level: LevelCells,
}

/// A set of cells of the level that the threads fill together: a bit per cell of the box,
/// and the cells outside it.
struct LevelCells {
    bx: BoxCells,
    bits: Vec<AtomicU64>,
    out: Mutex<BTreeSet<[i64; 3]>>,
}

impl LevelCells {
    fn new(bx: &BoxCells) -> LevelCells {
        LevelCells {
            bx: bx.clone(),
            bits: (0..bx.len().div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            out: Mutex::new(BTreeSet::new()),
        }
    }

    fn insert(&self, c: [i64; 3]) {
        let c = self.bx.canon(c);
        if self.bx.inside(c) {
            let i = self.bx.index(c) as usize;
            let (w, m) = (&self.bits[i >> 6], 1u64 << (i & 63));
            if w.load(Ordering::Relaxed) & m == 0 {
                w.fetch_or(m, Ordering::Relaxed);
            }
        } else {
            self.out.lock().unwrap_or_else(|e| e.into_inner()).insert(c);
        }
    }

    /// `f` on every cell: those of the box in the order of their numbers, then the others.
    fn try_each(&self, mut f: impl FnMut([i64; 3]) -> Result<(), String>) -> Result<(), String> {
        for (w, word) in self.bits.iter().enumerate() {
            let mut b = word.load(Ordering::Relaxed);
            while b != 0 {
                let k = b.trailing_zeros() as usize;
                b &= b - 1;
                f(self.bx.cell_of((64 * w + k) as i64))?;
            }
        }
        for &c in self.out.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            f(c)?;
        }
        Ok(())
    }
}
// ==================== fast split: end

/// The whole table of a stepper (`docs/spec/wall_kernel.md` 8.11) on the cells' own numbering
/// of the box, with the box cells of its table nodes and ring cells: all [`WholeTable::split`]
/// needs, so the stepper may be dropped once the table is taken (the nodes of a band of
/// millions hold far more than the table of its wall nodes).
#[derive(Clone, Debug)]
pub struct WholeTable {
    pub table: KernelTable,
    pub comp: CompKernelTable,
    n: [usize; 3],
    axes: [AxisKind; 3],
    node_cell: Vec<[i64; 3]>,
    ring_cell: Vec<[i64; 3]>,
    // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
    /// The masked cell at every cell of the box, by the cell's number: 0 for none, `1 + i`
    /// for table node `i`, `1 + n + r` for ring cell `r` (made at the first split).
    at: OnceLock<Vec<u32>>,
    // ==================== fast split: end
}

/// The cells of a box of `n` cells on `axes` (the boundary layers of open axes included).
#[derive(Clone)]
struct BoxCells {
    n: [usize; 3],
    axes: [AxisKind; 3],
    lo: [i64; 3],
    hi: [i64; 3],
    ext: [i64; 3],
}

impl BoxCells {
    fn new(n: [usize; 3], axes: [AxisKind; 3]) -> BoxCells {
        let (lo, hi) = WallGeometry::cell_range(n, axes);
        BoxCells { n, axes, lo, hi, ext: std::array::from_fn(|a| hi[a] - lo[a]) }
    }

    fn canon(&self, c: [i64; 3]) -> [i64; 3] {
        std::array::from_fn(|a| match self.axes[a] {
            AxisKind::Periodic => c[a].rem_euclid(self.n[a] as i64),
            AxisKind::Open => c[a],
        })
    }

    fn inside(&self, c: [i64; 3]) -> bool {
        (0..3).all(|a| (self.lo[a]..self.hi[a]).contains(&c[a]))
    }

    /// The cell's own number.
    fn index(&self, c: [i64; 3]) -> i64 {
        let c = self.canon(c);
        ((c[2] - self.lo[2]) * self.ext[1] + (c[1] - self.lo[1])) * self.ext[0] + (c[0] - self.lo[0])
    }

    fn cell_of(&self, s: i64) -> [i64; 3] {
        let e = self.ext;
        [s % e[0] + self.lo[0], (s / e[0]) % e[1] + self.lo[1], s / (e[0] * e[1]) + self.lo[2]]
    }

    /// Cells of the box.
    fn len(&self) -> usize {
        (self.ext[0] * self.ext[1] * self.ext[2]) as usize
    }
}

impl CompWallSim {
    /// The whole table of [`CompWallSim::kernel_table`] on the cells' own numbering, to split
    /// later with [`WholeTable::split`].
    pub fn whole_table(&self) -> Result<WholeTable, String> {
        let geo = self.wall_sim().geometry();
        let bx = BoxCells::new(geo.n, geo.axes);
        let (mut table, mut comp) = self.kernel_table(|c| bx.index(c))?;
        table.shrink_to_fit();
        comp.shrink_to_fit();
        let node_cell = table.node.iter().map(|&b| bx.canon(geo.nodes[b as usize].cell)).collect();
        let ring_cell = comp.ring_node.iter().map(|&b| bx.canon(geo.nodes[b as usize].cell)).collect();
        Ok(WholeTable { table, comp, n: geo.n, axes: geo.axes, node_cell, ring_cell, at: OnceLock::new() })
    }

    /// The tables of one device's part: [`WholeTable::split`] of [`CompWallSim::whole_table`].
    pub fn kernel_table_split(
        &self,
        slot: impl Fn([i64; 3]) -> Option<i64> + Sync,
        own: impl Fn([i64; 3]) -> bool + Sync,
    ) -> Result<TablePart, String> {
        self.whole_table()?.split(slot, own)
    }
}

// ==================== fast split: begin (amr_pool.md 14.44, C-D73)
/// Appends the rows of the table nodes of the chunks `cs` to `pt`, every array on a thread of
/// its own: the starts of a chunk count from its own first entry.
fn join_rows(pt: &mut KernelTable, mut cs: Vec<KernelTable>) {
    fn cat<T: Send>(to: &mut Vec<T>, parts: Vec<Vec<T>>) {
        to.reserve_exact(parts.iter().map(Vec::len).sum());
        for p in parts {
            to.extend(p);
        }
    }
    fn cat_starts(to: &mut Vec<i64>, parts: Vec<Vec<i64>>, mut base: usize, lens: Vec<usize>) {
        to.reserve_exact(parts.iter().map(Vec::len).sum());
        for (p, n) in parts.into_iter().zip(lens) {
            to.extend(p.into_iter().map(|e| e + base as i64));
            base += n;
        }
    }
    macro_rules! parts {
        ($f:ident) => {
            cs.iter_mut().map(|c| std::mem::take(&mut c.$f)).collect::<Vec<_>>()
        };
    }
    let lens = |f: fn(&KernelTable) -> usize| cs.iter().map(f).collect::<Vec<usize>>();
    let ends = [lens(|c| c.in_node.len()), lens(|c| c.col_dir.len()), lens(|c| c.adj_node.len()), lens(|c| c.nd_surfel.len())];
    let bases = [pt.in_node.len(), pt.col_dir.len(), pt.adj_node.len(), pt.nd_surfel.len()];
    let p_node = parts!(node);
    let p_node_slot = parts!(node_slot);
    let p_kind = parts!(kind);
    let p_volume = parts!(volume);
    let p_in_case = parts!(in_case);
    let p_in_node = parts!(in_node);
    let p_in_w = parts!(in_w);
    let p_refl_w = parts!(refl_w);
    let p_out_slot = parts!(out_slot);
    let p_col_dir = parts!(col_dir);
    let p_col_vol = parts!(col_vol);
    let p_col_uw = parts!(col_uw);
    let p_uw_node = parts!(uw_node);
    let p_geom = parts!(geom);
    let p_frame = parts!(frame);
    let p_cap_inv = parts!(cap_inv);
    let p_wall_y = parts!(wall_y);
    let p_area = parts!(area);
    let p_sample_ref = parts!(sample_ref);
    let p_sample_y = parts!(sample_y);
    let p_grad_ref = parts!(grad_ref);
    let p_grad_wall = parts!(grad_wall);
    let p_mass_g = parts!(mass_g);
    let p_mass_vbar = parts!(mass_vbar);
    let p_adj_node = parts!(adj_node);
    let p_adj_h = parts!(adj_h);
    let p_nd_surfel = parts!(nd_surfel);
    let p_nd_dir = parts!(nd_dir);
    let p_nd_vol = parts!(nd_vol);
    let p_node_surfel = parts!(node_surfel);
    let p_node_cell = parts!(node_cell);
    let p_in_start = parts!(in_start);
    let p_col_start = parts!(col_start);
    let p_adj_start = parts!(adj_start);
    let p_nd_start = parts!(nd_start);
    let [e_in, e_col, e_adj, e_nd] = ends;
    let KernelTable { node, node_slot, kind, volume, in_case, in_node, in_w, refl_w, out_slot, col_dir, col_vol, col_uw, uw_node, geom, frame, cap_inv, wall_y, area, sample_ref, sample_y, grad_ref, grad_wall, mass_g, mass_vbar, adj_node, adj_h, nd_surfel, nd_dir, nd_vol, node_surfel, node_cell, in_start, col_start, adj_start, nd_start, .. } = pt;
    rayon::scope(|s| {
        s.spawn(move |_| cat(node, p_node));
        s.spawn(move |_| cat(node_slot, p_node_slot));
        s.spawn(move |_| cat(kind, p_kind));
        s.spawn(move |_| cat(volume, p_volume));
        s.spawn(move |_| cat(in_case, p_in_case));
        s.spawn(move |_| cat(in_node, p_in_node));
        s.spawn(move |_| cat(in_w, p_in_w));
        s.spawn(move |_| cat(refl_w, p_refl_w));
        s.spawn(move |_| cat(out_slot, p_out_slot));
        s.spawn(move |_| cat(col_dir, p_col_dir));
        s.spawn(move |_| cat(col_vol, p_col_vol));
        s.spawn(move |_| cat(col_uw, p_col_uw));
        s.spawn(move |_| cat(uw_node, p_uw_node));
        s.spawn(move |_| cat(geom, p_geom));
        s.spawn(move |_| cat(frame, p_frame));
        s.spawn(move |_| cat(cap_inv, p_cap_inv));
        s.spawn(move |_| cat(wall_y, p_wall_y));
        s.spawn(move |_| cat(area, p_area));
        s.spawn(move |_| cat(sample_ref, p_sample_ref));
        s.spawn(move |_| cat(sample_y, p_sample_y));
        s.spawn(move |_| cat(grad_ref, p_grad_ref));
        s.spawn(move |_| cat(grad_wall, p_grad_wall));
        s.spawn(move |_| cat(mass_g, p_mass_g));
        s.spawn(move |_| cat(mass_vbar, p_mass_vbar));
        s.spawn(move |_| cat(adj_node, p_adj_node));
        s.spawn(move |_| cat(adj_h, p_adj_h));
        s.spawn(move |_| cat(nd_surfel, p_nd_surfel));
        s.spawn(move |_| cat(nd_dir, p_nd_dir));
        s.spawn(move |_| cat(nd_vol, p_nd_vol));
        s.spawn(move |_| cat(node_surfel, p_node_surfel));
        s.spawn(move |_| cat(node_cell, p_node_cell));
        s.spawn(move |_| cat_starts(in_start, p_in_start, bases[0], e_in));
        s.spawn(move |_| cat_starts(col_start, p_col_start, bases[1], e_col));
        s.spawn(move |_| cat_starts(adj_start, p_adj_start, bases[2], e_adj));
        s.spawn(move |_| cat_starts(nd_start, p_nd_start, bases[3], e_nd));
    });
}
// ==================== fast split: end

impl WholeTable {
    /// Table nodes of the whole table.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
    /// [`WholeTable::at`], made at the first call.
    fn entries(&self, bx: &BoxCells) -> Result<&[u32], String> {
        if let Some(at) = self.at.get() {
            return Ok(at);
        }
        let (t, ct) = (&self.table, &self.comp);
        let n = t.len();
        if (n + ct.ring_slot.len()) as u64 >= u64::from(u32::MAX) {
            return Err(format!("{} table nodes and {} ring cells: too many for the cell map", n, ct.ring_slot.len()));
        }
        let cells = bx.len();
        let mut at = vec![0u32; cells];
        let mut put = |s: i64, e: usize| -> Result<(), String> {
            let i = usize::try_from(s).ok().filter(|&i| i < cells).ok_or_else(|| format!("masked cell {s} outside the box of {cells} cells"))?;
            at[i] = 1 + e as u32;
            Ok(())
        };
        for (i, &s) in t.node_slot.iter().enumerate() {
            if s >= 0 {
                put(s, i)?;
            }
        }
        for (r, &s) in ct.ring_slot.iter().enumerate() {
            put(s, n + r)?;
        }
        Ok(self.at.get_or_init(|| at))
    }
    // ==================== fast split: end

    /// True without table nodes.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// The tables of device `d`'s part of the whole table (`docs/spec/wall_kernel.md` 8.11):
    /// `slot` gives the device's patch slot of every cell of the box it holds (its own cells
    /// and their copies), `own` whether the device owns a cell. Every cell the part reads or
    /// writes must have a slot; a part that needs a cell without one is refused (the copies of
    /// the device are too thin for the wall there). The operations of a table node or ring
    /// cell do not depend on its number, and the sums whose order matters keep the order of
    /// the whole table. A part owning every cell is the whole table in `slot`'s slots.
    pub fn split(
        &self,
        slot: impl Fn([i64; 3]) -> Option<i64> + Sync,
        own: impl Fn([i64; 3]) -> bool + Sync,
    ) -> Result<TablePart, String> {
        // ==================== split times: begin (amr_pool.md 14.44)
        let timed = std::env::var_os("LBM_WALL_SPLIT_TIMES").is_some();
        let mut clock = std::time::Instant::now();
        let mut times: Vec<(&str, f64)> = Vec::new();
        let mut lap = |name: &'static str| {
            if timed {
                times.push((name, clock.elapsed().as_secs_f64()));
                clock = std::time::Instant::now();
            }
        };
        // ==================== split times: end
        let bx = BoxCells::new(self.n, self.axes);
        let canon = |c: [i64; 3]| bx.canon(c);
        let inside = |c: [i64; 3]| bx.inside(c);
        let index = |c: [i64; 3]| bx.index(c);
        let cell_of = |s: i64| bx.cell_of(s);
        let (t, ct) = (&self.table, &self.comp);
        let n = t.len();
        let n_ring = ct.ring_slot.len();
        let mut secondary: HashMap<i64, usize> = HashMap::new();
        for (i, &s) in t.node_slot.iter().enumerate() {
            if s < 0 {
                secondary.insert(s, i);
            }
        }
        // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
        // the masked cell at every cell of the box (a ring cell over a table node of the same
        // cell), and `own` and `slot` of every cell of the box, the box's cells shared out
        // among the threads; cells outside the box ask `own` and `slot` themselves
        let at = self.entries(&bx)?;
        let entry = |s: i64| -> Option<Entry> {
            let e = *at.get(usize::try_from(s).ok()?)? as usize;
            match e {
                0 => None,
                e if e <= n => Some(Entry::Node(e - 1)),
                e => Some(Entry::Ring(e - 1 - n)),
            }
        };
        let cells = bx.len();
        let own_bits: Vec<u64> = (0..cells.div_ceil(64))
            .into_par_iter()
            .map(|w| {
                let mut b = 0u64;
                for k in 0..64.min(cells - 64 * w) {
                    if own(bx.cell_of((64 * w + k) as i64)) {
                        b |= 1 << k;
                    }
                }
                b
            })
            .collect();
        const NO_CELL: i64 = i64::MIN;
        let slots: Vec<i64> = (0..cells).into_par_iter().map(|i| slot(bx.cell_of(i as i64)).unwrap_or(NO_CELL)).collect();
        let own = |c: [i64; 3]| -> bool {
            let c = canon(c);
            if inside(c) {
                let i = index(c) as usize;
                (own_bits[i >> 6] >> (i & 63)) & 1 != 0
            } else {
                own(c)
            }
        };
        let slot = |c: [i64; 3]| -> Option<i64> {
            let c = canon(c);
            if inside(c) {
                let v = slots[index(c) as usize];
                (v != NO_CELL).then_some(v)
            } else {
                slot(c)
            }
        };
        // ==================== fast split: end
        let node_cell = &self.node_cell;
        let ring_cell = &self.ring_cell;
        let target = |s: i64| -> Target {
            if s >= 0 {
                match entry(s) {
                    Some(e) => Target::Mask(e),
                    None => Target::Level(cell_of(s)),
                }
            } else {
                Target::Mask(Entry::Node(secondary[&s]))
            }
        };
        let at_cell = |c: [i64; 3]| -> Target {
            let c = canon(c);
            if !inside(c) {
                return Target::Level(c);
            }
            target(index(c))
        };
        // the surfel of each mixing slot
        let mut slot_surfel = vec![0usize; ct.mx_node.len()];
        for s in 0..ct.mx_start.len().saturating_sub(1) {
            for k in ct.mx_start[s]..ct.mx_start[s + 1] {
                slot_surfel[k as usize] = s;
            }
        }
        let own_t: Vec<bool> = node_cell.par_iter().map(|&c| own(c)).collect();
        let own_r: Vec<bool> = ring_cell.par_iter().map(|&c| own(c)).collect();

        if !t.adj_node.is_empty() {
            return Err("the 5.2a mass exchange is not in the compressible kernels".into());
        }
        // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
        // the closure is a union of sets, so its parts run on the threads in any order: a
        // cell's C3 is new to one of them only, which takes it to its work list
        let cl = Closure {
            c1_t: Bits::new(n),
            c1_r: Bits::new(n_ring),
            c3_t: Bits::new(n),
            c3_r: Bits::new(n_ring),
            links: Bits::new(ct.lk_a.len()),
            surfels: Bits::new(t.sf_owner.len()),
            level: LevelCells::new(&bx),
        };
        let mask_entry = |m: i64| -> Entry {
            if (m as usize) < n { Entry::Node(m as usize) } else { Entry::Ring(m as usize - n) }
        };
        let energy_items = |m: usize| {
            for k in ct.eg_start[m]..ct.eg_start[m + 1] {
                let item = ct.eg_item[k as usize];
                let (j, kind) = ((item >> 2) as usize, item & 3);
                if kind == EG_INTO || kind == EG_FROM {
                    cl.links.set(j);
                } else {
                    debug_assert!(kind == EG_MIX_INTO || kind == EG_MIX_FROM);
                    cl.surfels.set(slot_surfel[j]);
                }
            }
        };
        // chunks of `0..len` on the threads, each with its own work list: the lists joined
        let on_threads = |len: usize, f: &(dyn Fn(usize, &mut Vec<Entry>) -> Result<(), String> + Sync)| -> Result<Vec<Entry>, String> {
            let lists: Vec<Vec<Entry>> = (0..len.div_ceil(CLOSURE_CHUNK))
                .into_par_iter()
                .map(|c| {
                    let mut work = Vec::new();
                    for x in c * CLOSURE_CHUNK..len.min((c + 1) * CLOSURE_CHUNK) {
                        f(x, &mut work)?;
                    }
                    Ok(work)
                })
                .collect::<Result<_, String>>()?;
            Ok(lists.concat())
        };
        // the step of nu~ of an own masked cell at `cell` (turbulence.md 9.4): nu~ in M of the
        // cells of its stencil (C1 of the masked ones), and over the six neighbours of an
        // upwind step the value a node of the wall function is given in C2 of this step
        let sa_reads = |cell: [i64; 3], class: u8, full: u32, node: Option<usize>, work: &mut Vec<Entry>| {
            let neighbour = |target: Target, work: &mut Vec<Entry>| match target {
                Target::Mask(e @ Entry::Node(j)) if ct.sa_class[j] <= SA_K_CURVE => cl.c3(e, work),
                other => cl.read(other),
            };
            match class {
                SA_CUBIC => {
                    for d in 0..125i64 {
                        let y = canon([cell[0] + d % 5 - 2, cell[1] + (d / 5) % 5 - 2, cell[2] + d / 25 - 2]);
                        cl.read(at_cell(y));
                        cl.level.insert(y);
                    }
                }
                SA_QUADRATIC | SA_NEAR => {
                    for d in 0..27i64 {
                        if class == SA_NEAR && (full >> d) & 1 == 0 {
                            continue;
                        }
                        let y = canon([cell[0] + d % 3 - 1, cell[1] + (d / 3) % 3 - 1, cell[2] + d / 9 - 1]);
                        cl.read(at_cell(y));
                        cl.level.insert(y);
                    }
                }
                SA_UPWIND => match node {
                    Some(x) => {
                        for k in 0..6 {
                            if t.grad_wall[x][k] == NO_WALL {
                                neighbour(target(t.grad_ref[x][k]), work);
                            }
                        }
                    }
                    None => {
                        for k in 0..6 {
                            let mut y = cell;
                            y[k / 2] += if k % 2 == 0 { -1 } else { 1 };
                            neighbour(at_cell(y), work);
                            cl.level.insert(canon(y));
                        }
                    }
                },
                _ => {}
            }
        };
        lap("maps and owners");
        // T0: the own table nodes (C4 to C7) and ring cells (C6 faces, C7)
        let mut work = on_threads(n, &|x, work| {
            if !own_t[x] {
                return Ok(());
            }
            cl.c3(Entry::Node(x), work);
            for q in 0..Q {
                let k = x * Q + q;
                let (e0, e1) = (t.in_start[k] as usize, t.in_start[k + 1] as usize);
                match t.in_case[k] {
                    IN_COPY | IN_SUM => {
                        for e in e0..e1 {
                            cl.c3(Entry::Node(t.in_node[e] as usize), work);
                        }
                    }
                    IN_REGULAR => {
                        // the ring cell that pushed it in the step's C3
                        let from: [i64; 3] = std::array::from_fn(|a| node_cell[x][a] - i64::from(C[q][a]));
                        match at_cell(from) {
                            Target::Mask(e @ Entry::Ring(_)) => cl.c3(e, work),
                            other => {
                                return Err(format!(
                                    "table node {x}, direction {q}: gathers from {other:?}, not a ring cell"
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
            for e in t.nd_start[x]..t.nd_start[x + 1] {
                cl.surfels.set(t.nd_surfel[e as usize] as usize);
            }
            if t.node_surfel[x] != NO_SURFEL {
                cl.surfels.set(t.node_surfel[x] as usize);
            }
            energy_items(x);
            if ct.sa {
                sa_reads(node_cell[x], ct.sa_class[x], ct.sa_full[x], Some(x), work);
            }
            Ok(())
        })?;
        work.extend(on_threads(n_ring, &|r, work| {
            if !own_r[r] {
                return Ok(());
            }
            cl.c3(Entry::Ring(r), work);
            let x = ring_cell[r];
            for axis in 0..3 {
                // the +face reads the post-collision values the cell and its neighbour pushed
                if ct.ring_face[r][axis] != FACE_NONE {
                    let mut y = x;
                    y[axis] += 1;
                    match at_cell(y) {
                        Target::Mask(e @ Entry::Ring(_)) => cl.c3(e, work),
                        Target::Mask(e) => cl.c1(e),
                        Target::Level(c) => cl.level.insert(c),
                    }
                    for d in 0..27i64 {
                        let off = [d % 3 - 1, (d / 3) % 3 - 1, d / 9 - 1];
                        cl.level.insert(canon(std::array::from_fn(|a| y[a] + off[a])));
                    }
                }
                // C7: the -face is the neighbour's +face
                let mut z = x;
                z[axis] -= 1;
                cl.level.insert(canon(z));
            }
            energy_items(n + r);
            if ct.sa {
                sa_reads(x, ct.sa_ring[r], 0x7FF_FFFF, None, work);
            }
            Ok(())
        })?);
        lap("own nodes and rings");
        // the regular cells the device owns read M within two cells of theirs
        let near_own = |c: [i64; 3]| {
            (0..125i64).any(|d| {
                let off = [d % 5 - 2, (d / 5) % 5 - 2, d / 25 - 2];
                own(canon(std::array::from_fn(|a| c[a] + off[a])))
            })
        };
        // k-omega SST: the given values of a node there are those of this step's C2, and the
        // stencils of the model's step read them (turbulence.md 14.8)
        let given = |x: usize| ct.sst && ct.sa_class[x] <= SA_K_CURVE;
        work.extend(on_threads(n, &|x, work| {
            if !own_t[x] && near_own(node_cell[x]) {
                if given(x) {
                    cl.c3(Entry::Node(x), work);
                } else {
                    cl.c1(Entry::Node(x));
                }
            }
            Ok(())
        })?);
        (0..n_ring).into_par_iter().for_each(|r| {
            if !own_r[r] && near_own(ring_cell[r]) {
                cl.c1(Entry::Ring(r));
            }
        });
        lap("near own");
        // the links of T0: both ends collide (post-collision values, nu_t), M behind and ahead
        work.extend(on_threads(ct.lk_a.len(), &|l, work| {
            if !cl.links.get(l) {
                return Ok(());
            }
            cl.c3(mask_entry(ct.lk_a[l]), work);
            cl.c3(mask_entry(ct.lk_b[l]), work);
            for k in ct.lk_bh_start[l]..ct.lk_bh_start[l + 1] {
                cl.read(target(ct.lk_bh_ref[k as usize]));
            }
            for k in ct.lk_ah_start[l]..ct.lk_ah_start[l + 1] {
                cl.read(target(ct.lk_ah_ref[k as usize]));
            }
            Ok(())
        })?);
        // the wall elements: their overlaps collide, the owner has its wall function (C2 runs
        // where C3 does), the mixing nodes have M
        work.extend(on_threads(t.sf_owner.len(), &|s, work| {
            if !cl.surfels.get(s) {
                return Ok(());
            }
            for e in t.sf_start[s]..t.sf_start[s + 1] {
                cl.c3(Entry::Node(t.sf_node[e as usize] as usize), work);
            }
            cl.c3(Entry::Node(t.sf_owner[s] as usize), work);
            if s + 1 < ct.mx_start.len() {
                for k in ct.mx_start[s]..ct.mx_start[s + 1] {
                    cl.c1(Entry::Node(ct.mx_node[k as usize] as usize));
                }
            }
            Ok(())
        })?);
        lap("links and surfels");
        // the collisions read M around them (and the wall function its sampling node); they
        // ask no C3 of other cells, so the list is done in one pass
        work.par_iter().for_each(|&e| match e {
            Entry::Node(y) => {
                for k in 0..6 {
                    if t.grad_wall[y][k] == NO_WALL {
                        cl.read(target(t.grad_ref[y][k]));
                    }
                }
                if t.kind[y] & KIND_WALL_LAW != 0 {
                    cl.read(target(t.sample_ref[y]));
                }
                for q in 0..Q {
                    let s = t.out_slot[y * Q + q];
                    if s != NO_SLOT {
                        cl.level.insert(cell_of(s));
                    }
                }
            }
            Entry::Ring(r) => {
                // the gradients and the push: the 26 neighbours
                for d in 0..27i64 {
                    let off = [d % 3 - 1, (d / 3) % 3 - 1, d / 9 - 1];
                    if off == [0, 0, 0] {
                        continue;
                    }
                    let c: [i64; 3] = std::array::from_fn(|a| ring_cell[r][a] + off[a]);
                    cl.read(at_cell(c));
                    cl.level.insert(canon(c));
                }
            }
        });
        // the ring cells read their F from the slots of their neighbours (AA)
        (0..n_ring).into_par_iter().for_each(|r| {
            if cl.c1_r.get(r) {
                for d in 0..27i64 {
                    let off = [d % 3 - 1, (d / 3) % 3 - 1, d / 9 - 1];
                    cl.level.insert(canon(std::array::from_fn(|a| ring_cell[r][a] + off[a])));
                }
            }
        });
        let cl = cl.done();
        // ==================== fast split: end

        lap("work list and ring reads");
        // tiers
        let tier = |own: bool, c3: bool, c1: bool| -> Option<u8> {
            if own {
                Some(0)
            } else if c3 {
                Some(1)
            } else if c1 {
                Some(2)
            } else {
                None
            }
        };
        let mut nodes: Vec<(u8, usize)> = (0..n)
            .filter_map(|i| tier(own_t[i], cl.c3_t[i], cl.c1_t[i]).map(|k| (k, i)))
            .collect();
        nodes.sort_unstable();
        let mut rings: Vec<(u8, usize)> = (0..n_ring)
            .filter_map(|r| tier(own_r[r], cl.c3_r[r], cl.c1_r[r]).map(|k| (k, r)))
            .collect();
        rings.sort_unstable();
        let count = |v: &[(u8, usize)], k: u8| v.iter().filter(|x| x.0 <= k).count();
        let (n_own, n_col) = (count(&nodes, 0), count(&nodes, 1));
        let (ring_own, ring_col) = (count(&rings, 0), count(&rings, 1));

        lap("tiers");
        // every cell the part touches has a slot on the device
        let dev = |c: [i64; 3], what: &dyn Fn() -> String| -> Result<i64, String> {
            slot(c).ok_or_else(|| {
                format!(
                    "cell {c:?} ({}): the device has no slot for it; the wall needs its own cells' neighbours to 4 cells (wall_kernel.md 8.11)",
                    what()
                )
            })
        };
        for &(_, i) in &nodes {
            dev(node_cell[i], &|| format!("table node {i}"))?;
        }
        for &(_, r) in &rings {
            dev(ring_cell[r], &|| format!("ring cell {r}"))?;
        }
        cl.level.try_each(|c| dev(c, &|| "read or written by the wall stages".into()).map(|_| ()))?;

        lap("slot checks");
        // the part's numbering
        let mut loc_t = vec![-1i64; n];
        for (k, &(_, i)) in nodes.iter().enumerate() {
            loc_t[i] = k as i64;
        }
        let mut loc_r = vec![-1i64; n_ring];
        for (k, &(_, r)) in rings.iter().enumerate() {
            loc_r[r] = k as i64;
        }
        let pn = nodes.len();
        let mut n_sec = 0i64;
        let mut sec_of = vec![0i64; n];
        for &(_, i) in &nodes {
            if t.node_slot[i] < 0 {
                sec_of[i] = -1 - n_sec;
                n_sec += 1;
            }
        }
        let link_list: Vec<usize> = (0..cl.links.len()).filter(|&l| cl.links[l]).collect();
        let surf_list: Vec<usize> = (0..cl.surfels.len()).filter(|&s| cl.surfels[s]).collect();
        let mut loc_l = vec![-1i64; cl.links.len()];
        for (k, &l) in link_list.iter().enumerate() {
            loc_l[l] = k as i64;
        }
        let mut loc_s = vec![-1i64; cl.surfels.len()];
        for (k, &s) in surf_list.iter().enumerate() {
            loc_s[s] = k as i64;
        }
        // a stored-value reference in the device's slots: a reference of a stage the part runs
        // is always there; one of a stage it does not run (T3 and T1 cells' gathers, T1 cells'
        // collisions) may point outside the part and becomes the cell's own
        let mref = |s: i64, own_ref: i64| -> i64 {
            match target(s) {
                Target::Mask(Entry::Node(i)) if loc_t[i] >= 0 => {
                    if t.node_slot[i] >= 0 { slot(node_cell[i]).unwrap_or(own_ref) } else { sec_of[i] }
                }
                Target::Mask(Entry::Node(_)) => own_ref,
                Target::Mask(Entry::Ring(r)) => slot(ring_cell[r]).unwrap_or(own_ref),
                Target::Level(c) => slot(c).unwrap_or(own_ref),
            }
        };
        let node_ref = |i: usize| -> i64 {
            if t.node_slot[i] >= 0 { slot(node_cell[i]).expect("checked") } else { sec_of[i] }
        };
        lap("numbering");
        let mut pt = KernelTable {
            n_secondary: n_sec as usize,
            law: t.law,
            use_gradient: t.use_gradient,
            uw: t.uw.clone(),
            ..KernelTable::default()
        };
        pt.storage = vec![-1; t.storage.len()];
        pt.table_of = vec![-1; t.table_of.len()];
        pt.in_start.push(0);
        pt.col_start.push(0);
        pt.adj_start.push(0);
        pt.nd_start.push(0);
        pt.sf_start.push(0);
        // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
        // the rows of the part's table nodes in chunks on the threads, joined in their order;
        // a chunk's starts count from its own first entry
        const CHUNK: usize = 4096;
        let chunks: Vec<(KernelTable, i64)> = nodes
            .par_chunks(CHUNK)
            .enumerate()
            .map(|(ci, chunk)| {
                let mut pt = KernelTable::default();
                let ins: usize = chunk.iter().map(|&(_, i)| (t.in_start[(i + 1) * Q] - t.in_start[i * Q]) as usize).sum();
                pt.in_node.reserve_exact(ins);
                pt.in_w.reserve_exact(ins);
                pt.in_case.reserve_exact(chunk.len() * Q);
                pt.in_start.reserve_exact(chunk.len() * Q);
                pt.refl_w.reserve_exact(chunk.len() * Q);
                pt.out_slot.reserve_exact(chunk.len() * Q);
                let mut max_slot = -1i64;
                for (j, &(tk, i)) in chunk.iter().enumerate() {
                    let k = ci * CHUNK + j;
                    let own_ref = node_ref(i);
                    if own_ref >= 0 {
                        max_slot = max_slot.max(own_ref);
                    }
                    pt.node.push(t.node[i]);
                    pt.node_slot.push(own_ref);
                    pt.kind.push(t.kind[i]);
                    pt.volume.push(t.volume[i]);
                    let gathers = tk == 0;
                    for q in 0..Q {
                        let kq = i * Q + q;
                        pt.in_case.push(t.in_case[kq]);
                        for e in t.in_start[kq] as usize..t.in_start[kq + 1] as usize {
                            let from = loc_t[t.in_node[e] as usize];
                            debug_assert!(from >= 0 || !gathers, "the senders of an own node are in the part");
                            pt.in_node.push(if from >= 0 { from } else { k as i64 });
                            pt.in_w.push(t.in_w[e]);
                        }
                        pt.in_start.push(pt.in_node.len() as i64);
                        pt.refl_w.push(t.refl_w[kq]);
                        let os = t.out_slot[kq];
                        pt.out_slot.push(if os == NO_SLOT || tk == 2 {
                            NO_SLOT
                        } else {
                            let s = slot(cell_of(os)).expect("checked");
                            max_slot = max_slot.max(s);
                            s
                        });
                    }
                    for e in t.col_start[i] as usize..t.col_start[i + 1] as usize {
                        pt.col_dir.push(t.col_dir[e]);
                        pt.col_vol.push(t.col_vol[e]);
                        pt.col_uw.push(t.col_uw[e]);
                    }
                    pt.col_start.push(pt.col_dir.len() as i64);
                    pt.uw_node.push(t.uw_node[i]);
                    pt.geom.push(t.geom[i]);
                    pt.frame.push(t.frame[i]);
                    pt.cap_inv.push(t.cap_inv[i]);
                    pt.wall_y.push(t.wall_y[i]);
                    pt.area.push(t.area[i]);
                    pt.sample_ref.push(mref(t.sample_ref[i], own_ref));
                    pt.sample_y.push(t.sample_y[i]);
                    let mut gr = t.grad_ref[i];
                    for k6 in 0..6 {
                        if t.grad_wall[i][k6] == NO_WALL {
                            gr[k6] = mref(gr[k6], own_ref);
                        }
                    }
                    pt.grad_ref.push(gr);
                    pt.grad_wall.push(t.grad_wall[i]);
                    pt.mass_g.push(t.mass_g[i]);
                    pt.mass_vbar.push(t.mass_vbar[i]);
                    pt.adj_start.push(0);
                    if gathers {
                        for e in t.nd_start[i] as usize..t.nd_start[i + 1] as usize {
                            pt.nd_surfel.push(loc_s[t.nd_surfel[e] as usize]);
                            pt.nd_dir.push(t.nd_dir[e]);
                            pt.nd_vol.push(t.nd_vol[e]);
                        }
                    }
                    pt.nd_start.push(pt.nd_surfel.len() as i64);
                    let s = t.node_surfel[i];
                    pt.node_surfel.push(if s == NO_SURFEL { NO_SURFEL } else { loc_s[s as usize].max(-1) });
                    pt.node_cell.extend_from_slice(&t.node_cell[3 * i..3 * i + 3]);
                }
                (pt, max_slot)
            })
            .collect();
        lap("node rows on threads");
        let mut max_slot = chunks.iter().map(|c| c.1).max().unwrap_or(-1);
        join_rows(&mut pt, chunks.into_iter().map(|c| c.0).collect());
        for (k, &(_, i)) in nodes.iter().enumerate() {
            let b = t.node[i] as usize;
            pt.table_of[b] = k as i64;
            pt.storage[b] = pt.node_slot[k];
        }
        // ==================== fast split: end
        lap("node rows");
        for &s in &surf_list {
            pt.sf_owner.push(loc_t[t.sf_owner[s] as usize]);
            pt.sf_normal.push(t.sf_normal[s]);
            pt.sf_area.push(t.sf_area[s]);
            for e in t.sf_start[s] as usize..t.sf_start[s + 1] as usize {
                pt.sf_node.push(loc_t[t.sf_node[e] as usize]);
                pt.sf_dir.push(t.sf_dir[e]);
                pt.sf_vol.push(t.sf_vol[e]);
            }
            pt.sf_start.push(pt.sf_node.len() as i64);
        }

        lap("surfel rows");
        // the compressible part
        let mut pc = CompKernelTable::default();
        for &(_, r) in &rings {
            let s = slot(ring_cell[r]).expect("checked");
            max_slot = max_slot.max(s);
            pc.ring_node.push(ct.ring_node[r]);
            pc.ring_slot.push(s);
            pc.ring_cell.extend_from_slice(&ct.ring_cell[3 * r..3 * r + 3]);
            let mut codes = ct.ring_face[r];
            for code in codes.iter_mut() {
                if *code >= 0 {
                    let f = *code as usize;
                    *code = pc.mf_keep.len() as i64;
                    pc.mf_keep.push(ct.mf_keep[f]);
                    pc.mf_excl.push(ct.mf_excl[f]);
                }
            }
            debug_assert!(codes.iter().all(|&c| c >= 0 || c == FACE_NONE || c == FACE_PLAIN));
            pc.ring_face.push(codes);
        }
        // the model's classes of the part's masked cells, in its order
        if ct.sa {
            pc.sa = true;
            pc.sst = ct.sst;
            pc.sa_class = nodes.iter().map(|&(_, i)| ct.sa_class[i]).collect();
            pc.sa_dist = nodes.iter().map(|&(_, i)| ct.sa_dist[i]).collect();
            pc.sa_full = nodes.iter().map(|&(_, i)| ct.sa_full[i]).collect();
            pc.sa_ring = rings.iter().map(|&(_, r)| ct.sa_ring[r]).collect();
        }
        lap("ring rows");
        let loc_mask = |m: i64| -> i64 {
            match mask_entry(m) {
                Entry::Node(i) => loc_t[i],
                Entry::Ring(r) => {
                    if loc_r[r] < 0 { -1 } else { pn as i64 + loc_r[r] }
                }
            }
        };
        // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
        // every array of the links on the threads, in the order of the part's links
        let own_ref_of = |l: usize| match mask_entry(ct.lk_a[l]) {
            Entry::Node(i) => node_ref(i),
            Entry::Ring(r) => slot(ring_cell[r]).expect("checked"),
        };
        let ends = |e: &dyn Fn(usize) -> std::ops::Range<usize>| -> Vec<i64> {
            std::iter::once(0)
                .chain(link_list.iter().scan(0i64, |at, &l| {
                    *at += e(l).len() as i64;
                    Some(*at)
                }))
                .collect()
        };
        let bh = |l: usize| ct.lk_bh_start[l] as usize..ct.lk_bh_start[l + 1] as usize;
        let ah = |l: usize| ct.lk_ah_start[l] as usize..ct.lk_ah_start[l + 1] as usize;
        let (mref, own_ref_of) = (&mref, &own_ref_of);
        pc.lk_a = link_list.par_iter().map(|&l| loc_mask(ct.lk_a[l])).collect();
        pc.lk_b = link_list.par_iter().map(|&l| loc_mask(ct.lk_b[l])).collect();
        debug_assert!(pc.lk_a.iter().chain(&pc.lk_b).all(|&x| x >= 0), "the ends of a needed link are in T3");
        pc.lk_q = link_list.iter().map(|&l| ct.lk_q[l]).collect();
        pc.lk_o = link_list.iter().map(|&l| ct.lk_o[l]).collect();
        pc.lk_bh_ref = link_list
            .par_iter()
            .flat_map_iter(|&l| {
                let o = own_ref_of(l);
                bh(l).map(move |k| mref(ct.lk_bh_ref[k], o))
            })
            .collect();
        pc.lk_bh_w = link_list.par_iter().flat_map_iter(|&l| ct.lk_bh_w[bh(l)].iter().copied()).collect();
        pc.lk_bh_start = ends(&bh);
        pc.lk_ah_ref = link_list
            .par_iter()
            .flat_map_iter(|&l| {
                let o = own_ref_of(l);
                ah(l).map(move |k| mref(ct.lk_ah_ref[k], o))
            })
            .collect();
        pc.lk_ah_w = link_list.par_iter().flat_map_iter(|&l| ct.lk_ah_w[ah(l)].iter().copied()).collect();
        pc.lk_ah_start = ends(&ah);
        // ==================== fast split: end
        lap("link rows");
        // mixing slots: the part's surfels in order, each with all its slots
        let mut loc_slot = vec![-1i64; ct.mx_node.len()];
        pc.mx_start.push(0);
        if ct.mx_start.len() > 1 {
            for &s in &surf_list {
                for k in ct.mx_start[s] as usize..ct.mx_start[s + 1] as usize {
                    loc_slot[k] = pc.mx_node.len() as i64;
                    pc.mx_node.push(loc_t[ct.mx_node[k] as usize]);
                }
                pc.mx_start.push(pc.mx_node.len() as i64);
            }
            // the slot of every overlap of the part's surfels, in entry order
            for &s in &surf_list {
                for e in t.sf_start[s] as usize..t.sf_start[s + 1] as usize {
                    pc.sf_slot.push(loc_slot[ct.sf_slot[e] as usize]);
                }
            }
        }
        lap("mixing rows");
        // energy lists: the own cells' items in the part's numbering, empty for the others
        pc.eg_start.push(0);
        let push_items = |pc: &mut CompKernelTable, m: usize| {
            for k in ct.eg_start[m]..ct.eg_start[m + 1] {
                let item = ct.eg_item[k as usize];
                let (j, kind) = ((item >> 2) as usize, item & 3);
                let lj = if kind == EG_INTO || kind == EG_FROM { loc_l[j] } else { loc_slot[j] };
                debug_assert!(lj >= 0, "an item of an own cell is in the part");
                pc.eg_item.push(4 * lj + kind);
            }
            pc.eg_start.push(pc.eg_item.len() as i64);
        };
        for (k, &(_, i)) in nodes.iter().enumerate() {
            if k < n_own {
                push_items(&mut pc, i);
            } else {
                pc.eg_start.push(pc.eg_item.len() as i64);
            }
        }
        for (k, &(_, r)) in rings.iter().enumerate() {
            if k < ring_own {
                push_items(&mut pc, n + r);
            } else {
                pc.eg_start.push(pc.eg_item.len() as i64);
            }
        }
        lap("energy rows");
        // the wall mask on the device: the part's first nodes and ring cells, and every cell
        // without fluid the device holds
        let mut bits: Vec<i64> = pt.node_slot.iter().copied().filter(|&s| s >= 0).collect();
        bits.extend_from_slice(&pc.ring_slot);
        for (p, &word) in ct.mask.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let c = w.trailing_zeros() as i64;
                w &= w - 1;
                let s = 64 * p as i64 + c;
                if entry(s).is_some() {
                    continue;
                }
                if let Some(d) = slot(cell_of(s)) {
                    bits.push(d);
                }
            }
        }
        let last = bits.iter().copied().max().unwrap_or(-1).max(max_slot);
        pc.mask = vec![0u64; ((last + 64) / 64) as usize];
        for s in bits {
            pc.mask[(s >> 6) as usize] |= 1u64 << (s & 63);
        }
        pt.n_patches = pc.mask.len();
        // ==================== split times: begin (amr_pool.md 14.44)
        lap("mask");
        drop(lap);
        if timed {
            let line: Vec<String> = times.iter().map(|(n, t)| format!("{n} {t:.2}")).collect();
            eprintln!("WholeTable::split ({} own nodes of {n}): {}", n_own, line.join(", "));
        }
        // ==================== split times: end
        Ok(TablePart {
            table: pt,
            comp: pc,
            node_global: nodes.iter().map(|&(_, i)| i as u32).collect(),
            ring_global: rings.iter().map(|&(_, r)| r as u32).collect(),
            n_own,
            n_col,
            ring_own,
            ring_col,
            link_global: link_list.iter().map(|&l| l as u32).collect(),
            surfel_global: surf_list.iter().map(|&s| s as u32).collect(),
        })
    }
}

/// The rows device `from` sends device `to` in the wall exchange (`docs/spec/wall_kernel.md`
/// 8.11): the masked cells of `to`'s part that `from` owns, table nodes first, each kind in the
/// order of the whole table, as masked cells of the sender's part and of the receiver's (table
/// node `i`, ring cell `n + r` of each part). The first `nodes` of each list are table nodes:
/// they carry F, A and E, the ring cells A and E (their F is the level's); with the
/// Spalart-Allmaras model both carry `nu~` too.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WallLink {
    pub from: u32,
    pub to: u32,
    pub nodes: usize,
    pub send: Vec<i64>,
    pub recv: Vec<i64>,
}

/// The wall exchange between the parts of a table (device `d` holds `parts[d]`): one link for
/// every pair whose receiver needs cells the sender owns, by sender then receiver. Refuses a
/// cell that no part or several parts own.
pub fn wall_exchange(parts: &[TablePart]) -> Result<Vec<WallLink>, String> {
    // owner and place in the owner's part of every owned cell of the whole table
    let mut node_owner: HashMap<u32, (u32, i64)> = HashMap::new();
    let mut ring_owner: HashMap<u32, (u32, i64)> = HashMap::new();
    for (d, p) in parts.iter().enumerate() {
        let n = p.node_global.len() as i64;
        for (k, &g) in p.node_global[..p.n_own].iter().enumerate() {
            if node_owner.insert(g, (d as u32, k as i64)).is_some() {
                return Err(format!("table node {g}: owned by several parts"));
            }
        }
        for (k, &g) in p.ring_global[..p.ring_own].iter().enumerate() {
            if ring_owner.insert(g, (d as u32, n + k as i64)).is_some() {
                return Err(format!("ring cell {g}: owned by several parts"));
            }
        }
    }
    // (from, to) -> (kind, global, sender's cell, receiver's cell)
    let mut pairs: std::collections::BTreeMap<(u32, u32), Vec<(u8, u32, i64, i64)>> = std::collections::BTreeMap::new();
    for (d, p) in parts.iter().enumerate() {
        let n = p.node_global.len() as i64;
        for (k, &g) in p.node_global.iter().enumerate().skip(p.n_own) {
            let &(from, at) = node_owner.get(&g).ok_or_else(|| format!("table node {g}: no part owns it"))?;
            pairs.entry((from, d as u32)).or_default().push((0, g, at, k as i64));
        }
        for (k, &g) in p.ring_global.iter().enumerate().skip(p.ring_own) {
            let &(from, at) = ring_owner.get(&g).ok_or_else(|| format!("ring cell {g}: no part owns it"))?;
            pairs.entry((from, d as u32)).or_default().push((1, g, at, n + k as i64));
        }
    }
    Ok(pairs
        .into_iter()
        .map(|((from, to), mut v)| {
            v.sort_unstable();
            WallLink {
                from,
                to,
                nodes: v.iter().filter(|x| x.0 == 0).count(),
                send: v.iter().map(|x| x.2).collect(),
                recv: v.iter().map(|x| x.3).collect(),
            }
        })
        .collect())
}
