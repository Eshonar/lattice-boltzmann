//! The wall columns a device works on, as tables (`docs/spec/wall_column.md`): made by
//! `lbm-wall`, taken by the kernels of `lbm-kernels` (`lbm_wall_columns_table` of
//! `lbm_wall.h`, which says what the numbers mean).

/// No site: the wall ends there.
pub const NO_SITE: u32 = u32::MAX;
/// Numbers of a site in [`ColumnTable::frame`], of a neighbour in [`ColumnTable::side`], of a
/// cell under a column in [`ColumnTable::share`], and lines of [`ColumnTable::grid`].
pub const FRAME: usize = 13;
pub const SIDE: usize = 8;
pub const SHARE: usize = 3;
pub const GRID: usize = 6;

/// How many of each the arrays of a [`ColumnTable`] hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnCounts {
    pub rows: usize,
    /// Lines of the state of a site ([`ColumnTable::lines`]).
    pub lines: usize,
    pub sites: usize,
    pub cells: usize,
    pub under: usize,
    pub walls: usize,
    pub sides: usize,
    pub tops: usize,
    pub shares: usize,
    pub weights: usize,
    pub entries: usize,
}

/// Sites (columns), cells and shares in the device's own numbers. The lists of owner `i` are
/// the entries `start[i]..start[i + 1]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColumnTable {
    /// Rows of a column, the wall included.
    pub n_rows: usize,
    /// Cells whose values the columns read; the first of them lie under the columns.
    pub n_cells: usize,
    /// Viscosity: 0 fixed kinematic, 1 fixed dynamic, 2 Sutherland's law.
    pub law: i32,
    /// Half of the temperature given up per square of the velocity.
    pub half: f64,
    pub nu: f64,
    pub theta_ref: f64,
    pub suth: f64,
    pub one_s: f64,
    /// `nu~` over `nu` of the stream.
    pub stream: f64,
    /// The turbulence model of the rows: 0 Spalart-Allmaras, 1 k-omega SST.
    pub model: i32,
    /// (k-omega SST) `k` and `omega` of the stream and the floor of the cross diffusion.
    pub ambient: [f64; 3],
    pub grid: Vec<f64>,
    pub frame: Vec<f64>,
    /// Per site: 0 or 1 it gives its cells their velocity, 2 it is only solved, 3 only read.
    pub ring: Vec<u8>,
    pub side_start: Vec<u32>,
    pub side_site: Vec<u32>,
    pub side: Vec<f64>,
    pub top_start: Vec<u32>,
    pub top_cell: Vec<u32>,
    pub top_w: Vec<f64>,
    pub share_start: Vec<u32>,
    pub share_cell: Vec<u32>,
    pub share: Vec<f64>,
    /// Normal and volume of the cells under the columns.
    pub under: Vec<f64>,
    pub first_row: Vec<u32>,
    pub weight_start: Vec<u32>,
    pub weights: Vec<f64>,
    /// The sites over each cell and the shares there, ascending.
    pub entry_start: Vec<u32>,
    pub entry_site: Vec<u32>,
    pub entry_share: Vec<u32>,
    /// Wall nodes that get their stress: the node, and its own site or the cell whose sites
    /// give it.
    pub wall_node: Vec<u32>,
    pub wall_site: Vec<u32>,
    pub wall_cell: Vec<u32>,
}

impl ColumnTable {
    pub fn n_sites(&self) -> usize {
        self.ring.len()
    }
    /// Cells under the columns.
    pub fn n_under(&self) -> usize {
        self.first_row.len()
    }
    pub fn counts(&self) -> ColumnCounts {
        ColumnCounts {
            rows: self.n_rows,
            lines: self.lines(),
            sites: self.n_sites(),
            cells: self.n_cells,
            under: self.n_under(),
            walls: self.wall_node.len(),
            sides: self.side_site.len(),
            tops: self.top_cell.len(),
            shares: self.share_cell.len(),
            weights: self.weights.len(),
            entries: self.entry_site.len(),
        }
    }
    /// Whether the arrays have the lengths their counts ask for.
    pub fn consistent(&self) -> bool {
        let (n, u, w) = (self.n_sites(), self.n_under(), self.wall_node.len());
        let each = [
            (self.grid.len(), GRID * self.n_rows),
            (self.frame.len(), FRAME * n),
            (self.side.len(), SIDE * self.side_site.len()),
            (self.top_w.len(), self.top_cell.len()),
            (self.share.len(), SHARE * self.share_cell.len()),
            (self.under.len(), 4 * u),
            (self.entry_share.len(), self.entry_site.len()),
            (self.wall_site.len(), w),
            (self.wall_cell.len(), w),
        ];
        let starts = [
            (&self.side_start, n, self.side_site.len()),
            (&self.top_start, n, self.top_cell.len()),
            (&self.share_start, n, self.share_cell.len()),
            (&self.weight_start, u, self.weights.len()),
            (&self.entry_start, u, self.entry_site.len()),
        ];
        let ends = |v: &[u32], n: usize, len: usize| v.len() == n + 1 && v[n] as usize == len;
        each.iter().all(|v| v.0 == v.1) && starts.iter().all(|&(v, n, len)| ends(v, n, len))
    }
    /// Lines of the state of a site: the two components of the velocity and `nu~`, or `k` and
    /// `omega`.
    pub fn lines(&self) -> usize {
        if self.model == 1 { 4 } else { 3 }
    }
    /// Numbers of the state of one column.
    pub fn row_len(&self) -> usize {
        self.lines() * self.n_rows
    }
}
