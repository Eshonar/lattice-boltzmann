//! Borrowed views of solver data: the patch list and per-cell buffers in the patch-major
//! layout of `docs/spec/layout.md`. Nothing here owns or copies simulation data.

use lbm_core::{PATCH_CELLS, PATCH_N, cell_coords};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A coordinate axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    /// 0, 1 or 2.
    pub const fn index(self) -> usize {
        match self {
            Axis::X => 0,
            Axis::Y => 1,
            Axis::Z => 2,
        }
    }

    /// `x`, `y` or `z`.
    pub const fn name(self) -> &'static str {
        match self {
            Axis::X => "x",
            Axis::Y => "y",
            Axis::Z => "z",
        }
    }

    /// The two axes spanning a plane normal to this one, as (horizontal, vertical) image
    /// axes: a plane normal to x shows (y, z), normal to y shows (x, z), normal to z
    /// shows (x, y).
    pub const fn in_plane(self) -> (usize, usize) {
        match self {
            Axis::X => (1, 2),
            Axis::Y => (0, 2),
            Axis::Z => (0, 1),
        }
    }
}

/// Position and size of one 4x4x4 patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchGeom {
    /// Coordinates of the corner with the smallest x, y and z.
    pub origin: [f64; 3],
    /// Edge length of a cell.
    pub dx: f64,
    /// Refinement level, 0 being the coarsest.
    pub level: u8,
}

impl PatchGeom {
    /// Edge length of the patch.
    pub fn size(&self) -> f64 {
        self.dx * PATCH_N as f64
    }

    /// Centre of cell `cell` (index `x + 4y + 16z`).
    pub fn cell_center(&self, cell: usize) -> [f64; 3] {
        let c = cell_coords(cell);
        [
            self.origin[0] + (c[0] as f64 + 0.5) * self.dx,
            self.origin[1] + (c[1] as f64 + 0.5) * self.dx,
            self.origin[2] + (c[2] as f64 + 0.5) * self.dx,
        ]
    }
}

/// Problems with the shape of the data handed to a writer.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum FieldError {
    #[error("{what}: expected {expected} elements, got {got}")]
    Length {
        what: String,
        expected: usize,
        got: usize,
    },
    #[error("patch {patch}: cell size {dx} is not a positive finite number")]
    BadCellSize { patch: usize, dx: f64 },
    #[error("patch {patch}: origin is not finite")]
    BadOrigin { patch: usize },
    #[error("field `{name}`: {reason}")]
    BadField { name: String, reason: String },
}

/// Selects cells by flag byte (`docs/spec/layout.md` section 5). `flags` is patch-major:
/// `flags[patch * 64 + cell]`.
#[derive(Clone, Copy)]
pub struct CellMask<'a> {
    flags: &'a [u8],
    skip: [bool; 256],
}

impl<'a> CellMask<'a> {
    /// Skips every cell whose flag satisfies `skip`.
    pub fn new(flags: &'a [u8], skip: impl Fn(u8) -> bool) -> Self {
        let mut table = [false; 256];
        for (value, entry) in table.iter_mut().enumerate() {
            *entry = skip(value as u8);
        }
        Self { flags, skip: table }
    }

    /// Skips inactive cells (flag 255); fluid and solid cells are kept.
    pub fn skip_inactive(flags: &'a [u8]) -> Self {
        Self::new(flags, |f| f == lbm_core::FLAG_INACTIVE)
    }

    /// Keeps fluid cells (flag 0) only.
    pub fn fluid_only(flags: &'a [u8]) -> Self {
        Self::new(flags, |f| f != lbm_core::FLAG_FLUID)
    }

    /// Number of flag bytes.
    pub fn len(&self) -> usize {
        self.flags.len()
    }

    /// True when there are no flag bytes.
    pub fn is_empty(&self) -> bool {
        self.flags.is_empty()
    }

    /// Bit `c` is set when cell `c` of `patch` is kept.
    pub fn kept(&self, patch: usize) -> u64 {
        let cells = &self.flags[patch * PATCH_CELLS..(patch + 1) * PATCH_CELLS];
        let mut bits = 0u64;
        for (c, &flag) in cells.iter().enumerate() {
            bits |= u64::from(!self.skip[flag as usize]) << c;
        }
        bits
    }
}

impl std::fmt::Debug for CellMask<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CellMask")
            .field("cells", &self.flags.len())
            .finish_non_exhaustive()
    }
}

/// A list of patches together with what to leave out.
///
/// Per-cell buffers passed alongside are indexed by the position of the patch in
/// `patches`, so patches that must not appear in the output (ghost layers, coarse patches
/// covered by finer ones) stay in the list and are marked in `hidden` instead.
#[derive(Debug, Clone, Copy)]
pub struct PatchSet<'a> {
    /// All patches of the buffers, in buffer order.
    pub patches: &'a [PatchGeom],
    /// Cells to leave out, by flag.
    pub mask: Option<CellMask<'a>>,
    /// Patches to leave out entirely: `hidden[patch]` is true for those.
    pub hidden: Option<&'a [bool]>,
}

impl<'a> PatchSet<'a> {
    /// All cells of all patches.
    pub fn new(patches: &'a [PatchGeom]) -> Self {
        Self {
            patches,
            mask: None,
            hidden: None,
        }
    }

    /// Leaves out the cells `mask` skips.
    pub fn with_mask(mut self, mask: CellMask<'a>) -> Self {
        self.mask = Some(mask);
        self
    }

    /// Leaves out the patches marked true.
    pub fn with_hidden(mut self, hidden: &'a [bool]) -> Self {
        self.hidden = Some(hidden);
        self
    }

    /// Number of patches.
    pub fn len(&self) -> usize {
        self.patches.len()
    }

    /// True when there are no patches.
    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    /// Checks that the mask and the hidden list match the patch list and that every
    /// patch has a usable position and size.
    pub fn validate(&self) -> Result<(), FieldError> {
        let n = self.patches.len();
        if let Some(mask) = &self.mask
            && mask.len() != n * PATCH_CELLS
        {
            return Err(FieldError::Length {
                what: "cell flags".into(),
                expected: n * PATCH_CELLS,
                got: mask.len(),
            });
        }
        if let Some(hidden) = self.hidden
            && hidden.len() != n
        {
            return Err(FieldError::Length {
                what: "hidden patch list".into(),
                expected: n,
                got: hidden.len(),
            });
        }
        for (patch, geom) in self.patches.iter().enumerate() {
            if !(geom.dx.is_finite() && geom.dx > 0.0) {
                return Err(FieldError::BadCellSize { patch, dx: geom.dx });
            }
            if !geom.origin.iter().all(|v| v.is_finite()) {
                return Err(FieldError::BadOrigin { patch });
            }
        }
        Ok(())
    }

    /// True when the whole patch is left out.
    pub fn is_hidden(&self, patch: usize) -> bool {
        self.hidden.is_some_and(|h| h[patch])
    }

    /// Bit `c` is set when cell `c` of `patch` appears in the output.
    pub fn visible(&self, patch: usize) -> u64 {
        if self.is_hidden(patch) {
            return 0;
        }
        match &self.mask {
            Some(mask) => mask.kept(patch),
            None => u64::MAX,
        }
    }

    /// Bounding box of the patches that are not hidden, or `None` when there are none.
    pub fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        let mut bounds: Option<([f64; 3], [f64; 3])> = None;
        for (patch, geom) in self.patches.iter().enumerate() {
            if self.is_hidden(patch) {
                continue;
            }
            let size = geom.size();
            let (lo, hi) = bounds.get_or_insert((geom.origin, geom.origin));
            for a in 0..3 {
                lo[a] = lo[a].min(geom.origin[a]);
                hi[a] = hi[a].max(geom.origin[a] + size);
            }
        }
        bounds
    }
}

/// Element type and storage of a borrowed buffer.
#[derive(Debug, Clone, Copy)]
pub enum Data<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    U8(&'a [u8]),
    I32(&'a [i32]),
}

impl Data<'_> {
    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Data::F32(d) => d.len(),
            Data::F64(d) => d.len(),
            Data::U8(d) => d.len(),
            Data::I32(d) => d.len(),
        }
    }

    /// True when the buffer has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True for `f32` and `f64`.
    pub fn is_float(&self) -> bool {
        matches!(self, Data::F32(_) | Data::F64(_))
    }

    /// Element `i` converted to `f64`.
    #[inline]
    pub fn get(&self, i: usize) -> f64 {
        match self {
            Data::F32(d) => f64::from(d[i]),
            Data::F64(d) => d[i],
            Data::U8(d) => f64::from(d[i]),
            Data::I32(d) => f64::from(d[i]),
        }
    }
}

macro_rules! impl_data_from {
    ($($t:ty => $variant:ident),*) => {$(
        impl<'a> From<&'a [$t]> for Data<'a> {
            fn from(d: &'a [$t]) -> Self {
                Data::$variant(d)
            }
        }
        impl<'a> From<&'a Vec<$t>> for Data<'a> {
            fn from(d: &'a Vec<$t>) -> Self {
                Data::$variant(d)
            }
        }
    )*};
}
impl_data_from!(f32 => F32, f64 => F64, u8 => U8, i32 => I32);

/// How the values of one patch are found in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// The buffer holds `blocks_per_patch` runs of 64 cells for each patch and component
    /// `k` of the field is run `first_block + k`:
    /// `data[(patch * blocks_per_patch + first_block + k) * 64 + cell]`.
    Blocks {
        blocks_per_patch: usize,
        first_block: usize,
    },
    /// One tuple per patch, shared by its 64 cells: `data[patch * components + k]`.
    PerPatch,
}

/// A per-cell field read straight from a solver buffer.
///
/// The value delivered for a float buffer is `raw * scale + offset`, which converts
/// lattice units to physical units without a temporary array. Integer buffers are
/// delivered unchanged.
#[derive(Debug, Clone, Copy)]
pub struct FieldView<'a> {
    pub data: Data<'a>,
    /// 1 for a scalar, 3 for a vector.
    pub components: usize,
    pub layout: Layout,
    pub scale: f64,
    pub offset: f64,
}

impl<'a> FieldView<'a> {
    /// A scalar with one value per cell: `data[patch * 64 + cell]`.
    pub fn scalar(data: impl Into<Data<'a>>) -> Self {
        Self::blocks(data, 1, 0, 1)
    }

    /// A 3-vector stored as three runs of 64 cells per patch (x, then y, then z):
    /// `data[(patch * 3 + k) * 64 + cell]`.
    pub fn vector(data: impl Into<Data<'a>>) -> Self {
        Self::blocks(data, 3, 0, 3)
    }

    /// `components` consecutive runs starting at `first_block` out of `blocks_per_patch`
    /// runs per patch. The velocity in the macroscopic buffer `M` (four runs per patch:
    /// density deviation, then u) is `blocks(m, 4, 1, 3)`.
    pub fn blocks(
        data: impl Into<Data<'a>>,
        blocks_per_patch: usize,
        first_block: usize,
        components: usize,
    ) -> Self {
        Self {
            data: data.into(),
            components,
            layout: Layout::Blocks {
                blocks_per_patch,
                first_block,
            },
            scale: 1.0,
            offset: 0.0,
        }
    }

    /// One scalar per patch (refinement level, owning device), shown in all its cells.
    pub fn per_patch(data: impl Into<Data<'a>>) -> Self {
        Self {
            data: data.into(),
            components: 1,
            layout: Layout::PerPatch,
            scale: 1.0,
            offset: 0.0,
        }
    }

    /// Delivers `raw * scale + offset` instead of the raw value.
    pub fn scaled(mut self, scale: f64, offset: f64) -> Self {
        self.scale = scale;
        self.offset = offset;
        self
    }

    /// True when values are delivered unchanged.
    pub fn is_identity(&self) -> bool {
        self.scale == 1.0 && self.offset == 0.0
    }

    /// Checks the view against the number of patches it must cover.
    pub fn validate(&self, name: &str, patches: usize) -> Result<(), FieldError> {
        let bad = |reason: String| FieldError::BadField {
            name: name.to_string(),
            reason,
        };
        if self.components != 1 && self.components != 3 {
            return Err(bad(format!(
                "{} components; only scalars (1) and 3-vectors are supported",
                self.components
            )));
        }
        if !self.data.is_float() && !self.is_identity() {
            return Err(bad(
                "scale and offset apply to floating-point buffers only".into()
            ));
        }
        if !(self.scale.is_finite() && self.offset.is_finite()) {
            return Err(bad("scale and offset must be finite".into()));
        }
        let expected = match self.layout {
            Layout::Blocks {
                blocks_per_patch,
                first_block,
            } => {
                if first_block + self.components > blocks_per_patch {
                    return Err(bad(format!(
                        "runs {first_block}..{} do not fit in {blocks_per_patch} runs per patch",
                        first_block + self.components
                    )));
                }
                patches * blocks_per_patch * PATCH_CELLS
            }
            Layout::PerPatch => patches * self.components,
        };
        if self.data.len() != expected {
            return Err(FieldError::Length {
                what: format!("field `{name}`"),
                expected,
                got: self.data.len(),
            });
        }
        Ok(())
    }

    /// Index in the buffer of component `k` of `cell` in `patch`.
    #[inline]
    pub fn index(&self, patch: usize, k: usize, cell: usize) -> usize {
        match self.layout {
            Layout::Blocks {
                blocks_per_patch,
                first_block,
            } => (patch * blocks_per_patch + first_block + k) * PATCH_CELLS + cell,
            Layout::PerPatch => patch * self.components + k,
        }
    }

    /// Delivered value of component `k` of `cell` in `patch`.
    #[inline]
    pub fn value(&self, patch: usize, k: usize, cell: usize) -> f64 {
        let raw = self.data.get(self.index(patch, k, cell));
        if self.data.is_float() {
            raw * self.scale + self.offset
        } else {
            raw
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_bits_follow_the_flags() {
        let mut flags = vec![0u8; 2 * PATCH_CELLS];
        flags[3] = 255;
        flags[5] = 7;
        flags[PATCH_CELLS + 63] = 255;
        let inactive = CellMask::skip_inactive(&flags);
        assert_eq!(inactive.kept(0), !(1u64 << 3));
        assert_eq!(inactive.kept(1), !(1u64 << 63));
        let fluid = CellMask::fluid_only(&flags);
        assert_eq!(fluid.kept(0), !((1u64 << 3) | (1u64 << 5)));
    }

    #[test]
    fn hidden_patches_have_no_visible_cells_and_no_bounds() {
        let patches = [
            PatchGeom {
                origin: [0.0, 0.0, 0.0],
                dx: 0.25,
                level: 0,
            },
            PatchGeom {
                origin: [5.0, 0.0, 0.0],
                dx: 0.25,
                level: 0,
            },
        ];
        let hidden = [false, true];
        let set = PatchSet::new(&patches).with_hidden(&hidden);
        assert_eq!(set.visible(0), u64::MAX);
        assert_eq!(set.visible(1), 0);
        assert_eq!(set.bounds(), Some(([0.0; 3], [1.0; 3])));
    }

    #[test]
    fn views_index_the_documented_layouts() {
        // Macroscopic buffer M: four runs per patch.
        let m: Vec<f64> = (0..2 * 4 * PATCH_CELLS).map(|i| i as f64).collect();
        let velocity = FieldView::blocks(&m, 4, 1, 3);
        velocity.validate("u", 2).unwrap();
        assert_eq!(
            velocity.value(1, 2, 5),
            lbm_core::macro_index(1, 3, 5) as f64
        );
        let density = FieldView::blocks(&m, 4, 0, 1).scaled(2.0, 1.0);
        assert_eq!(
            density.value(1, 0, 9),
            2.0 * lbm_core::macro_index(1, 0, 9) as f64 + 1.0
        );
        let levels = [0u8, 3];
        let level = FieldView::per_patch(&levels[..]);
        level.validate("level", 2).unwrap();
        assert_eq!(level.value(1, 0, 40), 3.0);
    }

    #[test]
    fn views_reject_wrong_lengths_and_scaled_integers() {
        let data = vec![0.0f32; 100];
        let err = FieldView::scalar(&data).validate("rho", 2).unwrap_err();
        assert_eq!(
            err,
            FieldError::Length {
                what: "field `rho`".into(),
                expected: 128,
                got: 100
            }
        );
        let flags = vec![0u8; 64];
        let err = FieldView::scalar(&flags)
            .scaled(2.0, 0.0)
            .validate("flags", 1)
            .unwrap_err();
        assert!(matches!(err, FieldError::BadField { .. }));
    }
}
