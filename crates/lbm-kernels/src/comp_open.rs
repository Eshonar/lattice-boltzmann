//! Open boundaries, absorbing and matched layers of the compressible model in kernel form
//! (`docs/spec/compressible.md` sections 14 and 16.2) on a level of [`crate::comp`].
//!
//! The box of the level is a whole number of patches. Outside every face that is not periodic
//! lies one layer of boundary patches whose cells are all in the wall mask, so the passes of
//! the level skip them ([`PaddedBox`]). The stages of `lbm_comp.h` write what the passes read
//! there: the macroscopic values of two layers of boundary cells, the post-collision values of
//! the first layer and the energy fluxes through the faces on the -side of the box; the layers
//! act on the cells of their band patches.
//!
//! * [`OpenTables`]: the boundary cells, boundary faces, edge and band patches of a box with
//!   its face kinds and layers;
//! * [`CompOpen`]: the tables with the state (time integrals of the matched layer, counters),
//!   the stages on the CPU;
//! * [`GpuCompOpen`]: the same on the device of a [`GpuCompLevel`].
//!
//! One step ([`CompOpen::step`]) follows `lbm_comp::CompSim::step`: macroscopic pass, MACRO;
//! collision pass, SEND_OPEN, BAND, the matched layer's integrals, SEND_SYMMETRY; flux pass,
//! FLUX; energy pass, BAND_ENERGY, TALLY; swap. With fp64 slots the state (F, M, A, E,
//! integrals) has the bits of the reference. The face and layer counters are summed per patch
//! and step, kept per patch, and summed patch after patch in list order when read, so their
//! mass and momentum agree with the reference to the rounding of double-double sums and their
//! energy exactly. The CPU and the GPU give the same bits, the counters included.

use std::ffi::c_void;
use std::ptr::NonNull;

use lbm_core::{NBR, PATCH_CELLS, PATCH_N, nbr_index};

use crate::boxgrid::{AxisBc, UniformBox};
use crate::comp::{CompLayout, CompLevel, CompParams, CompView, GpuCompLevel, RawGpuComp};
use crate::error::{KernelError, check};
use crate::ffi::{NbrIx, PatchIx};
use crate::params::Storage;

/// The six faces `x-, x+, y-, y+, z-, z+`: face `2 axis + side`.
pub const FACES: usize = 6;

/// Face kinds (`lbm_comp_face_kind`).
pub const FACE_PERIODIC: i32 = 0;
pub const FACE_SYMMETRY: i32 = 1;
pub const FACE_VELOCITY: i32 = 2;
pub const FACE_PRESSURE: i32 = 3;
pub const FACE_OUTFLOW: i32 = 4;
pub const FACE_FARFIELD: i32 = 5;

/// Largest strength of the matched band of one axis per cell (spec 14.9).
pub const MATCH_SIGMA_LIMIT: f64 = 0.2;

const EDGE_TALLY: usize = 48;
const EDGE_ENERGY: usize = 12;
const BAND_TALLY: usize = 8;
const PML_VALUES: usize = 15;

const STAGE_MACRO: i32 = 0;
const STAGE_SEND_OPEN: i32 = 1;
const STAGE_SEND_SYMMETRY: i32 = 2;
const STAGE_BAND: i32 = 3;
const STAGE_PML_COPY: i32 = 4;
const STAGE_PML_ADVECT: i32 = 5;
const STAGE_PML_SMOOTH: i32 = 6;
const STAGE_PML_D2: i32 = 7;
const STAGE_PML_FILTER: i32 = 8;
const STAGE_PML_LEAK: i32 = 9;
const STAGE_FLUX: i32 = 10;
const STAGE_BAND_ENERGY: i32 = 11;
const STAGE_TALLY: i32 = 12;

const BUF_EDGE_TALLY: i32 = 0;
const BUF_EDGE_ENERGY: i32 = 1;
const BUF_BAND_TALLY: i32 = 2;
const BUF_BAND_ENERGY: i32 = 3;
const BUF_INTEGRAL: i32 = 4;

/// Condition of one face (`lbm_comp_face`, `lbm_comp::FaceKind`). Fields a kind does not use
/// are ignored.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Face {
    pub kind: i32,
    pub reserved: i32,
    /// Velocity on the face (velocity), velocity of the boundary cells (farfield).
    pub u: [f64; 3],
    /// Velocity: entropy variable `theta / rho^(gamma - 1)` on the face.
    pub a: f64,
    /// Velocity, outflow: outward normal gradient of the density, per cell.
    pub g_rho: f64,
    /// Pressure: pressure `rho theta / 3` on the face.
    pub p: f64,
    /// Pressure, outflow: outward normal gradient of each velocity component, per cell.
    pub g_u: [f64; 3],
    /// Farfield: density of the boundary cells.
    pub rho: f64,
    /// Farfield: temperature ratio of the boundary cells.
    pub theta: f64,
}

impl Face {
    pub fn periodic() -> Self {
        Face::default()
    }

    pub fn symmetry() -> Self {
        Face {
            kind: FACE_SYMMETRY,
            ..Face::default()
        }
    }

    /// Velocity `u` and entropy variable `a` on the face, density gradient `g_rho`.
    pub fn velocity(u: [f64; 3], a: f64, g_rho: f64) -> Self {
        Face {
            kind: FACE_VELOCITY,
            u,
            a,
            g_rho,
            ..Face::default()
        }
    }

    /// Pressure `p` on the face, velocity gradient `g_u`.
    pub fn pressure(p: f64, g_u: [f64; 3]) -> Self {
        Face {
            kind: FACE_PRESSURE,
            p,
            g_u,
            ..Face::default()
        }
    }

    /// Free outflow with density and velocity gradients.
    pub fn outflow(g_rho: f64, g_u: [f64; 3]) -> Self {
        Face {
            kind: FACE_OUTFLOW,
            g_rho,
            g_u,
            ..Face::default()
        }
    }

    /// The boundary cells hold density `rho`, velocity `u` and temperature ratio `theta`.
    pub fn farfield(rho: f64, u: [f64; 3], theta: f64) -> Self {
        Face {
            kind: FACE_FARFIELD,
            u,
            rho,
            theta,
            ..Face::default()
        }
    }

    pub fn is_periodic(&self) -> bool {
        self.kind == FACE_PERIODIC
    }

    /// True for the faces that let fluid in or out (all but periodic and symmetry).
    pub fn is_open(&self) -> bool {
        self.kind >= FACE_VELOCITY
    }

    /// Rank in the ownership of edges and corners: velocity > farfield > pressure > outflow >
    /// symmetry (`lbm_comp::FaceKind::rank`).
    pub fn rank(&self) -> u8 {
        match self.kind {
            FACE_VELOCITY => 4,
            FACE_FARFIELD => 3,
            FACE_PRESSURE => 2,
            FACE_OUTFLOW => 1,
            _ => 0,
        }
    }
}

/// The given values of a step (`lbm_comp_open_params`): the faces, and the target states
/// `(rho, u_x, u_y, u_z, theta)` of the absorbing and of the matched layers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenParams {
    pub face: [Face; FACES],
    pub absorb_target: [f64; 5],
    pub match_target: [f64; 5],
}

impl OpenParams {
    /// The faces, with both targets at rest with density 1 and temperature ratio 1.
    pub fn new(face: [Face; FACES]) -> Self {
        OpenParams {
            face,
            absorb_target: target(1.0, [0.0; 3], 1.0),
            match_target: target(1.0, [0.0; 3], 1.0),
        }
    }
}

/// A target state as the parameters hold it.
pub fn target(rho: f64, u: [f64; 3], theta: f64) -> [f64; 5] {
    [rho, u[0], u[1], u[2], theta]
}

/// A band in front of one face (`lbm_comp::AbsorbingLayer`): absorbing (spec 14.8) or
/// matched (spec 14.9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// The face the band lies in front of (`x-, x+, y-, y+, z-, z+`).
    pub face: usize,
    /// Thickness in cells, from the face.
    pub thickness: f64,
    /// Strength per step at the face.
    pub sigma_max: f64,
}

impl Layer {
    /// Strength at a cell whose centre lies `d` cells from the face: `sigma_max s(1 - d /
    /// thickness)` with `s(xi) = 10 xi^3 - 15 xi^4 + 6 xi^5`, operation by operation as
    /// `lbm_comp::AbsorbingLayer::sigma_at`.
    pub fn sigma_at(&self, d: f64) -> f64 {
        let xi = 1.0 - d / self.thickness;
        let s = if xi <= 0.0 {
            0.0
        } else if xi >= 1.0 {
            1.0
        } else {
            xi * xi * xi * (10.0 + xi * (6.0 * xi - 15.0))
        };
        self.sigma_max * s
    }

    /// Distance of the centre of cell `c` (along the layer's axis) from the face, for a box of
    /// `n` cells along that axis.
    fn distance(&self, c: usize, n: usize) -> f64 {
        if self.face % 2 == 0 {
            c as f64 + 0.5
        } else {
            (n - c) as f64 - 0.5
        }
    }

    fn check(&self, what: &str) -> Result<(), KernelError> {
        if self.face >= FACES
            || !(self.thickness > 0.0 && self.thickness.is_finite())
            || !(self.sigma_max >= 0.0 && self.sigma_max.is_finite())
        {
            return Err(KernelError::invalid(format!("{what} layer {self:?}")));
        }
        Ok(())
    }
}

/// A boundary cell (`lbm_comp_ghost`, spec 14.1).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryCell {
    pub patch: PatchIx,
    pub image_patch: PatchIx,
    pub cell: u32,
    pub image_cell: u32,
    /// The face whose rule sets the state.
    pub owner: u8,
    /// Layer along the owner's normal: 1 or 2.
    pub layer: u8,
    /// Bit `a`: mirrored across a symmetry face on axis `a`.
    pub flip: u8,
    /// 1 when the cell lies in the first layer on every axis it is outside of.
    pub first: u8,
    pub reserved: u32,
}

/// A boundary cell of the first layer below the box along `axis` whose +axis neighbour is a
/// cell of the box (`lbm_comp_ghost_face`, spec 14.4).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryFace {
    pub patch: PatchIx,
    pub cell: u32,
    pub axis: i32,
}

/// `lbm_comp_open_view`.
#[repr(C)]
#[derive(Clone, Copy)]
struct OpenView {
    ghosts: *const BoundaryCell,
    n_ghosts: u64,
    gfaces: *const BoundaryFace,
    n_gfaces: u64,
    edge: *const PatchIx,
    edge_touch: *const u8,
    n_edge: u64,
    edge_tally: *mut f64,
    edge_energy: *mut i64,
    band: *const PatchIx,
    band_touch: *const u8,
    n_band: u64,
    band_slot: *const i64,
    absorb: *const f64,
    matched: *const f64,
    integral: *mut f64,
    scratch: *mut f64,
    aux: *mut f64,
    change: *mut f64,
    absorb_e: *mut i64,
    status: *mut u8,
    band_tally: *mut f64,
    band_energy: *mut i64,
}

#[repr(C)]
struct RawGpuOpen {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn lbm_cpu_comp_open_stage(
        level: *const CompView,
        open: *const OpenView,
        params: *const CompParams,
        oparams: *const OpenParams,
        stage: i32,
        arg: i32,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_gpu_comp_open_create(
        level: *mut RawGpuComp,
        open: *const OpenView,
        out_open: *mut *mut RawGpuOpen,
    ) -> i32;
    fn lbm_gpu_comp_open_destroy(open: *mut RawGpuOpen) -> i32;
    fn lbm_gpu_comp_open_stage(
        level: *mut RawGpuComp,
        open: *mut RawGpuOpen,
        params: *const CompParams,
        oparams: *const OpenParams,
        stage: i32,
        arg: i32,
    ) -> i32;
    fn lbm_gpu_comp_open_download(
        level: *mut RawGpuComp,
        open: *mut RawGpuOpen,
        buffer: i32,
        host: *mut c_void,
    ) -> i32;
    fn lbm_gpu_comp_open_upload(
        level: *mut RawGpuComp,
        open: *mut RawGpuOpen,
        buffer: i32,
        host: *const c_void,
    ) -> i32;
}

// ------------------------------------------------------------------------------ the box

/// A box of `n` cells (each a positive multiple of 4) as the patches of a level: on every axis
/// that is not periodic one layer of boundary patches on each side, whose cells are all in
/// the wall mask. Box coordinates run over `0..n` in the box and `-4..0`, `n..n + 4` in the
/// boundary patches.
#[derive(Clone, Debug)]
pub struct PaddedBox {
    n: [usize; 3],
    periodic: [bool; 3],
    /// Boundary patch layers on each side: 0 or 1.
    pad: [usize; 3],
    /// Patches along each axis, boundary patches included.
    np: [usize; 3],
    grid: UniformBox,
}

impl PaddedBox {
    /// `morton` orders the patches along the Z curve; otherwise they are in lexicographic
    /// order. The physics does not depend on the order.
    pub fn new(n: [usize; 3], periodic: [bool; 3], morton: bool) -> Result<Self, KernelError> {
        if n.iter().any(|&v| v == 0 || v % PATCH_N != 0) {
            return Err(KernelError::invalid(format!(
                "PaddedBox: {n:?} cells is not a whole number of patches"
            )));
        }
        let pad = periodic.map(|p| usize::from(!p));
        let np = [0, 1, 2].map(|a| n[a] / PATCH_N + 2 * pad[a]);
        let grid = UniformBox::new(np, [AxisBc::Periodic; 3], morton)?;
        Ok(PaddedBox {
            n,
            periodic,
            pad,
            np,
            grid,
        })
    }

    /// Cells of the box along each axis.
    pub fn n(&self) -> [usize; 3] {
        self.n
    }

    pub fn periodic(&self) -> [bool; 3] {
        self.periodic
    }

    /// Patches of the level, boundary patches included.
    pub fn n_patches(&self) -> usize {
        self.grid.n_patches()
    }

    /// `(patch, cell)` of the cell at box coordinates `c`, if the level has it.
    pub fn locate(&self, c: [i64; 3]) -> Option<(usize, usize)> {
        let mut x = [0usize; 3];
        for a in 0..3 {
            let v = c[a] + (PATCH_N * self.pad[a]) as i64;
            if v < 0 || v >= (self.np[a] * PATCH_N) as i64 {
                return None;
            }
            x[a] = v as usize;
        }
        Some(self.grid.locate(x))
    }

    /// Box coordinates of cell `cell` of patch `patch`.
    pub fn position(&self, patch: usize, cell: usize) -> [i64; 3] {
        let x = self.grid.position(patch, cell);
        [0, 1, 2].map(|a| x[a] as i64 - (PATCH_N * self.pad[a]) as i64)
    }

    /// Position of a patch among the patches of the box (boundary patches: -1 or the count).
    fn patch_pos(&self, patch: usize) -> [i64; 3] {
        let x = self.grid.position(patch, 0);
        [0, 1, 2].map(|a| (x[a] / PATCH_N) as i64 - self.pad[a] as i64)
    }

    /// True when the patch lies in the box (not a boundary patch).
    pub fn in_box(&self, patch: usize) -> bool {
        let pp = self.patch_pos(patch);
        (0..3).all(|a| pp[a] >= 0 && pp[a] < (self.n[a] / PATCH_N) as i64)
    }

    /// Touch bits of a patch of the box: bit `2 a + s` when it lies at face `2 a + s` and that
    /// face is not periodic; 0 for a boundary patch.
    pub fn touch(&self, patch: usize) -> u8 {
        if !self.in_box(patch) {
            return 0;
        }
        let pp = self.patch_pos(patch);
        let mut t = 0u8;
        for a in 0..3 {
            if self.periodic[a] {
                continue;
            }
            if pp[a] == 0 {
                t |= 1 << (2 * a);
            }
            if pp[a] == (self.n[a] / PATCH_N) as i64 - 1 {
                t |= 1 << (2 * a + 1);
            }
        }
        t
    }

    /// The neighbour table `[P][27]`: periodic axes wrap, beyond the boundary patches -1.
    pub fn nbr(&self) -> Vec<NbrIx> {
        let mut nbr = vec![-1; self.n_patches() * NBR];
        for p in 0..self.n_patches() {
            let x = self.grid.position(p, 0).map(|v| (v / PATCH_N) as i64);
            for dz in -1..=1i32 {
                for dy in -1..=1i32 {
                    for dx in -1..=1i32 {
                        let d = [dx, dy, dz];
                        let mut pos = [0usize; 3];
                        let mut exists = true;
                        for a in 0..3 {
                            let n = self.np[a] as i64;
                            let v = x[a] + i64::from(d[a]);
                            if (0..n).contains(&v) {
                                pos[a] = v as usize;
                            } else if self.periodic[a] {
                                pos[a] = v.rem_euclid(n) as usize;
                            } else {
                                exists = false;
                            }
                        }
                        if exists {
                            nbr[p * NBR + nbr_index(dx, dy, dz)] = self.grid.patch_at(pos) as NbrIx;
                        }
                    }
                }
            }
        }
        nbr
    }

    /// The wall mask `[P]` of the boundary patches (all cells), or `None` for a periodic box.
    pub fn wall_mask(&self) -> Option<Vec<u64>> {
        if self.pad == [0; 3] {
            return None;
        }
        Some(
            (0..self.n_patches())
                .map(|p| if self.in_box(p) { 0 } else { u64::MAX })
                .collect(),
        )
    }

    /// The patch origins `[P][3]` of the box (`lbm_comp_view::origin`, `docs/spec/force.md`
    /// 2.4) in the frame of the patch tree (decision F-D2): the boundary patch layer before an
    /// open axis puts box cell `c` at `c + 4`, so its centre is `(c + pad0 + 1/2) h` with
    /// `pad0 = 4` on an open axis and 0 on a periodic one, as `CompSim` has it.
    pub fn origins(&self) -> Vec<i32> {
        (0..self.n_patches())
            .flat_map(|p| self.grid.position(p, 0).map(|v| (v / PATCH_N) as i32))
            .collect()
    }

    /// A level of this box: neighbour table, wall mask and patch origins set, zero
    /// deviations, `A = 1`, no total energy.
    pub fn level(&self, storage: Storage, layout: CompLayout) -> Result<CompLevel, KernelError> {
        let mut level = CompLevel::new(self.n_patches(), storage, layout)?;
        level.nbr_mut().copy_from_slice(&self.nbr());
        level.set_wall_mask(self.wall_mask())?;
        level.set_origin(Some(self.origins()))?;
        Ok(level)
    }
}

// ------------------------------------------------------------------------------ tables

/// The boundary cells, boundary faces, edge and band patches of a box with given face kinds
/// and layers (spec 16.2). The face values may change between steps ([`OpenParams`]); the
/// kinds may not (build new tables).
#[derive(Clone, Debug)]
pub struct OpenTables {
    kinds: [i32; FACES],
    n_patches: usize,
    ghosts: Vec<BoundaryCell>,
    gfaces: Vec<BoundaryFace>,
    edge: Vec<PatchIx>,
    edge_touch: Vec<u8>,
    band: Vec<PatchIx>,
    band_touch: Vec<u8>,
    band_slot: Vec<i64>,
    /// `[B][64]` strength of the absorbing layers.
    absorb: Option<Vec<f64>>,
    /// `[B][3][64]` strength of the matched band of each axis.
    matched: Option<Vec<f64>>,
}

impl OpenTables {
    /// The tables of box `bx` with faces `faces` (`x-, x+, y-, y+, z-, z+`), absorbing layers
    /// (spec 14.8) and matched layers (spec 14.9), with the checks of `lbm_comp::CompSim`: a
    /// periodic face needs a periodic opposite face and a periodic axis of the box, the
    /// absorbing strength of a cell is at most 1, a matched band lies in front of an open or
    /// symmetry face, at most [`MATCH_SIGMA_LIMIT`] per cell, and the bands of one axis do
    /// not overlap.
    pub fn build(
        bx: &PaddedBox,
        faces: &[Face; FACES],
        absorbing: &[Layer],
        matched: &[Layer],
    ) -> Result<Self, KernelError> {
        let n = bx.n();
        let ni = n.map(|v| v as i64);
        let periodic = bx.periodic();
        for (f, face) in faces.iter().enumerate() {
            if !(FACE_PERIODIC..=FACE_FARFIELD).contains(&face.kind) {
                return Err(KernelError::invalid(format!("OpenTables: face {f} kind {}", face.kind)));
            }
            if face.is_periodic() != periodic[f / 2] {
                return Err(KernelError::invalid(format!(
                    "OpenTables: face {f} is {}periodic on an axis of the box that is {}",
                    if face.is_periodic() { "" } else { "not " },
                    if periodic[f / 2] { "periodic" } else { "not periodic" }
                )));
            }
        }
        let rank = |f: usize| faces[f].rank();
        let inside = |c: [i64; 3]| (0..3).all(|a| c[a] >= 0 && c[a] < ni[a]);
        let locate = |c: [i64; 3]| {
            bx.locate(c)
                .map(|(p, cell)| (p as PatchIx, cell as u32))
                .ok_or_else(|| KernelError::invalid(format!("OpenTables: cell {c:?} outside the level")))
        };

        // boundary cells in the order of the reference's extended grid (spec 14.1)
        let h = periodic.map(|p| if p { 0i64 } else { 2 });
        let mut ghosts = Vec::new();
        let mut gfaces = Vec::new();
        for z in -h[2]..ni[2] + h[2] {
            for y in -h[1]..ni[1] + h[1] {
                for x in -h[0]..ni[0] + h[0] {
                    let c = [x, y, z];
                    if inside(c) {
                        continue;
                    }
                    let mut owner: Option<(usize, usize)> = None;
                    let mut image = c;
                    let mut flip = 0u8;
                    let mut first = true;
                    for a in 0..3 {
                        let (face, layer, m) = if c[a] < 0 {
                            (2 * a, (-c[a]) as usize, -c[a] - 1)
                        } else if c[a] >= ni[a] {
                            (2 * a + 1, (c[a] - ni[a] + 1) as usize, 2 * ni[a] - 1 - c[a])
                        } else {
                            continue;
                        };
                        image[a] = m.clamp(0, ni[a] - 1);
                        first &= layer == 1;
                        if faces[face].kind == FACE_SYMMETRY {
                            flip |= 1 << a;
                        }
                        if owner.is_none_or(|(f, _)| rank(face) >= rank(f)) {
                            owner = Some((face, layer));
                        }
                    }
                    let (owner, layer) = owner.expect("a boundary cell lies beyond a face");
                    let (patch, cell) = locate(c)?;
                    let (image_patch, image_cell) = locate(image)?;
                    ghosts.push(BoundaryCell {
                        patch,
                        image_patch,
                        cell,
                        image_cell,
                        owner: owner as u8,
                        layer: layer as u8,
                        flip,
                        first: u8::from(first),
                        reserved: 0,
                    });
                    for a in 0..3 {
                        let mut r = c;
                        r[a] += 1;
                        if c[a] == -1 && inside(r) {
                            gfaces.push(BoundaryFace {
                                patch,
                                cell,
                                axis: a as i32,
                            });
                        }
                    }
                }
            }
        }

        // strengths of the layers (lbm_comp::CompSim::set_absorbing_layers, set_matched_layers)
        for l in absorbing {
            l.check("absorbing")?;
        }
        let mut msig: [Vec<f64>; 3] = [0, 1, 2].map(|a| vec![0.0f64; n[a]]);
        for l in matched {
            l.check("matched")?;
            let axis = l.face / 2;
            let kind = faces[l.face];
            if !(kind.is_open() || kind.kind == FACE_SYMMETRY) {
                return Err(KernelError::invalid(format!(
                    "OpenTables: matched layer in front of face {} of kind {}",
                    l.face, kind.kind
                )));
            }
            for c in 0..n[axis] {
                let v = l.sigma_at(l.distance(c, n[axis]));
                if v != 0.0 {
                    if msig[axis][c] != 0.0 {
                        return Err(KernelError::invalid(format!(
                            "OpenTables: matched bands of axis {axis} overlap"
                        )));
                    }
                    if v > MATCH_SIGMA_LIMIT {
                        return Err(KernelError::invalid(format!(
                            "OpenTables: matched strength {v} above {MATCH_SIGMA_LIMIT}"
                        )));
                    }
                    msig[axis][c] = v;
                }
            }
        }
        let absorb_at = |c: [usize; 3]| -> f64 {
            let mut s = 0.0f64;
            for l in absorbing {
                let axis = l.face / 2;
                s += l.sigma_at(l.distance(c[axis], n[axis]));
            }
            s
        };

        // edge and band patches, in patch order
        let n_patches = bx.n_patches();
        let mut edge = Vec::new();
        let mut edge_touch = Vec::new();
        let mut band = Vec::new();
        let mut band_touch = Vec::new();
        let mut band_slot = vec![-1i64; n_patches];
        let mut absorb_tab = Vec::new();
        let mut match_tab = Vec::new();
        for p in 0..n_patches {
            if !bx.in_box(p) {
                continue;
            }
            let touch = bx.touch(p);
            if touch != 0 {
                edge.push(p as PatchIx);
                edge_touch.push(touch);
            }
            let mut sa = [0.0f64; PATCH_CELLS];
            let mut sm = [[0.0f64; PATCH_CELLS]; 3];
            for (c, s) in sa.iter_mut().enumerate() {
                let pos = bx.position(p, c).map(|v| v as usize);
                if !absorbing.is_empty() {
                    *s = absorb_at(pos);
                    if *s > 1.0 {
                        return Err(KernelError::invalid(format!(
                            "OpenTables: absorbing strength {s} above 1 at cell {pos:?}"
                        )));
                    }
                }
                if !matched.is_empty() {
                    for a in 0..3 {
                        sm[a][c] = msig[a][pos[a]];
                    }
                }
            }
            let any = sa.iter().any(|&v| v != 0.0) || sm.iter().flatten().any(|&v| v != 0.0);
            if !any {
                continue;
            }
            band_slot[p] = band.len() as i64;
            band.push(p as PatchIx);
            band_touch.push(touch);
            absorb_tab.extend_from_slice(&sa);
            for row in &sm {
                match_tab.extend_from_slice(row);
            }
        }
        Ok(OpenTables {
            kinds: faces.map(|f| f.kind),
            n_patches,
            ghosts,
            gfaces,
            edge,
            edge_touch,
            band,
            band_touch,
            band_slot,
            absorb: (!absorbing.is_empty()).then_some(absorb_tab),
            matched: (!matched.is_empty()).then_some(match_tab),
        })
    }

    /// The face kinds the tables were built for.
    pub fn kinds(&self) -> [i32; FACES] {
        self.kinds
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    pub fn ghosts(&self) -> &[BoundaryCell] {
        &self.ghosts
    }

    pub fn ghost_faces(&self) -> &[BoundaryFace] {
        &self.gfaces
    }

    /// Patches of the box at a face that is not periodic.
    pub fn edge_patches(&self) -> &[PatchIx] {
        &self.edge
    }

    /// Patches of the box with a cell in a layer.
    pub fn band_patches(&self) -> &[PatchIx] {
        &self.band
    }

    pub fn has_absorbing(&self) -> bool {
        self.absorb.is_some()
    }

    pub fn has_matched(&self) -> bool {
        self.matched.is_some()
    }

    /// Values of the matched layer's integrals, `[B][64][15]`.
    pub fn integral_len(&self) -> usize {
        if self.matched.is_some() {
            self.band.len() * PATCH_CELLS * PML_VALUES
        } else {
            0
        }
    }

    fn check_params(&self, op: &OpenParams) -> Result<(), KernelError> {
        for f in 0..FACES {
            if op.face[f].kind != self.kinds[f] {
                return Err(KernelError::invalid(format!(
                    "comp_open: face {f} has kind {}, the tables were built for {}",
                    op.face[f].kind, self.kinds[f]
                )));
            }
        }
        Ok(())
    }

    /// Units of the list of a stage.
    fn units(&self, stage: i32) -> usize {
        match stage {
            STAGE_MACRO | STAGE_SEND_OPEN | STAGE_SEND_SYMMETRY => self.ghosts.len(),
            STAGE_FLUX => self.gfaces.len(),
            STAGE_TALLY => self.edge.len(),
            _ => self.band.len(),
        }
    }

    /// The stages after the collision pass (spec 14.3, 14.8, 14.9, the order of
    /// `CompSim::step` and `CompSim::apply_pml`).
    fn collide_sequence(&self, op: &OpenParams) -> Vec<(i32, i32)> {
        let mut s = vec![(STAGE_SEND_OPEN, 0)];
        if !self.band.is_empty() {
            s.push((STAGE_BAND, 0));
            if self.matched.is_some() {
                for a in 0..3 {
                    for b in 0..3 {
                        if b != a && op.match_target[1 + b] != 0.0 {
                            s.push((STAGE_PML_COPY, 0));
                            s.push((STAGE_PML_ADVECT, (3 * a + b) as i32));
                        }
                    }
                }
                s.push((STAGE_PML_COPY, 0));
                s.push((STAGE_PML_SMOOTH, 0));
                for b in 0..3 {
                    s.push((STAGE_PML_D2, b));
                    s.push((STAGE_PML_FILTER, b));
                }
                s.push((STAGE_PML_LEAK, 0));
            }
        }
        s.push((STAGE_SEND_SYMMETRY, 0));
        s
    }

    /// The stages after the energy pass.
    fn energy_sequence(&self) -> Vec<(i32, i32)> {
        let mut s = Vec::new();
        if !self.band.is_empty() {
            s.push((STAGE_BAND_ENERGY, 0));
        }
        s.push((STAGE_TALLY, 0));
        s
    }
}

// ------------------------------------------------------------------------------ counters

/// A double-double value `hi + lo`, added operation by operation as `lbm_ref::Dd` (and
/// `dd_add` of `lbm/comp_open.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DdSum {
    pub hi: f64,
    pub lo: f64,
}

impl DdSum {
    pub fn value(self) -> f64 {
        self.hi + self.lo
    }

    pub fn add(self, b: DdSum) -> DdSum {
        let s1 = self.hi + b.hi;
        let bb = s1 - self.hi;
        let mut s2 = (self.hi - (s1 - bb)) + (b.hi - bb);
        let t1 = self.lo + b.lo;
        let bb = t1 - self.lo;
        let t2 = (self.lo - (t1 - bb)) + (b.lo - bb);
        s2 += t1;
        let s = s1 + s2;
        let mut e = s2 - (s - s1);
        e += t2;
        let hi = s + e;
        let lo = e - (hi - s);
        DdSum { hi, lo }
    }
}

/// Mass, momentum and total energy that crossed a face into the box, or that the layers put
/// into it (`lbm_comp::FaceTally`, spec 14.5).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub mass: DdSum,
    pub momentum: [DdSum; 3],
    /// In units of `2^-60`.
    pub energy: i128,
}

/// The counters since the tables were made or the last reset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counters {
    /// Per face `x-, x+, y-, y+, z-, z+`: what crossed it into the box.
    pub faces: [Tally; FACES],
    /// What the absorbing and matched layers put into the box.
    pub absorbed: Tally,
}

fn i128_of(lo: i64, hi: i64) -> i128 {
    (i128::from(hi) << 64) | i128::from(lo as u64)
}

fn dd_at(v: &[f64], i: usize) -> DdSum {
    DdSum { hi: v[i], lo: v[i + 1] }
}

/// The counters from the per-patch running sums, patch after patch in list order.
fn sum_counters(edge_tally: &[f64], edge_energy: &[i64], band_tally: &[f64], band_energy: &[i64]) -> Counters {
    let mut out = Counters::default();
    for (t, e) in edge_tally.chunks_exact(EDGE_TALLY).zip(edge_energy.chunks_exact(EDGE_ENERGY)) {
        for f in 0..FACES {
            let o = &mut out.faces[f];
            o.mass = o.mass.add(dd_at(t, 8 * f));
            for a in 0..3 {
                o.momentum[a] = o.momentum[a].add(dd_at(t, 8 * f + 2 + 2 * a));
            }
            o.energy += i128_of(e[2 * f], e[2 * f + 1]);
        }
    }
    let o = &mut out.absorbed;
    for (t, e) in band_tally.chunks_exact(BAND_TALLY).zip(band_energy.chunks_exact(2)) {
        o.mass = o.mass.add(dd_at(t, 0));
        for a in 0..3 {
            o.momentum[a] = o.momentum[a].add(dd_at(t, 2 + 2 * a));
        }
        o.energy += i128_of(e[0], e[1]);
    }
    out
}

/// What a checkpoint keeps of the open boundaries (spec 16): the matched layer's integrals
/// and the per-patch counters. The other buffers are rewritten every step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpenSnapshot {
    /// `[B][64][15]`, empty without a matched layer.
    pub integral: Vec<f64>,
    /// `[E][48]` per edge patch: per face (mass, momentum) as double-double.
    pub edge_tally: Vec<f64>,
    /// `[E][12]` per edge patch: per face the energy as int128 (lo, hi).
    pub edge_energy: Vec<i64>,
    /// `[B][8]` per band patch.
    pub band_tally: Vec<f64>,
    /// `[B][2]` per band patch.
    pub band_energy: Vec<i64>,
}

// ------------------------------------------------------------------------------ CPU

/// Raw pointer of a buffer, null when it is empty.
fn ptr_or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() { std::ptr::null() } else { v.as_ptr() }
}

fn mut_or_null<T>(v: &mut [T]) -> *mut T {
    if v.is_empty() { std::ptr::null_mut() } else { v.as_mut_ptr() }
}

/// The views cross threads: within one stage the ranges of different threads write disjoint
/// memory (boundary cells write their own M, their own post-collision slots and their own
/// face flux; band and edge patches write their own cells and counter rows).
#[derive(Clone, Copy)]
struct SharedViews(CompView, OpenView);
// SAFETY: see above; the buffers outlive the stage because the caller holds `&mut` to both.
unsafe impl Send for SharedViews {}
unsafe impl Sync for SharedViews {}

/// The tables and state of the open boundaries of a level in host memory, and the stages on
/// the CPU.
#[derive(Clone, Debug)]
pub struct CompOpen {
    tables: OpenTables,
    edge_tally: Vec<f64>,
    edge_energy: Vec<i64>,
    integral: Vec<f64>,
    scratch: Vec<f64>,
    aux: Vec<f64>,
    change: Vec<f64>,
    absorb_e: Vec<i64>,
    status: Vec<u8>,
    band_tally: Vec<f64>,
    band_energy: Vec<i64>,
}

impl CompOpen {
    /// The tables with zero integrals and counters.
    pub fn new(tables: OpenTables) -> Self {
        let ne = tables.edge.len();
        let cells = tables.band.len() * PATCH_CELLS;
        let pml = tables.integral_len();
        let with_match = tables.matched.is_some();
        CompOpen {
            edge_tally: vec![0.0; ne * EDGE_TALLY],
            edge_energy: vec![0; ne * EDGE_ENERGY],
            integral: vec![0.0; pml],
            scratch: vec![0.0; pml],
            aux: vec![0.0; pml],
            change: vec![0.0; if with_match { 2 * cells } else { 0 }],
            absorb_e: vec![0; if tables.absorb.is_some() { cells } else { 0 }],
            status: vec![0; cells],
            band_tally: vec![0.0; tables.band.len() * BAND_TALLY],
            band_energy: vec![0; tables.band.len() * 2],
            tables,
        }
    }

    pub fn tables(&self) -> &OpenTables {
        &self.tables
    }

    fn view(&mut self) -> OpenView {
        let t = &self.tables;
        OpenView {
            ghosts: ptr_or_null(&t.ghosts),
            n_ghosts: t.ghosts.len() as u64,
            gfaces: ptr_or_null(&t.gfaces),
            n_gfaces: t.gfaces.len() as u64,
            edge: ptr_or_null(&t.edge),
            edge_touch: ptr_or_null(&t.edge_touch),
            n_edge: t.edge.len() as u64,
            edge_tally: mut_or_null(&mut self.edge_tally),
            edge_energy: mut_or_null(&mut self.edge_energy),
            band: ptr_or_null(&t.band),
            band_touch: ptr_or_null(&t.band_touch),
            n_band: t.band.len() as u64,
            band_slot: ptr_or_null(&t.band_slot),
            absorb: t.absorb.as_deref().map_or(std::ptr::null(), ptr_or_null),
            matched: t.matched.as_deref().map_or(std::ptr::null(), ptr_or_null),
            integral: mut_or_null(&mut self.integral),
            scratch: mut_or_null(&mut self.scratch),
            aux: mut_or_null(&mut self.aux),
            change: mut_or_null(&mut self.change),
            absorb_e: mut_or_null(&mut self.absorb_e),
            status: mut_or_null(&mut self.status),
            band_tally: mut_or_null(&mut self.band_tally),
            band_energy: mut_or_null(&mut self.band_energy),
        }
    }

    fn check_level(&self, level: &CompLevel, op: &OpenParams) -> Result<(), KernelError> {
        if level.n_patches() != self.tables.n_patches {
            return Err(KernelError::invalid(format!(
                "CompOpen: tables of {} patches, level of {}",
                self.tables.n_patches,
                level.n_patches()
            )));
        }
        self.tables.check_params(op)
    }

    /// Runs stages in order on `threads` threads.
    fn run(
        &mut self,
        level: &mut CompLevel,
        params: &CompParams,
        op: &OpenParams,
        threads: usize,
        stages: &[(i32, i32)],
    ) -> Result<(), KernelError> {
        self.check_level(level, op)?;
        let views = SharedViews(level.checked_view(params)?, self.view());
        for &(stage, arg) in stages {
            let n = self.tables.units(stage);
            if n == 0 {
                continue;
            }
            let call = |v: SharedViews, begin: usize, end: usize| -> Result<(), KernelError> {
                // SAFETY: the views name buffers of the sizes of the tables and the level,
                // which the caller holds mutably; ranges of different threads write disjoint
                // memory (see SharedViews).
                check(unsafe {
                    lbm_cpu_comp_open_stage(&v.0, &v.1, params, op, stage, arg, begin as u64, end as u64)
                })
            };
            let threads = threads.clamp(1, n);
            if threads == 1 {
                call(views, 0, n)?;
                continue;
            }
            let chunk = n.div_ceil(threads);
            let results: Vec<Result<(), KernelError>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let (begin, end) = ((t * chunk).min(n), ((t + 1) * chunk).min(n));
                        s.spawn(move || call(views, begin, end))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("CompOpen thread")).collect()
            });
            results.into_iter().collect::<Result<(), _>>()?;
        }
        Ok(())
    }

    /// After the macroscopic pass (with synchronisation): the boundary cells' M.
    pub fn after_macro(
        &mut self,
        level: &mut CompLevel,
        params: &CompParams,
        op: &OpenParams,
        threads: usize,
    ) -> Result<(), KernelError> {
        self.run(level, params, op, threads, &[(STAGE_MACRO, 0)])
    }

    /// After the collision pass: the boundary cells' post-collision values and the layers.
    pub fn after_collide(
        &mut self,
        level: &mut CompLevel,
        params: &CompParams,
        op: &OpenParams,
        threads: usize,
    ) -> Result<(), KernelError> {
        let seq = self.tables.collide_sequence(op);
        self.run(level, params, op, threads, &seq)
    }

    /// After the flux pass: the fluxes through the -side faces of the box.
    pub fn after_flux(
        &mut self,
        level: &mut CompLevel,
        params: &CompParams,
        op: &OpenParams,
        threads: usize,
    ) -> Result<(), KernelError> {
        self.run(level, params, op, threads, &[(STAGE_FLUX, 0)])
    }

    /// After the energy pass: the layers' changes of E and A, the face counters.
    pub fn after_energy(
        &mut self,
        level: &mut CompLevel,
        params: &CompParams,
        op: &OpenParams,
        threads: usize,
    ) -> Result<(), KernelError> {
        let seq = self.tables.energy_sequence();
        self.run(level, params, op, threads, &seq)
    }

    /// One step of `level` with these open boundaries on `threads` threads. The result does
    /// not depend on the number of threads.
    pub fn step(
        &mut self,
        level: &mut CompLevel,
        params: &CompParams,
        op: &OpenParams,
        threads: usize,
    ) -> Result<(), KernelError> {
        level.macro_pass(params, threads, true)?;
        self.after_macro(level, params, op, threads)?;
        level.collide_pass(params, threads)?;
        self.after_collide(level, params, op, threads)?;
        level.flux_pass(params, threads)?;
        self.after_flux(level, params, op, threads)?;
        level.energy_pass(params, threads)?;
        self.after_energy(level, params, op, threads)?;
        level.swap();
        Ok(())
    }

    /// The counters since the start or the last reset.
    pub fn counters(&self) -> Counters {
        sum_counters(&self.edge_tally, &self.edge_energy, &self.band_tally, &self.band_energy)
    }

    pub fn reset_counters(&mut self) {
        self.edge_tally.fill(0.0);
        self.edge_energy.fill(0);
        self.band_tally.fill(0.0);
        self.band_energy.fill(0);
    }

    /// The matched layer's time integrals `[B][64][15]` (empty without one).
    pub fn integrals(&self) -> &[f64] {
        &self.integral
    }

    /// What a checkpoint keeps.
    pub fn snapshot(&self) -> OpenSnapshot {
        OpenSnapshot {
            integral: self.integral.clone(),
            edge_tally: self.edge_tally.clone(),
            edge_energy: self.edge_energy.clone(),
            band_tally: self.band_tally.clone(),
            band_energy: self.band_energy.clone(),
        }
    }

    /// Restores a snapshot of tables of the same sizes.
    pub fn restore(&mut self, s: &OpenSnapshot) -> Result<(), KernelError> {
        let sizes = [
            (s.integral.len(), self.integral.len()),
            (s.edge_tally.len(), self.edge_tally.len()),
            (s.edge_energy.len(), self.edge_energy.len()),
            (s.band_tally.len(), self.band_tally.len()),
            (s.band_energy.len(), self.band_energy.len()),
        ];
        if sizes.iter().any(|(a, b)| a != b) {
            return Err(KernelError::invalid(format!(
                "CompOpen: snapshot sizes {sizes:?} (snapshot, tables)"
            )));
        }
        self.integral.copy_from_slice(&s.integral);
        self.edge_tally.copy_from_slice(&s.edge_tally);
        self.edge_energy.copy_from_slice(&s.edge_energy);
        self.band_tally.copy_from_slice(&s.band_tally);
        self.band_energy.copy_from_slice(&s.band_energy);
        Ok(())
    }
}

// ------------------------------------------------------------------------------ GPU

/// The tables and state of the open boundaries on the device of a [`GpuCompLevel`].
pub struct GpuCompOpen {
    raw: NonNull<RawGpuOpen>,
    tables: OpenTables,
}

// SAFETY: the handle owns device memory; calls on it are serialised by `&mut self`.
unsafe impl Send for GpuCompOpen {}

impl GpuCompOpen {
    /// Copies the tables, the integrals and the counters of `open` to the device of `level`.
    pub fn new(level: &mut GpuCompLevel, open: &CompOpen) -> Result<Self, KernelError> {
        if level.n_patches() != open.tables.n_patches {
            return Err(KernelError::invalid(format!(
                "GpuCompOpen: tables of {} patches, level of {}",
                open.tables.n_patches,
                level.n_patches()
            )));
        }
        // the create call only reads the view
        let mut host = open.clone();
        let view = host.view();
        let mut raw = std::ptr::null_mut();
        // SAFETY: the view names live host buffers of the tables' sizes; raw receives a
        // handle on success.
        check(unsafe { lbm_gpu_comp_open_create(level.raw(), &view, &mut raw) })?;
        Ok(GpuCompOpen {
            raw: NonNull::new(raw).expect("lbm_gpu_comp_open_create returned a null handle"),
            tables: open.tables.clone(),
        })
    }

    pub fn tables(&self) -> &OpenTables {
        &self.tables
    }

    fn run(
        &mut self,
        level: &mut GpuCompLevel,
        params: &CompParams,
        op: &OpenParams,
        stages: &[(i32, i32)],
    ) -> Result<(), KernelError> {
        self.tables.check_params(op)?;
        for &(stage, arg) in stages {
            // SAFETY: live handles; the C side checks that they belong together.
            check(unsafe {
                lbm_gpu_comp_open_stage(level.raw(), self.raw.as_ptr(), params, op, stage, arg)
            })?;
        }
        Ok(())
    }

    /// See [`CompOpen::after_macro`] (queued).
    pub fn after_macro(&mut self, level: &mut GpuCompLevel, params: &CompParams, op: &OpenParams) -> Result<(), KernelError> {
        self.run(level, params, op, &[(STAGE_MACRO, 0)])
    }

    /// See [`CompOpen::after_collide`] (queued).
    pub fn after_collide(&mut self, level: &mut GpuCompLevel, params: &CompParams, op: &OpenParams) -> Result<(), KernelError> {
        let seq = self.tables.collide_sequence(op);
        self.run(level, params, op, &seq)
    }

    /// See [`CompOpen::after_flux`] (queued).
    pub fn after_flux(&mut self, level: &mut GpuCompLevel, params: &CompParams, op: &OpenParams) -> Result<(), KernelError> {
        self.run(level, params, op, &[(STAGE_FLUX, 0)])
    }

    /// See [`CompOpen::after_energy`] (queued).
    pub fn after_energy(&mut self, level: &mut GpuCompLevel, params: &CompParams, op: &OpenParams) -> Result<(), KernelError> {
        let seq = self.tables.energy_sequence();
        self.run(level, params, op, &seq)
    }

    /// One step of `level` with these open boundaries (queued).
    pub fn step(&mut self, level: &mut GpuCompLevel, params: &CompParams, op: &OpenParams) -> Result<(), KernelError> {
        level.macro_pass(params, true)?;
        self.after_macro(level, params, op)?;
        level.collide_pass(params)?;
        self.after_collide(level, params, op)?;
        level.flux_pass(params)?;
        self.after_flux(level, params, op)?;
        level.energy_pass(params)?;
        self.after_energy(level, params, op)?;
        level.swap()
    }

    fn download<T: Copy + Default>(&mut self, level: &mut GpuCompLevel, buffer: i32, len: usize) -> Result<Vec<T>, KernelError> {
        let mut out = vec![T::default(); len];
        if len == 0 {
            return Ok(out);
        }
        // SAFETY: live handles; `out` holds the whole buffer.
        check(unsafe {
            lbm_gpu_comp_open_download(level.raw(), self.raw.as_ptr(), buffer, out.as_mut_ptr().cast())
        })?;
        Ok(out)
    }

    fn upload<T>(&mut self, level: &mut GpuCompLevel, buffer: i32, data: &[T]) -> Result<(), KernelError> {
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: live handles; `data` holds the whole buffer.
        check(unsafe {
            lbm_gpu_comp_open_upload(level.raw(), self.raw.as_ptr(), buffer, data.as_ptr().cast())
        })
    }

    /// What a checkpoint keeps (waits for the queued work).
    pub fn snapshot(&mut self, level: &mut GpuCompLevel) -> Result<OpenSnapshot, KernelError> {
        let ne = self.tables.edge.len();
        let nb = self.tables.band.len();
        let pml = self.tables.integral_len();
        Ok(OpenSnapshot {
            integral: self.download(level, BUF_INTEGRAL, pml)?,
            edge_tally: self.download(level, BUF_EDGE_TALLY, ne * EDGE_TALLY)?,
            edge_energy: self.download(level, BUF_EDGE_ENERGY, ne * EDGE_ENERGY)?,
            band_tally: self.download(level, BUF_BAND_TALLY, nb * BAND_TALLY)?,
            band_energy: self.download(level, BUF_BAND_ENERGY, nb * 2)?,
        })
    }

    /// Restores a snapshot of tables of the same sizes.
    pub fn restore(&mut self, level: &mut GpuCompLevel, s: &OpenSnapshot) -> Result<(), KernelError> {
        let ne = self.tables.edge.len();
        let nb = self.tables.band.len();
        let sizes = [
            (s.integral.len(), self.tables.integral_len()),
            (s.edge_tally.len(), ne * EDGE_TALLY),
            (s.edge_energy.len(), ne * EDGE_ENERGY),
            (s.band_tally.len(), nb * BAND_TALLY),
            (s.band_energy.len(), nb * 2),
        ];
        if sizes.iter().any(|(a, b)| a != b) {
            return Err(KernelError::invalid(format!(
                "GpuCompOpen: snapshot sizes {sizes:?} (snapshot, tables)"
            )));
        }
        self.upload(level, BUF_INTEGRAL, &s.integral)?;
        self.upload(level, BUF_EDGE_TALLY, &s.edge_tally)?;
        self.upload(level, BUF_EDGE_ENERGY, &s.edge_energy)?;
        self.upload(level, BUF_BAND_TALLY, &s.band_tally)?;
        self.upload(level, BUF_BAND_ENERGY, &s.band_energy)
    }

    /// The counters since the start or the last reset (waits for the queued work).
    pub fn counters(&mut self, level: &mut GpuCompLevel) -> Result<Counters, KernelError> {
        let s = self.snapshot(level)?;
        Ok(sum_counters(&s.edge_tally, &s.edge_energy, &s.band_tally, &s.band_energy))
    }

    pub fn reset_counters(&mut self, level: &mut GpuCompLevel) -> Result<(), KernelError> {
        let ne = self.tables.edge.len();
        let nb = self.tables.band.len();
        self.upload(level, BUF_EDGE_TALLY, &vec![0.0f64; ne * EDGE_TALLY])?;
        self.upload(level, BUF_EDGE_ENERGY, &vec![0i64; ne * EDGE_ENERGY])?;
        self.upload(level, BUF_BAND_TALLY, &vec![0.0f64; nb * BAND_TALLY])?;
        self.upload(level, BUF_BAND_ENERGY, &vec![0i64; nb * 2])
    }
}

impl Drop for GpuCompOpen {
    fn drop(&mut self) {
        // SAFETY: the handle is live and not used after this call.
        let _ = unsafe { lbm_gpu_comp_open_destroy(self.raw.as_ptr()) };
    }
}

// BEGIN AMR pool block (docs/spec/amr_pool.md 14.23, C-D31; coordinator approved 2026-12-08)
// Read access to the tables for the patch pool (`crate::pool_open`), which renumbers them to
// its slots and runs the stages on its own buffers.

impl OpenTables {
    /// Touch bits of the edge patches, in the order of [`OpenTables::edge_patches`].
    pub fn edge_touch(&self) -> &[u8] {
        &self.edge_touch
    }

    /// Touch bits of the band patches, in the order of [`OpenTables::band_patches`].
    pub fn band_touch(&self) -> &[u8] {
        &self.band_touch
    }

    /// `[B][64]` strength of the absorbing layers, if there are any.
    pub fn absorb(&self) -> Option<&[f64]> {
        self.absorb.as_deref()
    }

    /// `[B][3][64]` strength of the matched band of each axis, if there are any.
    pub fn matched(&self) -> Option<&[f64]> {
        self.matched.as_deref()
    }

    /// Refuses face values whose kinds are not the tables'.
    pub fn check_open_params(&self, op: &OpenParams) -> Result<(), KernelError> {
        self.check_params(op)
    }

    /// The stages after the macroscopic pass, as `(stage, arg)` in order.
    pub fn macro_stages(&self) -> Vec<(i32, i32)> {
        vec![(STAGE_MACRO, 0)]
    }

    /// The stages after the collision pass ([`CompOpen::after_collide`]).
    pub fn collide_stages(&self, op: &OpenParams) -> Vec<(i32, i32)> {
        self.collide_sequence(op)
    }

    /// The stages after the flux pass ([`CompOpen::after_flux`]).
    pub fn flux_stages(&self) -> Vec<(i32, i32)> {
        vec![(STAGE_FLUX, 0)]
    }

    /// The stages after the energy pass ([`CompOpen::after_energy`]).
    pub fn energy_stages(&self) -> Vec<(i32, i32)> {
        self.energy_sequence()
    }

    /// Units of the list of stage `stage`.
    pub fn stage_units(&self, stage: i32) -> usize {
        self.units(stage)
    }

    /// The stages after the collision pass on several devices, in rounds (amr_pool.md 14.29):
    /// the boundary cells of the open faces and the layers, then those of the symmetry faces,
    /// which read the post-collision values the layers left in their images. One round when
    /// there are no layers or no symmetry faces. The devices exchange the pushed and merged
    /// post-collision values after every round.
    pub fn collide_rounds(&self, op: &OpenParams) -> Vec<Vec<(i32, i32)>> {
        let s = self.collide_sequence(op);
        if self.band.is_empty() || !self.kinds.contains(&FACE_SYMMETRY) {
            return vec![s];
        }
        let (open, symmetry): (Vec<_>, Vec<_>) = s.into_iter().partition(|&(st, _)| st != STAGE_SEND_SYMMETRY);
        vec![open, symmetry]
    }

    /// The list stage `stage` runs over (amr_pool.md 14.29: a part of the tables keeps the
    /// items of one device).
    pub fn stage_list(stage: i32) -> StageList {
        match stage {
            STAGE_MACRO | STAGE_SEND_OPEN | STAGE_SEND_SYMMETRY => StageList::Ghosts,
            STAGE_FLUX => StageList::GhostFaces,
            STAGE_TALLY => StageList::Edge,
            _ => StageList::Band,
        }
    }
}

/// The list a stage of the open boundaries runs over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageList {
    /// The boundary cells.
    Ghosts,
    /// The faces above boundary cells below the box.
    GhostFaces,
    /// The edge patches.
    Edge,
    /// The band patches (the layers).
    Band,
}

/// The counters of per-patch running sums laid out as in [`OpenSnapshot`], patch after patch
/// in list order (as [`CompOpen::counters`]).
pub fn counters_of(s: &OpenSnapshot) -> Counters {
    sum_counters(&s.edge_tally, &s.edge_energy, &s.band_tally, &s.band_energy)
}
// END AMR pool block

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_core::{cell_coords, cell_index};

    #[test]
    fn padded_box_neighbours_and_touch() {
        let bx = PaddedBox::new([8, 4, 4], [false, true, false], false).expect("box");
        // 2 + 2 patches along x, 1 along y, 1 + 2 along z
        assert_eq!(bx.n_patches(), 4 * 3);
        let nbr = bx.nbr();
        let mask = bx.wall_mask().expect("mask");
        for p in 0..bx.n_patches() {
            let inb = bx.in_box(p);
            assert_eq!(mask[p] == u64::MAX, !inb);
            for k in 0..NBR {
                if nbr[p * NBR + k] == -1 {
                    assert!(!inb, "a box patch has a missing neighbour");
                }
            }
        }
        let (p, c) = bx.locate([-1, 0, 3]).expect("boundary cell");
        assert!(!bx.in_box(p));
        assert_eq!(bx.position(p, c), [-1, 0, 3]);
        let (p, _) = bx.locate([0, 0, 0]).expect("box cell");
        assert_eq!(bx.touch(p), 0b11_00_01);
        let (p, _) = bx.locate([7, 3, 3]).expect("box cell");
        assert_eq!(bx.touch(p), 0b11_00_10);
        assert!(bx.locate([-5, 0, 0]).is_none());
        assert!(bx.locate([0, 4, 0]).is_none());
        // cell coordinates helpers agree with the patch grid
        assert_eq!(cell_coords(cell_index(1, 2, 3)), [1, 2, 3]);
    }

    #[test]
    fn tables_count_boundary_cells() {
        let bx = PaddedBox::new([8, 8, 4], [false, false, true], true).expect("box");
        let faces = [
            Face::velocity([0.1, 0.0, 0.0], 1.0, 0.0),
            Face::outflow(0.0, [0.0; 3]),
            Face::symmetry(),
            Face::farfield(1.0, [0.0; 3], 1.0),
            Face::periodic(),
            Face::periodic(),
        ];
        let t = OpenTables::build(&bx, &faces, &[], &[]).expect("tables");
        // (8 + 4) x (8 + 4) - 8 x 8 boundary cells per z
        assert_eq!(t.ghosts().len(), (12 * 12 - 64) * 4);
        // first-layer faces below the box: x- 8 per z, y- 8 per z
        assert_eq!(t.ghost_faces().len(), 16 * 4);
        assert_eq!(t.edge_patches().len(), 4);
        assert!(t.band_patches().is_empty());
        let corner = t
            .ghosts()
            .iter()
            .find(|g| bx.position(g.patch as usize, g.cell as usize) == [-1, -1, 0])
            .expect("corner");
        // velocity outranks symmetry; the image is mirrored across both
        assert_eq!(corner.owner, 0);
        assert_eq!(corner.flip, 0b010);
        assert_eq!(corner.first, 1);
        assert_eq!(bx.position(corner.image_patch as usize, corner.image_cell as usize), [0, 0, 0]);
    }
}
