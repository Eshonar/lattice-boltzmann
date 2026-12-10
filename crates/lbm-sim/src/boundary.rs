//! The boundary layer of the domain.
//!
//! Outside every non-periodic face of the domain lies one layer of patches
//! ([`crate::grid`]). This module decides what the cells of those patches are. It is the
//! one place where a boundary condition of the domain box turns into cell flags and table
//! rows, and where inlets, outlets and far-field conditions will put their cells.
//!
//! A cell of the padded box is described by how far it lies outside the domain along each
//! axis ([`crate::Grid::outside`]):
//!
//! * inside along every axis: a fluid cell;
//! * in the first layer outside along at least one axis and inside along the others: a
//!   boundary cell. It is identified by its *slot*, the neighbour-slot number
//!   `(sx+1) + 3 (sy+1) + 9 (sz+1)` of the directions `s` in which it lies outside. One
//!   non-zero direction is the layer of a face, two an edge, three a corner;
//! * in the second to fourth layer along any axis: inactive.
//!
//! For a wall the boundary cell is solid. The kernels bounce a value back half-way, so the
//! wall sits on the face between the solid cell and its fluid neighbour, which is the face
//! of the domain. Every slot has its own row in the wall-velocity table and so its own
//! flag; the flags depend on the geometry only and never change during a run, and a wall
//! velocity changed at run time rewrites table rows.
//!
//! # Edges and corners
//!
//! A boundary cell on an edge or in a corner lies outside two or three faces and takes
//! the wall velocity of one of them ([`DomainBoundary::owner`]): **the moving wall, and
//! the face of the highest axis when several of them move or none does.** The cells
//! directly above the fluid lie outside one face only, so the lid always drives them; the
//! rule extends the lid over the edges of the box.
//!
//! The reason is mass. A fluid cell sends nine values towards a face; the moving-wall term
//! of the bounce-back, `-6 w_q rho (c_q . u_w)`, sums to zero over those nine links when
//! all of them meet the same wall velocity and that velocity lies in the plane of the
//! face. Three of the nine links of a fluid cell in an edge of the box end in edge cells.
//! Were those at rest under a moving lid, the cell next to one side wall would gain
//! `rho U / 6` per step and the cell next to the opposite side wall would lose it, and
//! the total mass would drift with the density difference between the two ends of the lid.
//!
//! # Open faces and symmetry planes
//!
//! The boundary cells of a velocity inlet, a pressure outlet, a free outflow, a far field
//! and a symmetry plane are fluid cells for the kernels: the fluid next to the face pushes
//! into them, and their macroscopic values stand in the gradient stencil of that fluid.
//! What they send back is set by [`crate::open`] between the steps
//! (`docs/spec/boundary.md` sections 4 and 5). An edge or a corner cell belongs to the
//! face of the highest rank (section 6 of the spec): wall, velocity inlet, far field,
//! pressure outlet, outflow, symmetry; between equal ranks the higher axis, and between
//! two walls the moving one first, as above.

use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, NBR, NBR_SELF, PATCH_CELLS, nbr_index};
use lbm_io::Config;
use lbm_io::config::{BoundaryCondition, Face, LayerConfig, Units};

use crate::error::SimError;
use crate::grid::Grid;

/// Rows of the wall-velocity table of a level: row 0 is the wall at rest
/// (`docs/spec/layout.md` section 5), row `1 + slot` belongs to the boundary cells of
/// `slot`. The row of slot 13 (no direction) is never used.
pub const WALL_ROWS: usize = 1 + NBR;

/// What a face of the domain box is. Values are in SI units; velocities and pressures of
/// open faces are those of the inertial frame (`lbm_io::config::BoundaryCondition`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FaceCondition {
    /// The axis wraps around: there is no boundary layer on this face.
    Periodic,
    /// No-slip wall moving in its own plane with `velocity` in m/s.
    Wall { velocity: [f64; 3] },
    /// Mirror plane.
    Symmetry,
    /// Prescribed velocity (m/s) and normal derivative of the pressure (Pa/m).
    VelocityInlet {
        velocity: [f64; 3],
        pressure_gradient: f64,
    },
    /// Prescribed pressure (Pa) and normal derivative of the velocity (1/s).
    PressureOutlet {
        pressure: f64,
        velocity_gradient: [f64; 3],
    },
    /// Prescribed normal derivatives of pressure (Pa/m) and velocity (1/s).
    Outflow {
        pressure_gradient: f64,
        velocity_gradient: [f64; 3],
    },
    /// Prescribed velocity (m/s) and pressure (Pa).
    FarField { velocity: [f64; 3], pressure: f64 },
}

impl FaceCondition {
    /// Rank of the face for the edges and corners it shares with other faces
    /// (`docs/spec/boundary.md` section 6): the higher one owns them.
    pub fn rank(&self) -> u8 {
        match self {
            FaceCondition::Wall { .. } => 6,
            FaceCondition::VelocityInlet { .. } => 5,
            FaceCondition::FarField { .. } => 4,
            FaceCondition::PressureOutlet { .. } => 3,
            FaceCondition::Outflow { .. } => 2,
            FaceCondition::Symmetry => 1,
            FaceCondition::Periodic => 0,
        }
    }

    pub fn is_wall(&self) -> bool {
        matches!(self, FaceCondition::Wall { .. })
    }

    /// True for the four kinds through which fluid enters or leaves.
    pub fn is_open(&self) -> bool {
        matches!(
            self,
            FaceCondition::VelocityInlet { .. }
                | FaceCondition::PressureOutlet { .. }
                | FaceCondition::Outflow { .. }
                | FaceCondition::FarField { .. }
        )
    }

    /// True for the faces whose boundary cells are fluid cells for the kernels: the open
    /// faces and symmetry planes.
    pub fn has_fluid_boundary_cells(&self) -> bool {
        self.is_open() || matches!(self, FaceCondition::Symmetry)
    }

    /// The commanded velocity of the face in m/s: that of a wall, an inlet or the far
    /// field; zero for the others.
    pub fn velocity(&self) -> [f64; 3] {
        match self {
            FaceCondition::Wall { velocity }
            | FaceCondition::VelocityInlet { velocity, .. }
            | FaceCondition::FarField { velocity, .. } => *velocity,
            _ => [0.0; 3],
        }
    }

    /// The commanded pressure (Pa) and normal pressure derivative (Pa/m) of the face.
    pub fn pressure_and_gradient(&self) -> (f64, f64) {
        match self {
            FaceCondition::VelocityInlet {
                pressure_gradient, ..
            }
            | FaceCondition::Outflow {
                pressure_gradient, ..
            } => (0.0, *pressure_gradient),
            FaceCondition::PressureOutlet { pressure, .. }
            | FaceCondition::FarField { pressure, .. } => (*pressure, 0.0),
            _ => (0.0, 0.0),
        }
    }

    /// The commanded normal derivative of the velocity (1/s) of the face.
    pub fn velocity_gradient(&self) -> [f64; 3] {
        match self {
            FaceCondition::PressureOutlet {
                velocity_gradient, ..
            }
            | FaceCondition::Outflow {
                velocity_gradient, ..
            } => *velocity_gradient,
            _ => [0.0; 3],
        }
    }
}

/// What a cell of the padded box is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellClass {
    Fluid,
    /// First layer outside the domain; `slot` encodes the faces it lies outside of.
    Boundary {
        slot: u8,
    },
    Inactive,
}

/// The conditions on the six faces of the domain box.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainBoundary {
    /// In the order of [`Face::ALL`].
    faces: [FaceCondition; 6],
    /// The absorbing layer in front of each face, in the order of [`Face::ALL`].
    layers: [Option<LayerConfig>; 6],
}

/// The face of the domain on `axis` at the lower (`false`) or upper end.
fn face_of(axis: usize, upper: bool) -> Face {
    Face::ALL[2 * axis + usize::from(upper)]
}

/// Position of `face` in [`Face::ALL`].
fn index_of(face: Face) -> usize {
    2 * face.axis() + usize::from(face.is_max())
}

/// The direction (-1, 0 or +1) of `slot` along each axis.
fn slot_directions(slot: usize) -> [i32; 3] {
    [
        (slot % 3) as i32 - 1,
        ((slot / 3) % 3) as i32 - 1,
        (slot / 9) as i32 - 1,
    ]
}

impl DomainBoundary {
    /// Reads the six faces and their absorbing layers. A layer with added viscosity is
    /// refused: the kernels have one viscosity per level.
    pub fn from_config(config: &Config) -> Result<DomainBoundary, SimError> {
        let mut faces = [FaceCondition::Periodic; 6];
        let mut layers: [Option<LayerConfig>; 6] = Default::default();
        for (i, face) in Face::ALL.into_iter().enumerate() {
            let condition = config.face(face);
            faces[i] = match condition {
                BoundaryCondition::Periodic {} => FaceCondition::Periodic,
                BoundaryCondition::Wall { velocity } => FaceCondition::Wall { velocity },
                BoundaryCondition::Symmetry {} => FaceCondition::Symmetry,
                BoundaryCondition::VelocityInlet {
                    velocity,
                    pressure_gradient,
                    ..
                } => FaceCondition::VelocityInlet {
                    velocity,
                    pressure_gradient,
                },
                BoundaryCondition::PressureOutlet {
                    pressure,
                    velocity_gradient,
                    ..
                } => FaceCondition::PressureOutlet {
                    pressure,
                    velocity_gradient,
                },
                BoundaryCondition::Outflow {
                    pressure_gradient,
                    velocity_gradient,
                    ..
                } => FaceCondition::Outflow {
                    pressure_gradient,
                    velocity_gradient,
                },
                BoundaryCondition::FarField {
                    velocity, pressure, ..
                } => FaceCondition::FarField { velocity, pressure },
            };
            if let Some(layer) = condition.layer() {
                if layer.viscosity_added.is_some() || layer.viscosity_thickness.is_some() {
                    return Err(SimError::Unsupported(format!(
                        "boundary.{}.layer.viscosity_added: the viscosity of a level is one number in the kernels, so an absorbing layer cannot raise it locally",
                        face.key()
                    )));
                }
                layers[i] = Some(layer.clone());
            }
        }
        Ok(DomainBoundary { faces, layers })
    }

    /// The absorbing layer in front of `face`, if it has one.
    pub fn layer(&self, face: Face) -> Option<&LayerConfig> {
        self.layers[index_of(face)].as_ref()
    }

    /// True when some face is open or a symmetry plane.
    pub fn has_open_faces(&self) -> bool {
        self.faces
            .iter()
            .any(FaceCondition::has_fluid_boundary_cells)
    }

    /// The commanded velocity of every face in m/s, in the order of [`Face::ALL`]: walls,
    /// inlets and far fields; zero for the others.
    pub fn face_velocities(&self) -> [[f64; 3]; 6] {
        self.faces.map(|face| face.velocity())
    }

    /// `[pressure (Pa), normal pressure derivative (Pa/m), 0]` of every face.
    pub fn face_pressures(&self) -> [[f64; 3]; 6] {
        self.faces.map(|face| {
            let (p, g) = face.pressure_and_gradient();
            [p, g, 0.0]
        })
    }

    /// The normal velocity derivative (1/s) of every face.
    pub fn face_velocity_gradients(&self) -> [[f64; 3]; 6] {
        self.faces.map(|face| face.velocity_gradient())
    }

    /// The faces in the order of [`Face::ALL`].
    pub fn faces(&self) -> &[FaceCondition; 6] {
        &self.faces
    }

    /// The condition on `face`.
    pub fn face(&self, face: Face) -> FaceCondition {
        self.faces[index_of(face)]
    }

    /// The wall velocity of every face in m/s, in the order of [`Face::ALL`]; zero for
    /// faces that are not walls.
    pub fn wall_velocities(&self) -> [[f64; 3]; 6] {
        self.faces.map(|face| match face {
            FaceCondition::Wall { velocity } => velocity,
            _ => [0.0; 3],
        })
    }

    /// The walls whose configured velocity is not zero, in the order of [`Face::ALL`].
    pub fn moving_walls(&self) -> [bool; 6] {
        self.wall_velocities().map(|velocity| velocity != [0.0; 3])
    }

    /// Classifies a cell from its distance outside the domain ([`Grid::outside`]).
    pub fn classify(outside: [i64; 3]) -> CellClass {
        if outside == [0; 3] {
            return CellClass::Fluid;
        }
        if outside.iter().any(|d| d.abs() >= 2) {
            return CellClass::Inactive;
        }
        let slot = nbr_index(outside[0] as i32, outside[1] as i32, outside[2] as i32);
        CellClass::Boundary { slot: slot as u8 }
    }

    /// The faces a boundary cell of `slot` lies outside of, lowest axis first.
    pub fn faces_of_slot(slot: usize) -> Vec<Face> {
        let s = slot_directions(slot);
        (0..3)
            .filter(|&a| s[a] != 0)
            .map(|a| face_of(a, s[a] > 0))
            .collect()
    }

    /// The face whose wall the boundary cells of `slot` belong to: the moving wall, and
    /// the face of the highest axis when several walls move or none does (see the module
    /// documentation). `None` for the centre slot.
    pub fn owner(&self, slot: usize) -> Option<Face> {
        self.owner_of(slot, self.moving_walls())
    }

    /// The face that owns the boundary cells of `slot` (`docs/spec/boundary.md`
    /// section 6) when the walls marked in `moving` move: the highest rank, between two
    /// walls the moving one, and otherwise the higher axis. With walls only it is
    /// [`DomainBoundary::owner_among`].
    pub fn owner_of(&self, slot: usize, moving: [bool; 6]) -> Option<Face> {
        let mut best: Option<(Face, (u8, bool))> = None;
        for face in Self::faces_of_slot(slot) {
            let condition = self.face(face);
            let key = (
                condition.rank(),
                condition.is_wall() && moving[index_of(face)],
            );
            // faces come lowest axis first, so `>=` gives ties to the higher axis
            if best.is_none_or(|(_, b)| key >= b) {
                best = Some((face, key));
            }
        }
        best.map(|(face, _)| face)
    }

    /// [`DomainBoundary::owner`] when the walls marked in `moving` (in the order of
    /// [`Face::ALL`]) are the moving ones.
    pub fn owner_among(slot: usize, moving: [bool; 6]) -> Option<Face> {
        let faces = Self::faces_of_slot(slot);
        faces
            .iter()
            .rev()
            .find(|face| moving[index_of(**face)])
            .or(faces.last())
            .copied()
    }

    /// The flag of a cell. Boundary cells of walls are solid with the table row of their
    /// slot.
    pub fn flag(class: CellClass) -> u8 {
        match class {
            CellClass::Fluid => FLAG_FLUID,
            CellClass::Inactive => FLAG_INACTIVE,
            CellClass::Boundary { slot } => slot + 2,
        }
    }

    /// The slot of a solid boundary flag written by [`DomainBoundary::flag`].
    pub fn slot_of_flag(flag: u8) -> Option<usize> {
        (2..2 + NBR as u8)
            .contains(&flag)
            .then(|| flag as usize - 2)
    }

    /// Flags of every cell of `level`, `[patch][cell]`, as the kernels see them: the
    /// boundary cells owned by an open face or a symmetry plane are fluid.
    pub fn flags(&self, grid: &Grid, level: usize) -> Vec<u8> {
        let patches = grid.level_patches(level);
        let mut flags = vec![FLAG_FLUID; patches * PATCH_CELLS];
        for p in 0..patches {
            for c in 0..PATCH_CELLS {
                let outside = grid.outside(level, grid.cell_position(level, p, c));
                flags[p * PATCH_CELLS + c] = self.flag_of(Self::classify(outside));
            }
        }
        flags
    }

    /// The flag of a cell of this box: [`DomainBoundary::flag`], except that a boundary
    /// cell whose owner is an open face or a symmetry plane is fluid. The owner between
    /// two walls depends on which moves, but both give a solid flag, so the flags never
    /// change during a run.
    pub fn flag_of(&self, class: CellClass) -> u8 {
        if let CellClass::Boundary { slot } = class
            && let Some(face) = self.owner_of(slot as usize, self.moving_walls())
            && self.face(face).has_fluid_boundary_cells()
        {
            return FLAG_FLUID;
        }
        Self::flag(class)
    }

    /// The wall-velocity table in lattice units for the walls as configured:
    /// [`WALL_ROWS`] rows, see there.
    pub fn wall_table(&self, units: &Units) -> Vec<[f64; 3]> {
        self.wall_table_at(units, self.wall_velocities(), self.moving_walls())
    }

    /// The wall-velocity table at one instant of a transition: the walls move with
    /// `velocities` (m/s, in the order of [`Face::ALL`]) and edges and corners go to the
    /// walls marked in `moving`.
    ///
    /// Which walls move is not read off `velocities`: a wall on its way to the opposite
    /// direction passes through zero, and its edges must not change hands for that step.
    pub fn wall_table_at(
        &self,
        units: &Units,
        velocities: [[f64; 3]; 6],
        moving: [bool; 6],
    ) -> Vec<[f64; 3]> {
        let mut table = vec![[0.0; 3]; WALL_ROWS];
        for slot in (0..NBR).filter(|s| *s != NBR_SELF) {
            if let Some(face) = self.owner_of(slot, moving)
                && let FaceCondition::Wall { .. } = self.face(face)
            {
                table[1 + slot] = units.velocity_to_lattice(velocities[index_of(face)]);
            }
        }
        table
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boundary(lid: Face, velocity: [f64; 3]) -> DomainBoundary {
        let mut faces = [FaceCondition::Wall { velocity: [0.0; 3] }; 6];
        faces[Face::ALL.iter().position(|f| *f == lid).unwrap()] = FaceCondition::Wall { velocity };
        DomainBoundary {
            faces,
            layers: Default::default(),
        }
    }

    #[test]
    fn cells_are_classified_by_their_distance_outside() {
        assert_eq!(DomainBoundary::classify([0, 0, 0]), CellClass::Fluid);
        assert_eq!(
            DomainBoundary::classify([0, 0, 1]),
            CellClass::Boundary {
                slot: nbr_index(0, 0, 1) as u8
            }
        );
        assert_eq!(
            DomainBoundary::classify([-1, 0, 1]),
            CellClass::Boundary {
                slot: nbr_index(-1, 0, 1) as u8
            }
        );
        assert_eq!(DomainBoundary::classify([0, 2, 0]), CellClass::Inactive);
        assert_eq!(DomainBoundary::classify([-1, 0, 4]), CellClass::Inactive);
        // every boundary slot has a distinct solid flag and a table row
        let mut seen = std::collections::BTreeSet::new();
        for slot in (0..NBR).filter(|s| *s != NBR_SELF) {
            let flag = DomainBoundary::flag(CellClass::Boundary { slot: slot as u8 });
            assert!(lbm_core::is_solid(flag) && lbm_core::wall_index(flag) < WALL_ROWS);
            assert_eq!(lbm_core::wall_index(flag), 1 + slot);
            assert_eq!(DomainBoundary::slot_of_flag(flag), Some(slot));
            assert!(seen.insert(flag));
        }
    }

    #[test]
    fn edges_and_corners_belong_to_the_moving_wall() {
        // The lid on any of the six faces owns every edge and corner cell that touches it.
        for lid in Face::ALL {
            let mut velocity = [0.0; 3];
            velocity[(lid.axis() + 1) % 3] = 2.0;
            let b = boundary(lid, velocity);
            for slot in (0..NBR).filter(|s| *s != NBR_SELF) {
                let faces = DomainBoundary::faces_of_slot(slot);
                let owner = b.owner(slot).unwrap();
                if faces.contains(&lid) {
                    assert_eq!(owner, lid, "slot {slot}");
                } else {
                    assert_eq!(owner, *faces.last().unwrap(), "slot {slot}");
                }
            }
        }
        // two moving walls: the higher axis
        let mut b = boundary(Face::Xmin, [0.0, 1.0, 0.0]);
        b.faces[5] = FaceCondition::Wall {
            velocity: [1.0, 0.0, 0.0],
        };
        assert_eq!(b.owner(nbr_index(-1, 0, 1)), Some(Face::Zmax));
        assert_eq!(b.owner(nbr_index(-1, 1, 0)), Some(Face::Xmin));
        assert_eq!(b.owner(nbr_index(1, 1, 0)), Some(Face::Ymax));
        assert_eq!(b.owner(NBR_SELF), None);
    }

    /// The table at an instant of a transition takes the velocities of that instant,
    /// and the edges stay with the walls that are said to move, whatever those
    /// velocities are.
    #[test]
    fn table_of_an_instant_keeps_the_edges_with_the_commanded_walls() {
        let mut b = boundary(Face::Xmin, [0.0, 1.0, 0.0]);
        b.faces[5] = FaceCondition::Wall {
            velocity: [1.0, 0.0, 0.0],
        };
        // one lattice unit of velocity is 2 m/s
        let config = Config::from_toml_str(concat!(
            "[case]\nname = \"t\"\n",
            "[reference]\nlength = 1.0\nvelocity = 1.0\nlattice_velocity = 0.5\n",
            "[fluid]\ndensity = 1.0\nviscosity = 0.01\n",
            "[domain]\nmin = [0.0, 0.0, 0.0]\nmax = [1.0, 1.0, 1.0]\ndx0 = 0.25\n",
        ))
        .unwrap();
        let units = config.units();
        let edge = 1 + nbr_index(-1, 0, 1);
        let lid = 1 + nbr_index(0, 0, 1);
        let side = 1 + nbr_index(-1, 0, 0);
        assert_eq!(b.wall_table(&units)[edge], [0.5, 0.0, 0.0]);
        // the lid passes through zero while the side wall moves on
        let mut velocities = b.wall_velocities();
        velocities[5] = [0.0; 3];
        let table = b.wall_table_at(&units, velocities, b.moving_walls());
        assert_eq!(table[lid], [0.0; 3]);
        assert_eq!(table[edge], [0.0; 3]);
        assert_eq!(table[side], [0.0, 0.5, 0.0]);
        // once the lid is no longer a moving wall the edge goes to the side wall
        let mut moving = b.moving_walls();
        moving[5] = false;
        assert_eq!(
            b.wall_table_at(&units, velocities, moving)[edge],
            [0.0, 0.5, 0.0]
        );
    }
}
