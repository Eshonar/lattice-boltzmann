//! The boundary layer: which cells are solid, which wall they belong to, and where the
//! wall is.

mod common;

use common::{Case, advance};
use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, PATCH_CELLS};
use lbm_sim::{Owner, WALL_ROWS};

#[test]
fn boundary_layer_of_a_closed_box() {
    let n = 8i64;
    let case = Case::cube("layer", n as u32);
    let sim = case.simulation(Owner::Cpu);
    let grid = sim.grid();
    assert_eq!(grid.pad(), [1, 1, 1]);
    assert_eq!(grid.level_patches(0), 4 * 4 * 4);
    assert_eq!(sim.wall_table(0).len(), WALL_ROWS);
    let lid = 0.05;
    let (mut fluid, mut solid, mut inactive, mut moving) = (0, 0, 0, 0);
    let flags = sim.flags(0);
    for p in 0..grid.level_patches(0) {
        for c in 0..PATCH_CELLS {
            let x = grid.cell_position(0, p, c);
            let flag = flags[p * PATCH_CELLS + c];
            let inside = x.iter().all(|v| (0..n).contains(v));
            let in_layer = x.iter().all(|v| (-1..=n).contains(v));
            match flag {
                FLAG_FLUID => {
                    assert!(inside, "fluid cell at {x:?}");
                    fluid += 1;
                }
                FLAG_INACTIVE => {
                    assert!(!in_layer, "inactive cell at {x:?}");
                    inactive += 1;
                }
                row => {
                    assert!(in_layer && !inside, "solid cell at {x:?}");
                    solid += 1;
                    // The layer above the lid moves, edges and corners included; every
                    // other wall is at rest.
                    let expected = if x[2] == n { [lid, 0.0, 0.0] } else { [0.0; 3] };
                    assert_eq!(
                        sim.wall_table(0)[row as usize - 1],
                        expected,
                        "wall cell at {x:?}"
                    );
                    moving += usize::from(x[2] == n);
                }
            }
        }
    }
    println!(
        "closed box of {n}^3 cells: {fluid} fluid, {solid} solid ({moving} on the lid), {inactive} inactive"
    );
    assert_eq!(fluid, n.pow(3) as usize);
    assert_eq!(solid, ((n + 2).pow(3) - n.pow(3)) as usize);
    assert_eq!(moving, ((n + 2) * (n + 2)) as usize);
    assert_eq!(fluid + solid + inactive, 64 * PATCH_CELLS);
    assert_eq!(sim.fluid_cells(0), fluid as u64);
}

#[test]
fn periodic_axes_have_no_boundary_layer() {
    let mut case = Case::cube("layer_periodic", 8);
    case.cells = [8, 4, 8];
    case.periodic = [false, true, false];
    let sim = case.simulation(Owner::Cpu);
    assert_eq!(sim.grid().pad(), [1, 0, 1]);
    assert_eq!(sim.grid().level_patches(0), 4 * 4);
    let flags = sim.flags(0);
    let count = |f: &dyn Fn(u8) -> bool| flags.iter().filter(|v| f(**v)).count();
    let fluid = count(&|v| v == FLAG_FLUID);
    let inactive = count(&|v| v == FLAG_INACTIVE);
    let solid = flags.len() - fluid - inactive;
    println!("8 x 4 x 8 cells, y periodic: {fluid} fluid, {solid} solid, {inactive} inactive");
    assert_eq!(fluid, 8 * 4 * 8);
    assert_eq!(solid, (10 * 10 - 8 * 8) * 4);
}

/// Largest deviation of the steady plane Couette profile from the straight line between
/// the two faces of the domain, over the lid speed, with the largest `|v|` and `|w|` and
/// the density deviation of the cell row next to the lid.
fn couette(n: usize, lattice_velocity: f64) -> (f64, f64, f64) {
    let mut case = Case::cube("couette", n as u32);
    case.cells = [4, 4, n as u32];
    case.periodic = [true, true, false];
    case.lattice_velocity = lattice_velocity;
    // lattice viscosity 0.16: 40000 steps are 25 diffusion times H^2 / nu
    case.viscosity = 0.16 / (lattice_velocity * n as f64);
    let mut sim = case.simulation(Owner::Cpu);
    advance(&mut sim, 40_000);
    let dense = sim.dense_macros().unwrap();
    let (mut line, mut cross) = (0.0f64, 0.0f64);
    for k in 0..n {
        let exact = lattice_velocity * (k as f64 + 0.5) / n as f64;
        for j in 0..4 {
            for i in 0..4 {
                let m = dense.at(i, j, k);
                line = line.max((m[1] - exact).abs() / lattice_velocity);
                cross = cross.max(m[2].abs()).max(m[3].abs());
            }
        }
    }
    (line, cross, dense.at(0, 0, n - 1)[0])
}

/// Plane Couette flow between the wall at `zmin` and the moving wall at `zmax`. The
/// steady profile is linear from 0 on the lower face of the domain to the lid speed on
/// the upper face, so its values at the cell centres show where the walls are.
///
/// The line is not met to rounding: the cells next to the lid are slightly less dense,
/// and since the moving-wall term of the bounce-back carries the local density, the lid
/// drives the fluid that much less. The deviation is of second order in the lattice
/// velocity, which the second run shows.
#[test]
fn couette_profile_puts_the_walls_on_the_domain_faces() {
    let n = 16;
    let (line, cross, drho) = couette(n, 0.05);
    let (line_half, _, drho_half) = couette(n, 0.025);
    let misplaced = 0.5 / n as f64;
    let tolerance = 1e-4;
    println!(
        "Couette, {n} cells, lid at 0.05: max |u - U z/H| / U = {line:.3e} (tolerance {tolerance:e}; a wall misplaced by half a cell gives {misplaced:.3e}), max |v|, |w| = {cross:.3e}, drho next to the lid {drho:+.3e}"
    );
    println!(
        "Couette, {n} cells, lid at 0.025: max |u - U z/H| / U = {line_half:.3e}, drho next to the lid {drho_half:+.3e}; ratio of the deviations {:.3} (4 for second order in the lid speed)",
        line / line_half
    );
    assert!(line < tolerance);
    assert!(cross < 1e-14);
    assert!((3.5..4.5).contains(&(line / line_half)));
}
