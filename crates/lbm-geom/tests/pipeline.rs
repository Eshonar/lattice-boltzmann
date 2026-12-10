//! File to cut cells: write a shape as STL and OBJ, read it back, and compare the cell data
//! with what the in-memory mesh gives.

use lbm_geom::io::{obj, stl};
use lbm_geom::{
    CutModel, GridFrame, LengthUnit, LoadOptions, MeshFormat, Surface, SurfaceOptions, load_mesh,
    shapes, vec3,
};

/// Every test gets its own directory: tests run in parallel and remove theirs at the end.
fn temp_path(test: &str, name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("lbm-geom-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir.join(name)
}

#[test]
fn files_give_the_same_cells_as_the_mesh() {
    let mesh = shapes::icosphere(vec3(0.02, -0.01, 0.03), 1.0, 4);
    let frame = GridFrame::new(vec3(-2.0, -2.0, -2.0), 0.125);
    let reference = Surface::new(&mesh, SurfaceOptions::default()).summarize_region(
        &frame,
        [0; 3],
        [8; 3],
        CutModel::Plane,
    );

    let bin = temp_path("files", "sphere_bin.stl");
    let asc = temp_path("files", "sphere_ascii.stl");
    let objp = temp_path("files", "sphere.obj");
    stl::write_stl_binary(&bin, &mesh).unwrap();
    stl::write_stl_ascii(&asc, &mesh, "sphere").unwrap();
    obj::write_obj(&objp, &mesh).unwrap();

    for (path, format, tol) in [
        (&bin, MeshFormat::StlBinary, 2e-6), // binary STL stores 32-bit floats
        (&asc, MeshFormat::StlAscii, 1e-9),
        (&objp, MeshFormat::Obj, 1e-9),
    ] {
        let loaded = load_mesh(path, &LoadOptions::default()).unwrap();
        assert_eq!(loaded.format, format);
        assert_eq!(loaded.mesh.triangles.len(), mesh.triangles.len());
        assert!(
            loaded.diagnostics.is_closed_oriented(),
            "{format:?}: {}",
            loaded.diagnostics
        );
        let s = Surface::new(&loaded.mesh, SurfaceOptions::default()).summarize_region(
            &frame,
            [0; 3],
            [8; 3],
            CutModel::Plane,
        );
        let dv = (s.fluid_volume - reference.fluid_volume).abs() / reference.fluid_volume;
        let da = (s.wall_area - reference.wall_area).abs() / reference.wall_area;
        println!(
            "{format:?}: fluid volume differs by {dv:.2e}, wall area by {da:.2e} (tol {tol:.0e})"
        );
        assert!(dv < tol && da < tol);
        assert_eq!(s.mixed_patches, reference.mixed_patches);
    }
    let _ = std::fs::remove_dir_all(bin.parent().unwrap());
}

#[test]
fn millimetre_file_is_converted_to_metres() {
    // a 1000 mm cube written in millimetres
    let cube_mm = shapes::cuboid(vec3(0.0, 0.0, 0.0), vec3(1000.0, 1000.0, 1000.0));
    let path = temp_path("mm", "cube_mm.stl");
    stl::write_stl_binary(&path, &cube_mm).unwrap();
    let opts = LoadOptions {
        unit: LengthUnit::Millimeter,
        ..LoadOptions::default()
    };
    let loaded = load_mesh(&path, &opts).unwrap();
    assert!((loaded.mesh.signed_volume() - 1.0).abs() < 1e-6);
    let surf = Surface::new(&loaded.mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(-1.0, -1.0, -1.0), 0.25);
    let s = surf.summarize_region(&frame, [0; 3], [3; 3], CutModel::Plane);
    println!(
        "mm cube: fluid volume {:.9} (exact 26), wall area {:.9} (exact 6)",
        s.fluid_volume, s.wall_area
    );
    assert!((s.fluid_volume - 26.0).abs() < 1e-5);
    assert!((s.wall_area - 6.0).abs() < 1e-5);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn reconstructed_wall_goes_through_a_file() {
    // the wall as the grid sees it, written as STL and read back as an ordinary mesh
    let mesh = shapes::icosphere(vec3(0.02, -0.01, 0.03), 1.0, 5);
    let frame = GridFrame::new(vec3(-2.0, -2.0, -2.0), 0.0625);
    let surf = Surface::new(&mesh, SurfaceOptions::default());
    let wall = surf.wall_mesh(
        &frame,
        [0; 3],
        [16; 3],
        CutModel::Curved { subdivisions: 2 },
    );
    let path = temp_path("wall", "wall.stl");
    stl::write_stl_binary(&path, &wall.to_tri_mesh()).unwrap();
    let raw = LoadOptions {
        clean: false,
        ..Default::default()
    };
    let loaded = load_mesh(&path, &raw).unwrap();
    assert_eq!(loaded.raw_triangles, wall.triangles.len());
    let (a, b) = (loaded.mesh.area(), wall.area());
    println!(
        "reconstructed wall: {} triangles, area {b:.6} (input mesh {:.6}), from the file {a:.6}",
        wall.triangles.len(),
        mesh.area()
    );
    assert!((a - b).abs() < 1e-5 * b);
    assert!((b / mesh.area() - 1.0).abs() < 2e-3);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
