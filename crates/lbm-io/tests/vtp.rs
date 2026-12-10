//! `.vtp` files of the wall surface: written here, read back by `check_vtu.py vtp`,
//! which parses the file the way a VTK reader does and shares no code with the writer.

mod common;

use std::ffi::OsStr;
use std::time::Instant;

use common::{run_script, scratch};
use lbm_io::vtk::{PointPrecision, VtkError};
use lbm_io::{
    FieldError, OutputLayout, PvdIndex, SurfaceArray, SurfaceMesh, VtpOptions, write_vtp,
};

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

/// A wall as the solver holds it: a triangle soup, the element of every triangle, and
/// values per element and per triangle.
struct Wall {
    /// Three per triangle.
    points: Vec<[f64; 3]>,
    element_of: Vec<u32>,
    elements: usize,
    // Per element.
    pressure: Vec<f64>,
    shear: Vec<[f64; 3]>,
    area: Vec<[f32; 3]>,
    level: Vec<u8>,
    // Per triangle.
    y_plus: Vec<f32>,
    piece: Vec<i32>,
    normal: Vec<[f64; 3]>,
}

/// `elements` wall cells along a wavy wall; cell `e` contributes 1 + e mod 3 triangles.
fn wall(elements: usize) -> Wall {
    let dx = 0.05;
    let mut wall = Wall {
        points: Vec::new(),
        element_of: Vec::new(),
        elements,
        pressure: Vec::new(),
        shear: Vec::new(),
        area: Vec::new(),
        level: Vec::new(),
        y_plus: Vec::new(),
        piece: Vec::new(),
        normal: Vec::new(),
    };
    for e in 0..elements {
        let x = dx * (e % 97) as f64;
        let y = dx * (e / 97) as f64;
        let z = 0.3 + 0.02 * (0.37 * e as f64).sin();
        wall.pressure.push(101_325.0 + 12.5 * (e as f64).cos());
        wall.shear
            .push([0.4 + 0.001 * e as f64, -0.1, 0.02 * (e as f64).sin()]);
        wall.area
            .push([0.0, 1.0e-4 * e as f32, dx as f32 * dx as f32]);
        wall.level.push((e % 4) as u8);
        for k in 0..1 + e % 3 {
            // A fan of triangles over the cell face, tilted with the wall.
            let a = [x, y, z];
            let b = [x + dx, y + dx * k as f64 / 3.0, z + 0.004];
            let c = [x + dx, y + dx * (k + 1) as f64 / 3.0, z - 0.003];
            wall.points.extend([a, b, c]);
            wall.element_of.push(e as u32);
            wall.y_plus.push(30.0 + e as f32 + 0.25 * k as f32);
            wall.piece.push(k as i32 - 1);
            wall.normal.push([0.1 * k as f64, -0.2, 0.97]);
        }
    }
    wall
}

/// Writes the wall with every kind of array, then has the Python reader compare the file
/// with values computed here triangle by triangle.
fn write_and_check(name: &str, options: &VtpOptions, point_type: &str, index_type: &str) {
    let dir = scratch(name);
    let mut wall = wall(40);
    // Values a bit-exact copy must preserve.
    wall.pressure[3] = f64::from_bits(0x7ff8_0000_0000_1234);
    wall.pressure[4] = -0.0;
    wall.pressure[5] = f64::NEG_INFINITY;
    wall.normal[7] = [f64::MIN_POSITIVE / 2.0, -0.0, f64::MAX];

    let mesh = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of, wall.elements);
    let arrays = [
        SurfaceArray::per_element("pressure", &wall.pressure),
        SurfaceArray::per_element("pressure_coefficient", &wall.pressure)
            .scaled(1.0 / 61.25, -101_325.0 / 61.25)
            .as_f32(),
        SurfaceArray::per_element_vectors("wall_shear_stress", &wall.shear).as_f32(),
        SurfaceArray::per_triangle("y_plus", &wall.y_plus),
        SurfaceArray::per_element_vectors("area_vector", &wall.area).scaled(2.0, 0.0),
        SurfaceArray::per_element("level", &wall.level),
        SurfaceArray::per_triangle("piece", &wall.piece),
        SurfaceArray::per_triangle_vectors("normal", &wall.normal),
    ];
    let path = dir.join("wall.vtp");
    let summary = write_vtp(&path, &mesh, &arrays, options).unwrap();

    // What the file must contain, computed without the writer.
    let triangles = wall.element_of.len();
    let mut pressure = Vec::new();
    let mut coefficient = Vec::new();
    let mut shear = Vec::new();
    let mut y_plus = Vec::new();
    let mut area = Vec::new();
    let mut level = Vec::new();
    let mut piece = Vec::new();
    let mut normal = Vec::new();
    let mut element = Vec::new();
    for t in 0..triangles {
        let e = wall.element_of[t] as usize;
        pressure.extend(wall.pressure[e].to_le_bytes());
        let cp = wall.pressure[e] * (1.0 / 61.25) + (-101_325.0 / 61.25);
        coefficient.extend((cp as f32).to_le_bytes());
        for k in 0..3 {
            shear.extend((wall.shear[e][k] as f32).to_le_bytes());
            area.extend(((f64::from(wall.area[e][k]) * 2.0 + 0.0) as f32).to_le_bytes());
            normal.extend(wall.normal[t][k].to_le_bytes());
        }
        y_plus.extend(wall.y_plus[t].to_le_bytes());
        level.push(wall.level[e]);
        piece.extend(wall.piece[t].to_le_bytes());
        element.extend(wall.element_of[t].to_le_bytes());
    }
    let array = |name: &str, kind: &str, components: usize, bytes: &[u8]| serde_json::json!({ "name": name, "type": kind, "components": components, "hex": hex(bytes) });
    let mut expected_arrays = vec![
        array("pressure", "Float64", 1, &pressure),
        array("pressure_coefficient", "Float32", 1, &coefficient),
        array("wall_shear_stress", "Float32", 3, &shear),
        array("y_plus", "Float32", 1, &y_plus),
        array("area_vector", "Float32", 3, &area),
        array("level", "UInt8", 1, &level),
        array("piece", "Int32", 1, &piece),
        array("normal", "Float64", 3, &normal),
    ];
    if options.element_array {
        expected_arrays.push(array("element", "UInt32", 1, &element));
    }
    let expected_triangles: Vec<&[[f64; 3]]> = wall.points.chunks(3).collect();
    let expect = serde_json::json!({
        "compressed": options.compression.is_some(),
        "point_type": point_type,
        "index_type": index_type,
        "time": options.time,
        "step": options.step,
        "arrays": expected_arrays,
        "triangles": expected_triangles,
    });
    let expect_path = dir.join("expect.json");
    std::fs::write(&expect_path, expect.to_string()).unwrap();

    let report = run_script(
        "check_vtu.py",
        &[OsStr::new("vtp"), path.as_os_str(), expect_path.as_os_str()],
    );
    let report: serde_json::Value = serde_json::from_str(report.trim()).unwrap();
    println!("{name}: {report}");
    assert_eq!(report["ok"], true);
    assert_eq!(report["triangles"], triangles);
    assert_eq!(report["points"], 3 * triangles);
    assert_eq!(
        report["arrays"],
        expected_arrays.len() + 3,
        "cell arrays, points, connectivity, offsets"
    );
    assert_eq!(summary.triangles, triangles as u64);
    assert_eq!(summary.points, 3 * triangles as u64);
    assert_eq!(summary.elements, wall.elements as u64);
    assert_eq!(summary.bytes, std::fs::metadata(&path).unwrap().len());
    assert_eq!(report["file_bytes"], summary.bytes);
    // 8 bytes of pressure, 4 of Cp, 12 of shear, 4 of y+, 12 of area, 1 of level, 4 of
    // piece and 24 of normal per triangle, 4 more with the element array.
    let per_triangle = 8 + 4 + 12 + 4 + 12 + 1 + 4 + 24 + if options.element_array { 4 } else { 0 };
    let point_bytes = if point_type == "Float32" { 4 } else { 8 };
    let index_bytes = if index_type == "Int32" { 4 } else { 8 };
    let decoded = triangles * (per_triangle + 9 * point_bytes + 4 * index_bytes);
    assert_eq!(report["decoded_bytes"], decoded);
    assert!(
        !dir.join("wall.vtp.tmp").exists(),
        "the temporary file was left behind"
    );
}

#[test]
fn raw_file_is_read_back_by_an_independent_reader() {
    let options = VtpOptions {
        compression: None,
        time: Some(0.125),
        step: Some(4000),
        ..VtpOptions::default()
    };
    write_and_check("vtp_raw", &options, "Float32", "Int32");
}

#[test]
fn compressed_file_is_read_back_by_an_independent_reader() {
    // Blocks of 64 bytes: every array spans several blocks, most with a partial last one.
    let options = VtpOptions {
        compression: Some(6),
        block_size: 64,
        element_array: true,
        time: Some(2.5),
        step: Some(80_000),
        ..VtpOptions::default()
    };
    write_and_check("vtp_zlib", &options, "Float32", "Int32");
    // The default options: zlib level 1 in blocks of 1 MiB.
    write_and_check("vtp_default", &VtpOptions::default(), "Float32", "Int32");
}

#[test]
fn wide_indices_and_double_points_are_read_back() {
    let options = VtpOptions {
        compression: Some(1),
        block_size: 4096,
        point_precision: PointPrecision::F64,
        wide_indices: true,
        element_array: true,
        ..VtpOptions::default()
    };
    write_and_check("vtp_wide", &options, "Float64", "Int64");
}

#[test]
fn a_wall_without_triangles_gives_a_valid_empty_file() {
    let dir = scratch("vtp_empty");
    let none: [f64; 0] = [];
    for (name, compression) in [("raw.vtp", None), ("zlib.vtp", Some(1))] {
        let mesh = SurfaceMesh::new(&[]).with_elements(&[], 0);
        let arrays = [SurfaceArray::per_element("pressure", &none[..])];
        let options = VtpOptions {
            compression,
            element_array: true,
            step: Some(0),
            ..VtpOptions::default()
        };
        let path = dir.join(name);
        let summary = write_vtp(&path, &mesh, &arrays, &options).unwrap();
        assert_eq!(
            (summary.triangles, summary.points, summary.elements),
            (0, 0, 0)
        );
        let expect = serde_json::json!({
            "compressed": compression.is_some(),
            "point_type": "Float32",
            "index_type": "Int32",
            "time": null,
            "step": 0,
            "arrays": [
                { "name": "pressure", "type": "Float64", "components": 1, "hex": "" },
                { "name": "element", "type": "UInt32", "components": 1, "hex": "" },
            ],
            "triangles": [],
        });
        let expect_path = dir.join("expect.json");
        std::fs::write(&expect_path, expect.to_string()).unwrap();
        let report = run_script(
            "check_vtu.py",
            &[OsStr::new("vtp"), path.as_os_str(), expect_path.as_os_str()],
        );
        println!("{name}: {}", report.trim());
    }
}

#[test]
fn triangles_kept_in_another_vector_type_are_written_without_a_copy() {
    // The shape of a geometry crate's point type.
    #[derive(Clone, Copy)]
    struct Vec3 {
        x: f64,
        y: f64,
        z: f64,
    }
    let wall = wall(12);
    let soup: Vec<[Vec3; 3]> = wall
        .points
        .chunks(3)
        .map(|t| {
            [0, 1, 2].map(|k| Vec3 {
                x: t[k][0],
                y: t[k][1],
                z: t[k][2],
            })
        })
        .collect();
    let corner = |t: usize, k: usize| {
        let p = soup[t][k];
        [p.x, p.y, p.z]
    };
    let dir = scratch("vtp_from_fn");
    let arrays = [SurfaceArray::per_element("pressure", &wall.pressure).as_f32()];
    let options = VtpOptions::default();
    let from_fn =
        SurfaceMesh::from_fn(soup.len(), &corner).with_elements(&wall.element_of, wall.elements);
    write_vtp(&dir.join("fn.vtp"), &from_fn, &arrays, &options).unwrap();
    let from_slice = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of, wall.elements);
    write_vtp(&dir.join("slice.vtp"), &from_slice, &arrays, &options).unwrap();
    assert_eq!(
        std::fs::read(dir.join("fn.vtp")).unwrap(),
        std::fs::read(dir.join("slice.vtp")).unwrap()
    );
}

#[test]
fn input_that_does_not_fit_is_refused_and_leaves_no_file() {
    let dir = scratch("vtp_errors");
    let wall = wall(6);
    let path = dir.join("wall.vtp");
    let options = VtpOptions::default();
    let mesh = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of, wall.elements);
    let refused = |what: &str, result: Result<lbm_io::VtpSummary, VtkError>| -> VtkError {
        let error = result.expect_err(what);
        println!("{what:44} -> {error}");
        assert!(!path.exists(), "{what}: a file was written");
        assert!(
            !dir.join("wall.vtp.tmp").exists(),
            "{what}: a temporary file was left"
        );
        error
    };

    // Points that are not whole triangles.
    let cut = SurfaceMesh::new(&wall.points[..wall.points.len() - 1]);
    let error = refused("a corner is missing", write_vtp(&path, &cut, &[], &options));
    assert!(matches!(error, VtkError::Field(FieldError::Length { .. })));

    // A coordinate that is not a number.
    let mut broken = wall.points.clone();
    broken[4][1] = f64::NAN;
    let error = refused(
        "a NaN coordinate",
        write_vtp(&path, &SurfaceMesh::new(&broken), &[], &options),
    );
    assert!(error.to_string().contains("triangle 1"), "{error}");

    // element_of of the wrong length, and an element index that does not exist.
    let short = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of[1..], wall.elements);
    let error = refused(
        "element_of is too short",
        write_vtp(&path, &short, &[], &options),
    );
    assert!(matches!(error, VtkError::Field(FieldError::Length { .. })));
    let few = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of, wall.elements - 1);
    let error = refused(
        "an element index out of range",
        write_vtp(&path, &few, &[], &options),
    );
    assert!(error.to_string().contains("element 5"), "{error}");

    // Arrays of the wrong length for where they belong.
    let per_triangle = [SurfaceArray::per_triangle("pressure", &wall.pressure)];
    let error = refused(
        "per-element data given per triangle",
        write_vtp(&path, &mesh, &per_triangle, &options),
    );
    assert!(
        matches!(
            error,
            VtkError::Field(FieldError::Length {
                expected: 12,
                got: 6,
                ..
            })
        ),
        "{error:?}"
    );
    let per_element = [SurfaceArray::per_element("y_plus", &wall.y_plus)];
    let error = refused(
        "per-triangle data given per element",
        write_vtp(&path, &mesh, &per_element, &options),
    );
    assert!(
        matches!(
            error,
            VtkError::Field(FieldError::Length {
                expected: 6,
                got: 12,
                ..
            })
        ),
        "{error:?}"
    );

    // Per-element data without the map from triangles to elements.
    let plain = SurfaceMesh::new(&wall.points);
    let arrays = [SurfaceArray::per_element("pressure", &wall.pressure)];
    let error = refused(
        "per-element data, mesh without elements",
        write_vtp(&path, &plain, &arrays, &options),
    );
    assert!(matches!(
        error,
        VtkError::Field(FieldError::BadField { .. })
    ));
    let with_element = VtpOptions {
        element_array: true,
        ..VtpOptions::default()
    };
    let error = refused(
        "element array, mesh without elements",
        write_vtp(&path, &plain, &[], &with_element),
    );
    assert!(matches!(error, VtkError::BadOption(_)));

    // Names: empty, twice, or the one the element array uses.
    let twice = [
        SurfaceArray::per_element("pressure", &wall.pressure),
        SurfaceArray::per_triangle("pressure", &wall.y_plus),
    ];
    let error = refused(
        "a name used twice",
        write_vtp(&path, &mesh, &twice, &options),
    );
    assert!(matches!(error, VtkError::BadName(_)));
    let reserved = [SurfaceArray::per_triangle("element", &wall.piece)];
    let error = refused(
        "the reserved name",
        write_vtp(&path, &mesh, &reserved, &with_element),
    );
    assert!(matches!(error, VtkError::BadName(_)));
    let unnamed = [SurfaceArray::per_triangle("", &wall.piece)];
    refused("an empty name", write_vtp(&path, &mesh, &unnamed, &options));

    // A scale on integers, a component count that is not 1 or 3, bad encodings.
    let scaled = [SurfaceArray::per_element("level", &wall.level).scaled(2.0, 0.0)];
    refused(
        "a scale on integer data",
        write_vtp(&path, &mesh, &scaled, &options),
    );
    let mut pairs = SurfaceArray::per_triangle("pairs", &wall.y_plus);
    pairs.components = 2;
    refused(
        "two components",
        write_vtp(&path, &mesh, &[pairs], &options),
    );
    let odd_block = VtpOptions {
        block_size: 100,
        ..VtpOptions::default()
    };
    let error = refused(
        "a block size that is no multiple of 8",
        write_vtp(&path, &mesh, &[], &odd_block),
    );
    assert!(matches!(error, VtkError::BadOption(_)));
    let level_0 = VtpOptions {
        compression: Some(0),
        ..VtpOptions::default()
    };
    refused("zlib level 0", write_vtp(&path, &mesh, &[], &level_0));

    // With the input put right the same call writes the file.
    write_vtp(&path, &mesh, &arrays, &options).unwrap();
    assert!(path.is_file());
}

#[test]
fn point_precision_is_chosen_from_the_geometry() {
    let dir = scratch("vtp_precision");
    let mut wall = wall(8);
    let size = |points: &[[f64; 3]], precision: PointPrecision| {
        let options = VtpOptions {
            compression: None,
            point_precision: precision,
            ..VtpOptions::default()
        };
        write_vtp(&dir.join("p.vtp"), &SurfaceMesh::new(points), &[], &options)
            .unwrap()
            .bytes
    };
    let triangles = (wall.points.len() / 3) as u64;
    let single = size(&wall.points, PointPrecision::F32);
    let double = size(&wall.points, PointPrecision::F64);
    assert_eq!(double - single, triangles * 9 * 4);
    // Triangles of 5 cm near the origin: single precision.
    assert_eq!(size(&wall.points, PointPrecision::Auto), single);
    // The same wall 100 km from the origin: 2^-23 of that is 12 mm, a quarter of an edge.
    for p in &mut wall.points {
        p[0] += 1.0e5;
    }
    assert_eq!(size(&wall.points, PointPrecision::Auto), double);
}

#[test]
fn surface_files_form_their_own_time_series() {
    let dir = scratch("vtp_series");
    let layout = OutputLayout::new(&dir, "plate");
    layout.create_dirs().unwrap();
    let wall = wall(10);
    let mesh = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of, wall.elements);
    let arrays = [SurfaceArray::per_element("pressure", &wall.pressure).as_f32()];
    let mut index = PvdIndex::create(layout.surface_pvd_path());
    for step in [100u64, 200, 300] {
        let time = step as f64 * 1.0e-4;
        let options = VtpOptions {
            time: Some(time),
            step: Some(step),
            ..VtpOptions::default()
        };
        let path = layout.surface_path(step);
        write_vtp(&path, &mesh, &arrays, &options).unwrap();
        index.add(time, &index.relative(&path)).unwrap();
    }
    assert_eq!(layout.surface_pvd_path(), dir.join("plate_wall.pvd"));
    assert_eq!(index.entries()[2].file, "vtk/plate_wall_00000300.vtp");
    let report = run_script(
        "check_vtu.py",
        &[OsStr::new("pvd"), layout.surface_pvd_path().as_os_str()],
    );
    let report: serde_json::Value = serde_json::from_str(report.trim()).unwrap();
    println!("{report}");
    let entries = report["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 3);
    assert!(entries.iter().all(|e| e["exists"] == true));
    // The volume series of the same run is another file.
    assert_ne!(layout.pvd_path(), layout.surface_pvd_path());
}

#[test]
fn a_million_triangles_are_streamed() {
    // 400 000 wall cells with one to three triangles each.
    let wall = wall(400_000);
    let triangles = wall.element_of.len();
    let dir = scratch("vtp_large");
    let mesh = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of, wall.elements);
    let arrays = [
        SurfaceArray::per_element("pressure", &wall.pressure).as_f32(),
        SurfaceArray::per_element_vectors("wall_shear_stress", &wall.shear).as_f32(),
        SurfaceArray::per_triangle("y_plus", &wall.y_plus),
        SurfaceArray::per_element("level", &wall.level),
    ];
    // 4 + 12 + 4 + 1 bytes of values, 4 of the element index, 36 of points and 16 of
    // connectivity and offsets per triangle.
    let payload = triangles as u64 * (4 + 12 + 4 + 1 + 4 + 36 + 16);
    for (name, compression) in [("raw", None), ("zlib level 1", Some(1))] {
        let options = VtpOptions {
            compression,
            element_array: true,
            ..VtpOptions::default()
        };
        let path = dir.join("wall.vtp");
        let start = Instant::now();
        let summary = write_vtp(&path, &mesh, &arrays, &options).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "{triangles} triangles of {} elements, {name}: {:.1} MiB in {seconds:.3} s ({:.1} million triangles/s, {:.1} % of the raw size)",
            wall.elements,
            summary.bytes as f64 / (1 << 20) as f64,
            triangles as f64 / seconds / 1.0e6,
            100.0 * summary.bytes as f64 / payload as f64,
        );
        assert_eq!(summary.triangles, triangles as u64);
        if compression.is_none() {
            // The raw file is the payload, one 8-byte length per array and the header.
            let overhead = summary.bytes - payload;
            assert!(
                (7 * 8..7 * 8 + 4096).contains(&overhead),
                "overhead {overhead}"
            );
        } else {
            assert!(summary.bytes < payload / 2);
        }
    }
}

/// The reader is only worth something if it notices a wrong file: every one of these
/// single changes to a good file or to its expectation must make it fail.
#[test]
fn the_independent_reader_rejects_a_damaged_file() {
    let dir = scratch("vtp_damaged");
    let wall = wall(10);
    let mesh = SurfaceMesh::new(&wall.points).with_elements(&wall.element_of, wall.elements);
    let arrays = [SurfaceArray::per_element("pressure", &wall.pressure)];
    let options = VtpOptions {
        compression: None,
        ..VtpOptions::default()
    };
    let path = dir.join("wall.vtp");
    write_vtp(&path, &mesh, &arrays, &options).unwrap();
    let good = std::fs::read(&path).unwrap();

    let mut pressure = Vec::new();
    for &e in &wall.element_of {
        pressure.extend(wall.pressure[e as usize].to_le_bytes());
    }
    let triangles: Vec<&[[f64; 3]]> = wall.points.chunks(3).collect();
    let expect = |hex_of_pressure: String, triangles: &[&[[f64; 3]]]| {
        serde_json::json!({
            "compressed": false,
            "point_type": "Float32",
            "index_type": "Int32",
            "time": null,
            "step": null,
            "arrays": [{ "name": "pressure", "type": "Float64", "components": 1, "hex": hex_of_pressure }],
            "triangles": triangles,
        })
    };
    let verdict = |file: &[u8], expect: &serde_json::Value| -> (bool, String) {
        let file_path = dir.join("case.vtp");
        let expect_path = dir.join("case.json");
        std::fs::write(&file_path, file).unwrap();
        std::fs::write(&expect_path, expect.to_string()).unwrap();
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("check_vtu.py");
        let out = common::python()
            .arg(script)
            .arg("vtp")
            .arg(&file_path)
            .arg(&expect_path)
            .output()
            .unwrap();
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).trim().to_string(),
        )
    };

    let right = expect(hex(&pressure), &triangles);
    let (ok, report) = verdict(&good, &right);
    assert!(ok, "the good file was rejected: {report}");

    // The appended block starts after the underscore; its first array is the pressure
    // (8 bytes of length, then the values), its last the offsets.
    let marker = b"<AppendedData encoding=\"raw\">\n   _";
    let data = good
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap()
        + marker.len();
    let tail = good.len() - "\n  </AppendedData>\n</VTKFile>\n".len();
    let flip = |at: usize| {
        let mut bad = good.clone();
        bad[at] ^= 0x01;
        bad
    };
    let mut wrong_value = pressure.clone();
    wrong_value[17] ^= 0x80;
    let mut moved = wall.points.clone();
    moved[5][2] += 1.0e-3;
    let moved_triangles: Vec<&[[f64; 3]]> = moved.chunks(3).collect();
    let cases: [(&str, Vec<u8>, serde_json::Value); 6] = [
        (
            "one bit of a pressure value",
            flip(data + 8 + 3),
            right.clone(),
        ),
        ("one bit of an array length", flip(data), right.clone()),
        ("one bit of the last offset", flip(tail - 4), right.clone()),
        (
            "a file cut short",
            good[..good.len() - 40].to_vec(),
            right.clone(),
        ),
        (
            "another value expected",
            good.clone(),
            expect(hex(&wrong_value), &triangles),
        ),
        (
            "a corner expected 1 mm away",
            good.clone(),
            expect(hex(&pressure), &moved_triangles),
        ),
    ];
    for (what, file, expect) in &cases {
        let (ok, report) = verdict(file, expect);
        println!("{what:30} -> {report}");
        assert!(!ok, "{what}: the reader accepted it");
        assert!(report.starts_with("FAIL: "), "{what}: {report}");
    }
}
