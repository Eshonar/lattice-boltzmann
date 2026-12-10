//! PNG slices: every pixel of the decoded image is compared with what the cell under
//! the pixel centre must look like, found here without the renderer.

mod common;

use common::{Scene, scratch, two_level_scene};
use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, PATCH_CELLS};
use lbm_io::font;
use lbm_io::slice::{
    COLOR_CANVAS, COLOR_EMPTY, COLOR_GRID, COLOR_INK, COLOR_MASKED, COLOR_MASKED_EDGE,
    COLOR_NON_FINITE, COLOR_WIRE_BACKGROUND, OUTLINE_ALPHA, patches_in_view, patches_on_plane,
};
use lbm_io::{
    Axis, CellMask, ColorRange, Colormap, FieldView, PatchGeom, PatchSet, Plane, SliceError,
    SliceImage, SliceOptions, SliceSource, render_slice,
};

/// In-plane axes of the image: horizontal, vertical.
fn in_plane(axis: Axis) -> (usize, usize) {
    match axis {
        Axis::X => (1, 2),
        Axis::Y => (0, 2),
        Axis::Z => (0, 1),
    }
}

fn axis_index(axis: Axis) -> usize {
    match axis {
        Axis::X => 0,
        Axis::Y => 1,
        Axis::Z => 2,
    }
}

/// The finest patch that is not hidden and contains `point`, and the cell of it.
fn cell_at(scene: &Scene, point: [f64; 3]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (p, geom) in scene.patches.iter().enumerate() {
        if scene.hidden[p] {
            continue;
        }
        let mut c = [0usize; 3];
        let mut inside = true;
        for a in 0..3 {
            let rel = (point[a] - geom.origin[a]) / geom.dx;
            if (0.0..4.0).contains(&rel) {
                c[a] = rel.floor() as usize;
            } else {
                inside = false;
            }
        }
        if inside && best.is_none_or(|(b, _)| scene.patches[b].level < geom.level) {
            best = Some((p, c[0] + 4 * c[1] + 16 * c[2]));
        }
    }
    best
}

fn decode_png(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder.read_info().unwrap();
    let mut buffer = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buffer).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgb);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    buffer.truncate(info.buffer_size());
    (info.width, info.height, buffer)
}

/// Encodes and decodes the image, so the checks run on what a viewer would show.
fn through_png(image: &SliceImage) -> SliceImage {
    let mut bytes = Vec::new();
    image.encode_png(&mut bytes).unwrap();
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let (width, height, rgb) = decode_png(&bytes);
    assert_eq!((width, height), (image.width, image.height));
    assert_eq!(rgb.len(), (width * height * 3) as usize);
    let mut decoded = image.clone();
    decoded.rgb = rgb;
    decoded
}

/// What each kind of plot pixel was counted as.
#[derive(Debug, Default, PartialEq)]
struct Census {
    data: usize,
    masked: usize,
    non_finite: usize,
    empty: usize,
}

/// Compares every plot pixel with the colour `expected(patch, cell)` gives for the cell
/// under its centre; `position` is where the plane cuts.
fn check_plot(
    scene: &Scene,
    image: &SliceImage,
    axis: Axis,
    position: f64,
    kept: impl Fn(u8) -> bool,
    expected: impl Fn(usize, usize) -> [u8; 3],
    outline: Option<&dyn Fn(u32, u32) -> bool>,
) -> Census {
    let (ua, va) = in_plane(axis);
    let mut census = Census::default();
    let mut wrong = 0usize;
    for j in 0..image.plot.height {
        for i in 0..image.plot.width {
            let mut point = [0.0; 3];
            point[axis_index(axis)] = position;
            point[ua] = image.extent[0] + (f64::from(i) + 0.5) * image.pixel_size;
            point[va] = image.extent[2] + (f64::from(j) + 0.5) * image.pixel_size;
            let x = image.plot.x + i;
            let y = image.plot.y + image.plot.height - 1 - j;
            let mut want = match cell_at(scene, point) {
                None => {
                    census.empty += 1;
                    COLOR_EMPTY
                }
                Some((p, c)) if !kept(scene.flags[p * PATCH_CELLS + c]) => {
                    census.masked += 1;
                    COLOR_MASKED
                }
                Some((p, c)) => {
                    let color = expected(p, c);
                    if color == COLOR_NON_FINITE {
                        census.non_finite += 1;
                    } else {
                        census.data += 1;
                    }
                    color
                }
            };
            if outline.is_some_and(|on| on(i, j)) {
                let luma = 0.299 * f64::from(want[0])
                    + 0.587 * f64::from(want[1])
                    + 0.114 * f64::from(want[2]);
                let ink = if luma < 110.0 { 255.0 } else { 0.0 };
                for channel in &mut want {
                    let old = f64::from(*channel);
                    *channel = (old + (ink - old) * OUTLINE_ALPHA).round() as u8;
                }
            }
            let got = image.pixel(x, y);
            if got != want {
                if wrong < 5 {
                    println!("pixel ({i}, {j}) at {point:?}: got {got:?}, expected {want:?}");
                }
                wrong += 1;
            }
            assert_eq!(image.locate(point[ua], point[va]), Some((x, y)));
        }
    }
    assert_eq!(wrong, 0, "{wrong} plot pixels differ");
    census
}

/// One value per cell, different from its neighbours: whole numbers 0..=255, so that
/// the grey map over 0..255 shows the value itself.
fn cell_values(scene: &Scene) -> Vec<f64> {
    (0..scene.patches.len() * PATCH_CELLS)
        .map(|i| ((i * 37 + 11) % 256) as f64)
        .collect()
}

fn grey_options() -> SliceOptions {
    SliceOptions {
        colormap: Colormap::Grey,
        range: ColorRange::Fixed {
            min: 0.0,
            max: 255.0,
        },
        colorbar: false,
        ..SliceOptions::default()
    }
}

#[test]
fn every_plot_pixel_shows_the_finest_cell_under_its_centre() {
    let scene = two_level_scene();
    let values = cell_values(&scene);
    let set = PatchSet::new(&scene.patches)
        .with_hidden(&scene.hidden)
        .with_mask(CellMask::skip_inactive(&scene.flags));
    let source = SliceSource::Scalar(FieldView::scalar(&values[..]));
    let grey = |p: usize, c: usize| {
        let v = values[p * PATCH_CELLS + c] as u8;
        [v, v, v]
    };

    // (axis, position, pixel size, scale, expected plot size)
    let cases = [
        (Axis::Z, 0.3, None, 1, (16, 16)),
        (Axis::Z, 0.3, None, 3, (48, 48)),
        (Axis::Z, 0.3, Some(0.25), 1, (8, 8)),
        (Axis::Z, 0.3, Some(0.0371), 1, (54, 54)),
        (Axis::Z, 0.8, None, 1, (16, 16)),
        (Axis::X, 0.7, None, 1, (16, 8)),
        (Axis::X, 1.6, None, 1, (8, 4)),
        (Axis::Y, 0.2, None, 2, (32, 16)),
        (Axis::Y, 1.3, None, 1, (8, 4)),
    ];
    for (axis, position, pixel_size, scale, size) in cases {
        let options = SliceOptions {
            pixel_size,
            scale,
            ..grey_options()
        };
        let plane = Plane { axis, position };
        let image = through_png(&render_slice(&set, plane, &source, &options).unwrap());
        // Without decorations the image is the plot.
        assert_eq!((image.plot.x, image.plot.y), (0, 0));
        assert_eq!(
            (image.width, image.height),
            (image.plot.width, image.plot.height)
        );
        assert_eq!(
            (image.plot.width, image.plot.height),
            size,
            "{axis:?} = {position}"
        );
        assert_eq!(image.colorbar, None);
        assert_eq!(image.range, (0.0, 255.0));
        let census = check_plot(
            &scene,
            &image,
            axis,
            position,
            |flag| flag != FLAG_INACTIVE,
            grey,
            None,
        );
        println!(
            "{axis:?} = {position}, pixel {:?} x{scale}: {}x{} px, {census:?}, {} cells drawn",
            pixel_size, image.width, image.height, image.cells
        );
        assert!(census.data > 0);
        assert_eq!(census.empty, 0);
    }
}

#[test]
fn masked_non_finite_and_empty_pixels_have_their_own_colours() {
    let scene = two_level_scene();
    let mut values = cell_values(&scene);
    // Two cells of the layer the plane cuts, in a level-0 and a level-1 patch.
    values[2 * PATCH_CELLS + 16 + 5] = f64::NAN;
    values[4 * PATCH_CELLS + 32 + 10] = f64::INFINITY;
    let source = SliceSource::Scalar(FieldView::scalar(&values[..]));
    let expected = |p: usize, c: usize| {
        let v = values[p * PATCH_CELLS + c];
        if v.is_finite() {
            [v as u8; 3]
        } else {
            COLOR_NON_FINITE
        }
    };
    // The window reaches half a unit beyond the patches on every side.
    let options = SliceOptions {
        window: Some([-0.5, 2.5, -0.5, 2.5]),
        ..grey_options()
    };
    let plane = Plane {
        axis: Axis::Z,
        position: 0.3,
    };

    let set = PatchSet::new(&scene.patches)
        .with_hidden(&scene.hidden)
        .with_mask(CellMask::skip_inactive(&scene.flags));
    let image = through_png(&render_slice(&set, plane, &source, &options).unwrap());
    assert_eq!((image.plot.width, image.plot.height), (24, 24));
    let census = check_plot(
        &scene,
        &image,
        Axis::Z,
        0.3,
        |flag| flag != FLAG_INACTIVE,
        expected,
        None,
    );
    println!("inactive cells masked: {census:?}");
    // 24 x 24 pixels, 16 x 16 of them over patches. The empty level-1 patch covers
    // 4 x 4 pixels; of the 16 cells of the sparse level-0 patch in this layer, cells
    // 21 and 28 are inactive (2 x 2 pixels each).
    assert_eq!(census.empty, 24 * 24 - 16 * 16);
    assert_eq!(census.masked, 16 + 2 * 4);
    assert_eq!(census.non_finite, 4 + 1);
    assert_eq!(census.data, 16 * 16 - 24 - 5);
    assert_eq!(image.non_finite, 2);
    assert_eq!(image.cells, 4 * 16 - 16 + 3 * 16 - 2 - 2);

    // Keeping fluid cells only also masks the solid layer when the plane cuts it.
    let fluid = PatchSet::new(&scene.patches)
        .with_hidden(&scene.hidden)
        .with_mask(CellMask::fluid_only(&scene.flags));
    let low = Plane {
        axis: Axis::Z,
        position: 0.05,
    };
    let image = through_png(&render_slice(&fluid, low, &source, &grey_options()).unwrap());
    let census = check_plot(
        &scene,
        &image,
        Axis::Z,
        0.05,
        |flag| flag == FLAG_FLUID,
        expected,
        None,
    );
    println!("fluid cells only     : {census:?}");
    assert_eq!(census.masked, 16 + 16 + 3 * 4);
}

#[test]
fn a_plane_on_the_upper_face_shows_the_last_layer() {
    let scene = two_level_scene();
    let values = cell_values(&scene);
    let set = PatchSet::new(&scene.patches).with_hidden(&scene.hidden);
    let source = SliceSource::Scalar(FieldView::scalar(&values[..]));
    let grey = |p: usize, c: usize| [values[p * PATCH_CELLS + c] as u8; 3];
    for (axis, top) in [(Axis::Z, 1.0), (Axis::X, 2.0), (Axis::Y, 2.0)] {
        let plane = Plane {
            axis,
            position: top,
        };
        let image = render_slice(&set, plane, &source, &grey_options()).unwrap();
        // Just inside the last layer of cells.
        check_plot(&scene, &image, axis, top - 1.0e-9, |_| true, grey, None);
        let outside = Plane {
            axis,
            position: top + 1.0e-6,
        };
        let error = render_slice(&set, outside, &source, &grey_options()).unwrap_err();
        assert!(matches!(error, SliceError::PlaneOutside { .. }), "{error}");
    }
    let below = Plane {
        axis: Axis::Z,
        position: -0.01,
    };
    let error = render_slice(&set, below, &source, &grey_options()).unwrap_err();
    println!("outside -> {error}");
    assert!(error.to_string().contains("z = -0.01"));

    // The patches the plane cuts: three level-0 patches and four level-1 patches.
    let plane = Plane {
        axis: Axis::Z,
        position: 0.3,
    };
    assert_eq!(
        patches_on_plane(&set, plane).unwrap(),
        [1, 2, 3, 4, 5, 6, 7]
    );
}

#[test]
fn outlines_darken_or_lighten_the_border_pixels_of_each_patch() {
    let scene = two_level_scene();
    let values = cell_values(&scene);
    let set = PatchSet::new(&scene.patches).with_hidden(&scene.hidden);
    let source = SliceSource::Scalar(FieldView::scalar(&values[..]));
    let grey = |p: usize, c: usize| [values[p * PATCH_CELLS + c] as u8; 3];
    let options = SliceOptions {
        outlines: true,
        scale: 4,
        ..grey_options()
    };
    let plane = Plane {
        axis: Axis::Z,
        position: 0.3,
    };
    let image = through_png(&render_slice(&set, plane, &source, &options).unwrap());
    assert_eq!((image.width, image.height), (64, 64));
    // Pixel size 1/32: level-1 patches (0.5 wide) start every 16 pixels inside the
    // refined quarter, level-0 patches (1 wide) every 32 pixels elsewhere. A patch's
    // left column and bottom row are marked.
    let on_outline = |i: u32, j: u32| {
        if i < 32 && j < 32 {
            i.is_multiple_of(16) || j.is_multiple_of(16)
        } else {
            i.is_multiple_of(32) || j.is_multiple_of(32)
        }
    };
    let marked = (0..64u32)
        .flat_map(|j| (0..64u32).map(move |i| (i, j)))
        .filter(|(i, j)| on_outline(*i, *j))
        .count();
    println!("{marked} of 4096 pixels carry an outline");
    assert_eq!(marked, 4 * (16 + 15) + 3 * (32 + 31));
    check_plot(
        &scene,
        &image,
        Axis::Z,
        0.3,
        |_| true,
        grey,
        Some(&on_outline),
    );

    // The refinement level itself can be drawn: 0 is black and 1 is white here.
    let levels = SliceOptions {
        range: ColorRange::Fixed { min: 0.0, max: 1.0 },
        ..grey_options()
    };
    let image = render_slice(&set, plane, &SliceSource::Level, &levels).unwrap();
    let by_level = |p: usize, _: usize| [scene.patches[p].level * 255; 3];
    check_plot(&scene, &image, Axis::Z, 0.3, |_| true, by_level, None);
}

/// Checks a wireframe plot: a pixel shows the colour of the cell under its centre where
/// it is the first pixel after the left or the bottom edge of that cell, and the
/// background elsewhere in the cell; the two greys in a cell the mask leaves out. Returns
/// the numbers of line and of background pixels of the cells with a value.
fn check_wireframe(
    scene: &Scene,
    image: &SliceImage,
    position: f64,
    kept: impl Fn(u8) -> bool,
    color: impl Fn(usize, usize) -> [u8; 3],
) -> (usize, usize) {
    let h = image.pixel_size;
    let (mut lines, mut inside, mut masked) = (0usize, 0usize, 0usize);
    let mut wrong = 0usize;
    for j in 0..image.plot.height {
        for i in 0..image.plot.width {
            let u = image.extent[0] + (f64::from(i) + 0.5) * h;
            let v = image.extent[2] + (f64::from(j) + 0.5) * h;
            let want = match cell_at(scene, [u, v, position]) {
                None => COLOR_EMPTY,
                Some((p, c)) => {
                    let geom = &scene.patches[p];
                    let u_lo = geom.origin[0] + (c % 4) as f64 * geom.dx;
                    let v_lo = geom.origin[1] + (c / 4 % 4) as f64 * geom.dx;
                    let on_edge = u - u_lo < h || v - v_lo < h;
                    if !kept(scene.flags[p * PATCH_CELLS + c]) {
                        masked += usize::from(on_edge);
                        if on_edge { COLOR_MASKED_EDGE } else { COLOR_MASKED }
                    } else if on_edge {
                        lines += 1;
                        color(p, c)
                    } else {
                        inside += 1;
                        COLOR_WIRE_BACKGROUND
                    }
                }
            };
            let got = image.pixel(image.plot.x + i, image.plot.y + image.plot.height - 1 - j);
            if got != want {
                if wrong < 5 {
                    println!("pixel ({i}, {j}) at ({u}, {v}): got {got:?}, expected {want:?}");
                }
                wrong += 1;
            }
        }
    }
    assert_eq!(wrong, 0, "{wrong} plot pixels differ");
    println!("{masked} edge pixels of cells without a value");
    (lines, inside)
}

#[test]
fn a_wireframe_shows_every_cell_as_its_left_and_bottom_edge() {
    let scene = two_level_scene();
    let values = cell_values(&scene);
    let source = SliceSource::Scalar(FieldView::scalar(&values[..]));
    let rainbow = |p: usize, c: usize| Colormap::Rainbow.color(values[p * PATCH_CELLS + c] / 255.0);
    let set = PatchSet::new(&scene.patches)
        .with_hidden(&scene.hidden)
        .with_mask(CellMask::skip_inactive(&scene.flags));
    let plane = Plane {
        axis: Axis::Z,
        position: 0.3,
    };
    let options = SliceOptions {
        colormap: Colormap::Rainbow,
        wireframe: true,
        scale: 4,
        ..grey_options()
    };
    let image = through_png(&render_slice(&set, plane, &source, &options).unwrap());
    assert_eq!((image.width, image.height), (64, 64));
    assert_eq!(image.pixel_size, 0.03125);
    let (lines, inside) =
        check_wireframe(&scene, &image, 0.3, |flag| flag != FLAG_INACTIVE, rainbow);
    println!("whole cut: {lines} line pixels, {inside} background pixels");
    // Level-1 cells are 4 x 4 pixels (7 on the two edges, 9 inside), level-0 cells
    // 8 x 8 (15 and 49). One level-1 patch of the layer is empty and two cells of the
    // sparse level-0 patch are inactive.
    let fine = 3 * 16;
    let coarse = 3 * 16 - 2;
    assert_eq!((lines, inside), (fine * 7 + coarse * 15, fine * 9 + coarse * 49));
    assert_eq!(image.cells, fine + coarse);

    // A window that starts inside the cells: their left and bottom edges are outside
    // the plot, so its first column and its first row are not lines.
    let cropped = SliceOptions {
        window: Some([0.1, 1.9, 0.1, 1.9]),
        ..options.clone()
    };
    let image = through_png(&render_slice(&set, plane, &source, &cropped).unwrap());
    let (lines, inside) =
        check_wireframe(&scene, &image, 0.3, |flag| flag != FLAG_INACTIVE, rainbow);
    println!("cropped  : {lines} line pixels, {inside} background pixels");
    let corner = image.pixel(image.plot.x, image.plot.y + image.plot.height - 1);
    assert_eq!(corner, COLOR_WIRE_BACKGROUND);

    // One pixel per finest cell leaves no room for the inside: every pixel of such a
    // cell is its colour, as in the filled plot.
    let coarse_pixels = SliceOptions {
        scale: 1,
        ..options.clone()
    };
    let image = render_slice(&set, plane, &source, &coarse_pixels).unwrap();
    let (lines, inside) =
        check_wireframe(&scene, &image, 0.3, |flag| flag != FLAG_INACTIVE, rainbow);
    assert_eq!((lines, inside), (fine + coarse * 3, coarse));
}

/// Checks a plot with grid lines: a pixel is [`COLOR_GRID`] where it is the first pixel after
/// the left or the bottom edge of the cell under its centre and that cell is at least two
/// pixels across, and the colour of the cell elsewhere; the two greys of a wireframe in a
/// cell the mask leaves out. Returns the numbers of line and of filled pixels of the cells
/// with a value.
fn check_grid(
    scene: &Scene,
    image: &SliceImage,
    position: f64,
    kept: impl Fn(u8) -> bool,
    color: impl Fn(usize, usize) -> [u8; 3],
) -> (usize, usize) {
    let h = image.pixel_size;
    let (mut lines, mut filled) = (0usize, 0usize);
    let mut wrong = 0usize;
    for j in 0..image.plot.height {
        for i in 0..image.plot.width {
            let u = image.extent[0] + (f64::from(i) + 0.5) * h;
            let v = image.extent[2] + (f64::from(j) + 0.5) * h;
            let want = match cell_at(scene, [u, v, position]) {
                None => COLOR_EMPTY,
                Some((p, c)) => {
                    let geom = &scene.patches[p];
                    let u_lo = geom.origin[0] + (c % 4) as f64 * geom.dx;
                    let v_lo = geom.origin[1] + (c / 4 % 4) as f64 * geom.dx;
                    let room = geom.dx >= 2.0 * h * (1.0 - 1e-9);
                    let on_edge = room && (u - u_lo < h || v - v_lo < h);
                    if !kept(scene.flags[p * PATCH_CELLS + c]) {
                        if on_edge { COLOR_MASKED_EDGE } else { COLOR_MASKED }
                    } else if on_edge {
                        lines += 1;
                        COLOR_GRID
                    } else {
                        filled += 1;
                        color(p, c)
                    }
                }
            };
            let got = image.pixel(image.plot.x + i, image.plot.y + image.plot.height - 1 - j);
            if got != want {
                if wrong < 5 {
                    println!("pixel ({i}, {j}) at ({u}, {v}): got {got:?}, expected {want:?}");
                }
                wrong += 1;
            }
        }
    }
    assert_eq!(wrong, 0, "{wrong} plot pixels differ");
    (lines, filled)
}

#[test]
fn a_grid_fills_every_cell_and_draws_its_left_and_bottom_edge_in_grey() {
    let scene = two_level_scene();
    let values = cell_values(&scene);
    let source = SliceSource::Scalar(FieldView::scalar(&values[..]));
    let rainbow = |p: usize, c: usize| Colormap::Rainbow.color(values[p * PATCH_CELLS + c] / 255.0);
    let set = PatchSet::new(&scene.patches)
        .with_hidden(&scene.hidden)
        .with_mask(CellMask::skip_inactive(&scene.flags));
    let plane = Plane {
        axis: Axis::Z,
        position: 0.3,
    };
    let options = SliceOptions {
        colormap: Colormap::Rainbow,
        grid: true,
        scale: 4,
        ..grey_options()
    };
    let image = through_png(&render_slice(&set, plane, &source, &options).unwrap());
    assert_eq!((image.width, image.height), (64, 64));
    let (lines, filled) = check_grid(&scene, &image, 0.3, |flag| flag != FLAG_INACTIVE, rainbow);
    println!("whole cut: {lines} line pixels, {filled} filled pixels");
    // As the wireframe: level-1 cells are 4 x 4 pixels (7 on the two edges, 9 inside),
    // level-0 cells 8 x 8 (15 and 49); the inside shows the value instead of black.
    let fine = 3 * 16;
    let coarse = 3 * 16 - 2;
    assert_eq!((lines, filled), (fine * 7 + coarse * 15, fine * 9 + coarse * 49));
    assert_eq!(image.cells, fine + coarse);

    // One pixel per finest cell: the level-1 cells have no room for a line and show their
    // colour; the level-0 cells (2 x 2) keep three line pixels and one filled.
    let coarse_pixels = SliceOptions {
        scale: 1,
        ..options.clone()
    };
    let image = render_slice(&set, plane, &source, &coarse_pixels).unwrap();
    let (lines, filled) = check_grid(&scene, &image, 0.3, |flag| flag != FLAG_INACTIVE, rainbow);
    assert_eq!((lines, filled), (coarse * 3, fine + coarse));

    // Both ways of drawing the cells at once are refused.
    let both = SliceOptions {
        wireframe: true,
        ..options.clone()
    };
    assert!(matches!(
        render_slice(&set, plane, &source, &both),
        Err(SliceError::BadOption(_))
    ));
}
#[test]
fn automatic_range_title_and_colour_bar() {
    let scene = two_level_scene();
    let set = PatchSet::new(&scene.patches)
        .with_hidden(&scene.hidden)
        .with_mask(CellMask::skip_inactive(&scene.flags));
    let plane = Plane {
        axis: Axis::Z,
        position: 0.3,
    };
    // Velocity magnitude from the macroscopic buffer, in physical units.
    let velocity = FieldView::blocks(&scene.macros[..], 4, 1, 3).scaled(20.0, 0.0);
    let source = SliceSource::Magnitude(velocity);
    let magnitude = |p: usize, c: usize| {
        let u = |k: usize| scene.macros[(p * 4 + 1 + k) * PATCH_CELLS + c] * 20.0 + 0.0;
        (u(0) * u(0) + u(1) * u(1) + u(2) * u(2)).sqrt()
    };
    // Range of what is drawn: cells of the cut layer that are not masked.
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut drawn = 0;
    for &(p, c) in &scene.visible_cells() {
        let geom = &scene.patches[p];
        let z = geom.origin[2] + (c / 16) as f64 * geom.dx;
        if z <= 0.3 && 0.3 < z + geom.dx {
            lo = lo.min(magnitude(p, c));
            hi = hi.max(magnitude(p, c));
            drawn += 1;
        }
    }

    let options = SliceOptions {
        scale: 8,
        title: Some("speed  z = 0.3  step 1200".to_string()),
        ..SliceOptions::default()
    };
    let image = through_png(&render_slice(&set, plane, &source, &options).unwrap());
    println!(
        "image {}x{}, plot {:?}, bar {:?}, range {:?}, data {:?}, {} cells",
        image.width,
        image.height,
        image.plot,
        image.colorbar,
        image.range,
        image.data_range,
        image.cells
    );
    assert_eq!(image.cells, drawn);
    assert_eq!(image.data_range, Some((lo, hi)));
    assert_eq!(image.range, (lo, hi));
    assert_eq!((image.plot.width, image.plot.height), (128, 128));
    let inv = 1.0 / (hi - lo);
    let viridis = |p: usize, c: usize| Colormap::Viridis.color((magnitude(p, c) - lo) * inv);
    check_plot(
        &scene,
        &image,
        Axis::Z,
        0.3,
        |flag| flag != FLAG_INACTIVE,
        viridis,
        None,
    );

    // A one-pixel frame in the ink colour surrounds the plot.
    let plot = image.plot;
    for i in 0..plot.width {
        assert_eq!(image.pixel(plot.x + i, plot.y - 1), COLOR_INK);
        assert_eq!(image.pixel(plot.x + i, plot.y + plot.height), COLOR_INK);
    }
    for j in 0..plot.height {
        assert_eq!(image.pixel(plot.x - 1, plot.y + j), COLOR_INK);
        assert_eq!(image.pixel(plot.x + plot.width, plot.y + j), COLOR_INK);
    }

    // The colour bar runs from the top of the range at its first row to the bottom.
    let bar = image.colorbar.expect("a colour bar");
    assert!(bar.x > plot.x + plot.width && bar.y == plot.y && bar.height >= plot.height);
    for row in 0..bar.height {
        let t = 1.0 - (f64::from(row) + 0.5) / f64::from(bar.height);
        for column in 0..bar.width {
            assert_eq!(
                image.pixel(bar.x + column, bar.y + row),
                Colormap::Viridis.color(t)
            );
        }
    }
    assert_eq!(image.pixel(bar.x - 1, bar.y), COLOR_INK);
    assert_eq!(image.pixel(bar.x + bar.width, bar.y + 3), COLOR_INK);

    // Everything else is canvas or ink: the title above the plot has exactly the
    // pixels of its glyphs, and there are tick labels right of the bar and a line with
    // the data range below.
    let ink_in = |x0: u32, x1: u32, y0: u32, y1: u32| {
        let mut ink = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let pixel = image.pixel(x, y);
                assert!(
                    pixel == COLOR_INK || pixel == COLOR_CANVAS,
                    "pixel ({x}, {y}) is {pixel:?}"
                );
                if pixel == COLOR_INK {
                    ink += 1;
                }
            }
        }
        ink
    };
    let title_bits: u32 = "speed  z = 0.3  step 1200"
        .chars()
        .map(|ch| {
            font::glyph(ch)
                .iter()
                .map(|row| row.count_ones())
                .sum::<u32>()
        })
        .sum();
    let title_ink = ink_in(0, image.width, 0, plot.y - 1);
    println!("title: {title_ink} ink pixels for {title_bits} glyph bits");
    assert_eq!(title_ink, title_bits);
    let label_ink = ink_in(bar.x + bar.width + 1, image.width, 0, image.height);
    let footer_ink = ink_in(
        0,
        bar.x - 1,
        plot.y + bar.height.max(plot.height) + 1,
        image.height,
    );
    println!("tick labels: {label_ink} ink pixels, range line: {footer_ink}");
    assert!(label_ink > 100 && footer_ink > 100);

    // With the diverging map the automatic range is symmetric, so zero is white.
    let mut signed = vec![0.0f64; scene.patches.len() * PATCH_CELLS];
    for (i, v) in signed.iter_mut().enumerate() {
        *v = (i % 5) as f64 - 1.0; // -1, 0, 1, 2, 3
    }
    let options = SliceOptions {
        colormap: Colormap::Diverging,
        colorbar: false,
        ..SliceOptions::default()
    };
    let source = SliceSource::Scalar(FieldView::scalar(&signed[..]));
    let image = render_slice(&set, plane, &source, &options).unwrap();
    assert_eq!(image.data_range, Some((-1.0, 3.0)));
    assert_eq!(image.range, (-3.0, 3.0));
    let diverging = |p: usize, c: usize| match signed[p * PATCH_CELLS + c] as i32 {
        -1 => [170, 170, 255],
        0 => [255, 255, 255],
        1 => [255, 170, 170],
        2 => [255, 85, 85],
        _ => [255, 0, 0],
    };
    check_plot(
        &scene,
        &image,
        Axis::Z,
        0.3,
        |flag| flag != FLAG_INACTIVE,
        diverging,
        None,
    );

    // A constant field gets a range of non-zero width around its value.
    let constant = vec![2.5f64; scene.patches.len() * PATCH_CELLS];
    let source = SliceSource::Scalar(FieldView::scalar(&constant[..]));
    let image = render_slice(&set, plane, &source, &SliceOptions::default()).unwrap();
    assert_eq!(image.data_range, Some((2.5, 2.5)));
    assert_eq!(image.range, (1.25, 3.75));
}

#[test]
fn components_and_wrong_requests() {
    let scene = two_level_scene();
    let set = PatchSet::new(&scene.patches).with_hidden(&scene.hidden);
    let plane = Plane {
        axis: Axis::Z,
        position: 0.3,
    };
    let velocity = FieldView::blocks(&scene.macros[..], 4, 1, 3);

    // One component of a vector.
    let options = SliceOptions {
        colorbar: false,
        ..SliceOptions::default()
    };
    let image = render_slice(&set, plane, &SliceSource::Component(velocity, 1), &options).unwrap();
    let (lo, hi) = image.range;
    let inv = 1.0 / (hi - lo);
    let uy = |p: usize, c: usize| {
        Colormap::Viridis.color((scene.macros[(p * 4 + 2) * PATCH_CELLS + c] - lo) * inv)
    };
    check_plot(&scene, &image, Axis::Z, 0.3, |_| true, uy, None);

    let scalar = SliceSource::Scalar(FieldView::blocks(&scene.macros[..], 4, 0, 1));
    let bad_options = [
        SliceOptions {
            scale: 0,
            ..SliceOptions::default()
        },
        SliceOptions {
            pixel_size: Some(0.0),
            ..SliceOptions::default()
        },
        SliceOptions {
            range: ColorRange::Fixed { min: 1.0, max: 1.0 },
            ..SliceOptions::default()
        },
        SliceOptions {
            window: Some([1.0, 0.0, 0.0, 1.0]),
            ..SliceOptions::default()
        },
    ];
    for options in &bad_options {
        let error = render_slice(&set, plane, &scalar, options).unwrap_err();
        println!("bad option -> {error}");
        assert!(matches!(error, SliceError::BadOption(_)));
    }
    // A vector where a scalar is needed, and a component that does not exist.
    for source in [
        SliceSource::Scalar(velocity),
        SliceSource::Component(velocity, 3),
    ] {
        let error = render_slice(&set, plane, &source, &SliceOptions::default()).unwrap_err();
        println!("bad source -> {error}");
        assert!(matches!(error, SliceError::Field(_)));
    }
    // Nothing visible.
    let all_hidden = vec![true; scene.patches.len()];
    let nothing = PatchSet::new(&scene.patches).with_hidden(&all_hidden);
    assert!(matches!(
        render_slice(&nothing, plane, &scalar, &SliceOptions::default()),
        Err(SliceError::Empty)
    ));

    // A plot that would be larger than `max_side` gets coarser pixels instead.
    let options = SliceOptions {
        scale: 64,
        max_side: 300,
        colorbar: false,
        ..SliceOptions::default()
    };
    let image = render_slice(&set, plane, &scalar, &options).unwrap();
    assert_eq!((image.plot.width, image.plot.height), (256, 256));
    assert_eq!(image.pixel_size, 2.0 / 256.0);
}

#[test]
fn png_files_are_written_through_a_temporary_name() {
    let dir = scratch("slice_file");
    let scene = two_level_scene();
    let set = PatchSet::new(&scene.patches).with_hidden(&scene.hidden);
    let source = SliceSource::Scalar(FieldView::blocks(&scene.macros[..], 4, 0, 1));
    let plane = Plane {
        axis: Axis::Y,
        position: 0.2,
    };
    let image = render_slice(&set, plane, &source, &SliceOptions::default()).unwrap();
    let path = dir.join("slices").join("mid_latest.png");
    image.write_png(&path).unwrap();
    // Written a second time over the first, as the "latest" image of a slice is.
    image.write_png(&path).unwrap();
    let (width, height, rgb) = decode_png(&std::fs::read(&path).unwrap());
    assert_eq!((width, height), (image.width, image.height));
    assert_eq!(rgb, image.rgb);
    let names: Vec<_> = std::fs::read_dir(dir.join("slices"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().into_string().unwrap())
        .collect();
    assert_eq!(names, ["mid_latest.png"]);
}

/// A flow-like field on three refinement levels, written as PNG files for a look at
/// the result: `target-io/tmp/lbm-io/slice_gallery`.
#[test]
fn gallery_for_visual_inspection() {
    let dir = scratch("slice_gallery");
    // Level 0 covers 0..4 x 0..2; cells nearer to a body at (1, 1) are refined.
    let mut patches: Vec<PatchGeom> = Vec::new();
    let mut hidden: Vec<bool> = Vec::new();
    fn refine(
        patches: &mut Vec<PatchGeom>,
        hidden: &mut Vec<bool>,
        origin: [f64; 3],
        size: f64,
        level: u8,
    ) {
        let centre = [origin[0] + 0.5 * size, origin[1] + 0.5 * size];
        let distance = ((centre[0] - 1.0).powi(2) + (centre[1] - 1.0).powi(2)).sqrt();
        let wake = centre[0] > 1.0 && (centre[1] - 1.0).abs() < 0.35 && centre[0] < 3.2;
        let split = level < 2 && (distance < 1.1 * size + 0.35 || (wake && level < 1));
        patches.push(PatchGeom {
            origin,
            dx: size / 4.0,
            level,
        });
        hidden.push(split);
        if split {
            let half = size / 2.0;
            for j in 0..2 {
                for i in 0..2 {
                    let child = [
                        origin[0] + half * f64::from(i),
                        origin[1] + half * f64::from(j),
                        0.0,
                    ];
                    refine(patches, hidden, child, half, level + 1);
                }
            }
        }
    }
    for j in 0..4 {
        for i in 0..8 {
            refine(
                &mut patches,
                &mut hidden,
                [0.5 * f64::from(i), 0.5 * f64::from(j), 0.0],
                0.5,
                0,
            );
        }
    }
    let n = patches.len();
    // Potential flow around a cylinder of radius 0.25 plus a decaying wake.
    let mut flags = vec![0u8; n * PATCH_CELLS];
    let mut velocity = vec![0.0f64; n * 3 * PATCH_CELLS];
    let mut vorticity = vec![0.0f64; n * PATCH_CELLS];
    for (p, geom) in patches.iter().enumerate() {
        for c in 0..PATCH_CELLS {
            let centre = geom.cell_center(c);
            let (x, y) = (centre[0] - 1.0, centre[1] - 1.0);
            let r2 = x * x + y * y;
            let a2 = 0.0625;
            if r2 < a2 {
                flags[p * PATCH_CELLS + c] = 1;
                continue;
            }
            let wake = if x > 0.0 {
                (-(y * y) / (0.02 + 0.03 * x)).exp() * (-(x) / 2.5).exp()
            } else {
                0.0
            };
            let ux = 1.0 - a2 * (x * x - y * y) / (r2 * r2) - 0.7 * wake;
            let uy = -2.0 * a2 * x * y / (r2 * r2) + 0.25 * wake * (6.0 * x).sin();
            velocity[(p * 3) * PATCH_CELLS + c] = ux;
            velocity[(p * 3 + 1) * PATCH_CELLS + c] = uy;
            vorticity[p * PATCH_CELLS + c] = if x > 0.0 {
                -1.4 * wake * 2.0 * y / (0.02 + 0.03 * x) + 1.5 * wake * (6.0 * x).cos()
            } else {
                0.0
            };
        }
    }
    let set = PatchSet::new(&patches)
        .with_hidden(&hidden)
        .with_mask(CellMask::fluid_only(&flags));
    let plane = Plane {
        axis: Axis::Z,
        position: 0.01,
    };
    let view = FieldView::vector(&velocity[..]);

    let speed = SliceOptions {
        scale: 3,
        outlines: true,
        title: Some("flow past a cylinder  speed (m/s)  z = 0.01  step 1200".into()),
        ..SliceOptions::default()
    };
    let image = render_slice(&set, plane, &SliceSource::Magnitude(view), &speed).unwrap();
    image
        .write_png(&dir.join("speed_viridis_outlines.png"))
        .unwrap();
    println!(
        "speed: {}x{}, range {:?}",
        image.width, image.height, image.range
    );

    let signed = SliceOptions {
        colormap: Colormap::Diverging,
        scale: 3,
        title: Some("vorticity_z (1/s)".into()),
        ..SliceOptions::default()
    };
    let source = SliceSource::Scalar(FieldView::scalar(&vorticity[..]));
    let image = render_slice(&set, plane, &source, &signed).unwrap();
    image
        .write_png(&dir.join("vorticity_diverging.png"))
        .unwrap();
    assert_eq!(image.range.0, -image.range.1);

    let levels = SliceOptions {
        colormap: Colormap::Grey,
        scale: 2,
        outlines: true,
        title: Some("refinement level".into()),
        ..SliceOptions::default()
    };
    let image = render_slice(&set, plane, &SliceSource::Level, &levels).unwrap();
    image.write_png(&dir.join("level_grey.png")).unwrap();
    assert_eq!(image.range, (0.0, 2.0));

    let zoom = SliceOptions {
        window: Some([0.5, 1.75, 0.5, 1.5]),
        scale: 8,
        outlines: true,
        range: ColorRange::Fixed { min: 0.0, max: 2.0 },
        title: Some("ux, window 0.5..1.75 x 0.5..1.5".into()),
        ..SliceOptions::default()
    };
    let image = render_slice(&set, plane, &SliceSource::Component(view, 0), &zoom).unwrap();
    image.write_png(&dir.join("ux_window.png")).unwrap();

    // The font: every printable character.
    let mut canvas = font::Canvas::new(6 * 34 * 2, 9 * 3 * 2 + 8, COLOR_CANVAS);
    for (row, line) in [
        " !\"#$%&'()*+,-./0123456789:;<=>?",
        "@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_",
        "`abcdefghijklmnopqrstuvwxyz{|}~",
    ]
    .iter()
    .enumerate()
    {
        canvas.text(6, 6 + row * 18, line, 2, COLOR_INK);
    }
    let sheet = SliceImage {
        width: canvas.width as u32,
        height: canvas.height as u32,
        rgb: canvas.rgb,
        ..image
    };
    sheet.write_png(&dir.join("font.png")).unwrap();
    println!("gallery written to {}", dir.display());
}

// ==================== slice view: begin (amr_pool.md 14.46, C-D76)
/// The image of the patches [`patches_in_view`] names is the image of every patch: windows
/// that cut cells and patches anywhere (slivers at an edge, a last pixel beyond the window,
/// a window off the patches), the pixel size found from the cells in the window or given,
/// sides halved by `max_side`, the automatic range, grids and wireframes, on every axis.
#[test]
fn the_patches_in_view_give_the_image_of_every_patch() {
    let scene = two_level_scene();
    let values: Vec<f64> = (0..scene.patches.len() * PATCH_CELLS)
        .map(|i| ((i * 37 + 11) % 256) as f64 - 40.0 * (i / PATCH_CELLS) as f64)
        .collect();
    let n = scene.patches.len();
    let windows: [Option<[f64; 4]>; 12] = [
        None,
        Some([0.0, 2.0, 0.0, 2.0]),
        Some([0.26, 0.74, 0.1, 0.9]),
        // a sliver of the fine patches at the right edge, less than half a pixel
        Some([1.0, 1.9, 0.0, 0.51]),
        Some([0.99, 1.9, 0.0, 0.5]),
        Some([0.9999, 1.5, 0.4999, 1.2]),
        // the last pixel centre lies beyond the window
        Some([0.03, 0.47, 0.03, 0.47]),
        Some([0.4, 1.13, 0.4, 0.93]),
        // coarse patches only, fine patches only
        Some([1.1, 1.9, 1.1, 1.9]),
        Some([0.1, 0.4, 0.1, 0.4]),
        // partly and wholly off the patches
        Some([-0.7, 0.3, 1.6, 2.4]),
        Some([2.5, 3.0, 2.5, 3.0]),
    ];
    let planes = [
        Plane { axis: Axis::Z, position: 0.3 },
        Plane { axis: Axis::Z, position: 0.8 },
        Plane { axis: Axis::Z, position: 1.0 },
        Plane { axis: Axis::X, position: 0.7 },
        Plane { axis: Axis::Y, position: 0.2 },
    ];
    let kinds: [(Option<f64>, u32, u32, bool, bool, ColorRange); 6] = [
        (None, 1, 4096, false, false, ColorRange::Auto),
        (None, 3, 4096, true, false, ColorRange::Fixed { min: -300.0, max: 300.0 }),
        (Some(0.0371), 1, 4096, false, true, ColorRange::Auto),
        (Some(0.25), 2, 4096, true, false, ColorRange::Auto),
        (Some(0.01), 1, 16, false, false, ColorRange::Auto),
        (None, 4, 24, true, false, ColorRange::Auto),
    ];
    let (mut images, mut fewer, mut least) = (0, 0, n);
    for plane in planes {
        for window in windows {
            for (pixel_size, scale, max_side, grid, wireframe, range) in kinds {
                let options = SliceOptions {
                    pixel_size,
                    scale,
                    max_side,
                    grid,
                    wireframe,
                    range,
                    window,
                    title: Some("view".into()),
                    ..SliceOptions::default()
                };
                let what = format!("{plane:?}, window {window:?}, pixel {pixel_size:?} x{scale}, max side {max_side}");
                let all = PatchSet::new(&scene.patches)
                    .with_hidden(&scene.hidden)
                    .with_mask(CellMask::skip_inactive(&scene.flags));
                let on_plane = patches_on_plane(&all, plane).unwrap();
                let view = patches_in_view(&all, plane, &options).unwrap();
                assert!(view.iter().all(|p| on_plane.contains(p)), "{what}: a patch off the plane");
                assert!(view.windows(2).all(|w| w[0] < w[1]), "{what}: order");
                if window.is_none() {
                    assert_eq!(view, on_plane, "{what}: no window, every patch on the plane");
                }
                let want = render_slice(&all, plane, &SliceSource::Scalar(FieldView::scalar(&values[..])), &options);
                // the patches in view alone, with their own values, flags and marks
                let patches: Vec<PatchGeom> = view.iter().map(|&p| scene.patches[p]).collect();
                let hidden: Vec<bool> = view.iter().map(|&p| scene.hidden[p]).collect();
                let pick = |from: &[f64]| -> Vec<f64> {
                    view.iter().flat_map(|&p| from[p * PATCH_CELLS..(p + 1) * PATCH_CELLS].iter().copied()).collect()
                };
                let flags: Vec<u8> = view
                    .iter()
                    .flat_map(|&p| scene.flags[p * PATCH_CELLS..(p + 1) * PATCH_CELLS].iter().copied())
                    .collect();
                let few = pick(&values);
                let part = PatchSet::new(&patches).with_hidden(&hidden).with_mask(CellMask::skip_inactive(&flags));
                let got = render_slice(&part, plane, &SliceSource::Scalar(FieldView::scalar(&few[..])), &options);
                match (want, got) {
                    (Ok(a), Ok(b)) => {
                        assert_eq!((a.width, a.height, a.plot, a.range, a.cells), (b.width, b.height, b.plot, b.range, b.cells), "{what}");
                        assert!(a.rgb == b.rgb, "{what}: the pixels differ");
                        images += 1;
                    }
                    // nothing in view: the plot of every patch is empty (the canvas alone)
                    (Ok(a), Err(SliceError::Empty)) => {
                        assert!(view.is_empty(), "{what}");
                        assert_eq!(a.cells, 0, "{what}: cells drawn without a patch in view");
                    }
                    (a, b) => panic!("{what}: {:?} and {:?}", a.map(|i| i.cells), b.map(|i| i.cells)),
                }
                if view.len() < on_plane.len() {
                    fewer += 1;
                }
                least = least.min(view.len());
            }
        }
    }
    println!("{images} images of the patches in view are those of every patch; {fewer} views hold fewer patches than the plane cuts, the smallest {least}");
    assert!(images > 250 && fewer > 100);
}
// ==================== slice view: end
