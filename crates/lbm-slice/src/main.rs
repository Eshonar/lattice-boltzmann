//! `lbm-slice`: PNG images and GIF animations from the slice data files (`.vti`) a run writes
//! with `[[output.slice_data]]` (`docs/spec/compressible.md` 16.10). The files hold the
//! values, so the colour map, the range and the window are chosen here, after the run, and
//! can be chosen again.

mod gif;

use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use lbm_geom::{LoadOptions, load_mesh};
use lbm_io::slice::{COLOR_CANVAS, COLOR_EMPTY, COLOR_INK, COLOR_MASKED, COLOR_NON_FINITE};
use lbm_io::{ColorRange, Colormap, Config, Plane, PlotOptions, SliceData, SliceImage, plane_section, read_slice_data, render_values};

use gif::{Gif, Palette};

const USAGE: &str = "\
usage: lbm-slice info FILE...
       lbm-slice png --field NAME [options] FILE...
       lbm-slice gif --field NAME --out FILE.gif [options] FILE...

FILE is a slice data file (.vti) of [[output.slice_data]]. `info` lists what the files hold.
`png` draws one image per file; `gif` one animation of the files in the order given.

  --field NAME          what to draw: an array of the file, <vector>_x, _y, _z or _magnitude,
                        or level
  --range MIN,MAX       the values at the two ends of the colour map; `auto` (default) takes
                        the smallest and the largest value: of each file for png, of all
                        files together for gif
  --colormap NAME       viridis (default), diverging, grey or rainbow
  --scale N             pixels per pixel of the data along an edge (default 4)
  --shrink N            average the drawing over N by N pixels (default 1 for png, 8 for gif)
  --smooth              interpolate the values linearly between the centres of the cells
                        instead of drawing each cell in one colour
  --window U0,U1,V0,V1  the part of the plane to draw, in m (default: all of the file)
  --case FILE.toml      the case of the run: the surfaces of its [[geometry]] are cut by the
                        plane and filled over the cells, so the wall is the surface itself
  --body-color R,G,B    the colour of the bodies (default 120,120,120)
  --out PATH            png: the directory of the images (default: that of each file);
                        gif: the animation
  --delay N             gif: hundredths of a second per frame (default 8)
  --text-scale N        size of the text (default: by the size of the plot)
  --no-colorbar         leave out the colour bar and the line with the smallest and largest value

An option and its value are two words or one with `=`: `--scale 8` or `--scale=8`.
";

struct Args {
    field: Option<String>,
    range: ColorRange,
    colormap: Colormap,
    scale: u32,
    shrink: Option<u32>,
    smooth: bool,
    window: Option<[f64; 4]>,
    case: Option<PathBuf>,
    body_color: [u8; 3],
    out: Option<PathBuf>,
    delay: u16,
    text_scale: Option<u32>,
    colorbar: bool,
    files: Vec<PathBuf>,
}

fn numbers<T: std::str::FromStr, const N: usize>(option: &str, text: &str) -> Result<[T; N], String> {
    let parsed: Option<Vec<T>> = text.split(',').map(|v| v.trim().parse().ok()).collect();
    parsed
        .and_then(|v| <[T; N]>::try_from(v).ok())
        .ok_or_else(|| format!("{option} needs {N} numbers separated by commas (got `{text}`)"))
}

fn parse(mut words: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut args = Args {
        field: None,
        range: ColorRange::Auto,
        colormap: Colormap::Viridis,
        scale: 4,
        shrink: None,
        smooth: false,
        window: None,
        case: None,
        body_color: COLOR_MASKED,
        out: None,
        delay: 8,
        text_scale: None,
        colorbar: true,
        files: Vec::new(),
    };
    while let Some(word) = words.next() {
        // `--name=value` is `--name value`
        let (word, mut joined) = match word.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name.to_string(), Some(value.to_string())),
            _ => (word, None),
        };
        let mut value = |option: &str| joined.take().or_else(|| words.next()).ok_or_else(|| format!("{option} needs a value"));
        match word.as_str() {
            "--field" => args.field = Some(value("--field")?),
            "--range" => {
                let text = value("--range")?;
                args.range = if text == "auto" {
                    ColorRange::Auto
                } else {
                    let [min, max] = numbers::<f64, 2>("--range", &text)?;
                    ColorRange::Fixed { min, max }
                };
            }
            "--colormap" => {
                let name = value("--colormap")?;
                args.colormap = [Colormap::Viridis, Colormap::Diverging, Colormap::Grey, Colormap::Rainbow]
                    .into_iter()
                    .find(|c| c.name() == name)
                    .ok_or_else(|| format!("--colormap: `{name}` is not viridis, diverging, grey or rainbow"))?;
            }
            "--scale" => args.scale = numbers::<u32, 1>("--scale", &value("--scale")?)?[0],
            "--shrink" => args.shrink = Some(numbers::<u32, 1>("--shrink", &value("--shrink")?)?[0]),
            "--window" => args.window = Some(numbers::<f64, 4>("--window", &value("--window")?)?),
            "--case" => args.case = Some(PathBuf::from(value("--case")?)),
            "--body-color" => args.body_color = numbers::<u8, 3>("--body-color", &value("--body-color")?)?,
            "--out" => args.out = Some(PathBuf::from(value("--out")?)),
            "--delay" => args.delay = numbers::<u16, 1>("--delay", &value("--delay")?)?[0],
            "--text-scale" => args.text_scale = Some(numbers::<u32, 1>("--text-scale", &value("--text-scale")?)?[0]),
            "--no-colorbar" => args.colorbar = false,
            "--smooth" => args.smooth = true,
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            _ => args.files.push(PathBuf::from(word.as_str())),
        }
        if let Some(extra) = joined {
            return Err(format!("{word} takes no value (got `{extra}`)"));
        }
    }
    if args.files.is_empty() {
        return Err("no slice data file given".into());
    }
    Ok(args)
}

/// The outlines of the bodies of the case in `plane`.
fn bodies_of(case: &Path, plane: Plane) -> Result<Vec<[f64; 4]>, String> {
    let config = Config::load(case).map_err(|e| format!("{}: {e}", case.display()))?;
    let dir = case.parent().unwrap_or(Path::new("."));
    let mut triangles = Vec::new();
    for g in &config.geometry {
        let path = g.resolved_file(dir);
        let loaded = load_mesh(&path, &LoadOptions::default()).map_err(|e| format!("{}: {e}", path.display()))?;
        let mesh = loaded.mesh;
        for t in &mesh.triangles {
            triangles.push(t.map(|i| {
                let v = mesh.vertices[i as usize];
                g.apply([v.x, v.y, v.z])
            }));
        }
    }
    Ok(plane_section(triangles, plane))
}

fn read(path: &Path) -> Result<SliceData, String> {
    read_slice_data(path).map_err(|e| e.to_string())
}

fn values_of(data: &SliceData, field: &str, path: &Path) -> Result<Vec<f32>, String> {
    data.scalar(field).ok_or_else(|| {
        format!(
            "{}: no field `{field}`; the file has {}",
            path.display(),
            data.scalar_names().join(", ")
        )
    })
}

fn title_of(data: &SliceData, field: &str) -> String {
    let mut title = format!("{field}  {} = {}", data.plane.axis.name(), data.plane.position);
    if let Some(step) = data.step {
        title.push_str(&format!("  step {step}"));
    }
    if let Some(time) = data.time {
        title.push_str(&format!("  t = {time:.4} s"));
    }
    title
}

/// The drawing options of a file; the outlines of the bodies are found once per plane.
struct Drawer<'a> {
    args: &'a Args,
    field: &'a str,
    shrink: u32,
    range: ColorRange,
    bodies: Option<(Plane, Vec<[f64; 4]>)>,
}

impl Drawer<'_> {
    fn draw(&mut self, data: &SliceData, path: &Path) -> Result<SliceImage, String> {
        let values = values_of(data, self.field, path)?;
        let bodies = match &self.args.case {
            None => Vec::new(),
            Some(case) => {
                if self.bodies.as_ref().is_none_or(|(plane, _)| *plane != data.plane) {
                    self.bodies = Some((data.plane, bodies_of(case, data.plane)?));
                }
                self.bodies.as_ref().map(|b| b.1.clone()).unwrap_or_default()
            }
        };
        let options = PlotOptions {
            colormap: self.args.colormap,
            range: self.range,
            scale: self.args.scale,
            shrink: self.shrink,
            smooth: self.args.smooth,
            window: self.args.window,
            colorbar: self.args.colorbar,
            title: Some(title_of(data, self.field)),
            text_scale: self.args.text_scale,
            bodies,
            body_color: self.args.body_color,
        };
        render_values(data, &values, &options).map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn info(args: &Args) -> Result<(), String> {
    for path in &args.files {
        let data = read(path)?;
        println!(
            "{}: plane {} = {}, {} by {} pixels of {} m from ({}, {}), step {}, t = {} s",
            path.display(),
            data.plane.axis.name(),
            data.plane.position,
            data.width,
            data.height,
            data.pixel_size,
            data.origin[0],
            data.origin[1],
            data.step.map_or("?".to_string(), |s| s.to_string()),
            data.time.map_or("?".to_string(), |t| format!("{t:e}")),
        );
        for name in data.scalar_names() {
            let values = data.scalar(&name).unwrap_or_default();
            let finite = values.iter().filter(|v| v.is_finite());
            let (min, max, n) = finite.fold((f32::INFINITY, f32::NEG_INFINITY, 0usize), |(a, b, n), &v| (a.min(v), b.max(v), n + 1));
            println!("  {name}: {min:e} to {max:e} in {n} pixels");
        }
    }
    Ok(())
}

fn png(args: &Args) -> Result<(), String> {
    let field = args.field.as_deref().ok_or("png needs --field")?;
    let mut drawer = Drawer {
        args,
        field,
        shrink: args.shrink.unwrap_or(1),
        range: args.range,
        bodies: None,
    };
    for path in &args.files {
        let data = read(path)?;
        let image = drawer.draw(&data, path)?;
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let dir = match &args.out {
            Some(dir) => dir.clone(),
            None => path.parent().unwrap_or(Path::new(".")).to_path_buf(),
        };
        let to = dir.join(format!("{stem}_{field}.png"));
        image.write_png(&to).map_err(|e| e.to_string())?;
        println!(
            "{}: {} by {} pixels, colours {:e} to {:e}",
            to.display(),
            image.width,
            image.height,
            image.range.0,
            image.range.1
        );
    }
    Ok(())
}

/// The palette of an animation: the colour map, the fixed colours of a plot, and mixtures of
/// the body colour with the colour map for the smoothed edge of the bodies.
fn palette_of(colormap: Colormap, body: [u8; 3]) -> Palette {
    let mut colors = vec![COLOR_CANVAS, COLOR_INK, COLOR_EMPTY, COLOR_MASKED, COLOR_NON_FINITE, body];
    const MIXED: usize = 12;
    for i in 0..MIXED {
        let c = colormap.color(i as f64 / (MIXED - 1) as f64);
        for weight in [1u32, 2, 3] {
            colors.push(std::array::from_fn(|k| ((u32::from(body[k]) * weight + u32::from(c[k]) * (4 - weight) + 2) / 4) as u8));
        }
    }
    let rest = 256 - colors.len();
    colors.extend((0..rest).map(|i| colormap.color(i as f64 / (rest - 1) as f64)));
    Palette::new(colors)
}

fn animation(args: &Args) -> Result<(), String> {
    let field = args.field.as_deref().ok_or("gif needs --field")?;
    let out = args.out.as_deref().ok_or("gif needs --out FILE.gif")?;
    // one range for all frames, so a colour means the same value in each of them
    let range = match args.range {
        ColorRange::Fixed { .. } => args.range,
        ColorRange::Auto => {
            let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
            for path in &args.files {
                let data = read(path)?;
                for v in values_of(&data, field, path)?.into_iter().filter(|v| v.is_finite()) {
                    min = min.min(f64::from(v));
                    max = max.max(f64::from(v));
                }
            }
            // only finite values were taken: no value at all leaves min above max
            if min >= max {
                return Err(format!("the field `{field}` has no range of values in these files; give --range"));
            }
            println!("colours {min:e} to {max:e}: the smallest and the largest value of all files");
            ColorRange::Fixed { min, max }
        }
    };
    let mut drawer = Drawer {
        args,
        field,
        shrink: args.shrink.unwrap_or(8),
        range,
        bodies: None,
    };
    let mut palette = palette_of(args.colormap, args.body_color);
    let io_error = |e: std::io::Error| format!("{}: {e}", out.display());
    let mut gif: Option<Gif<BufWriter<std::fs::File>>> = None;
    let mut size = (0, 0);
    for (n, path) in args.files.iter().enumerate() {
        let data = read(path)?;
        let image = drawer.draw(&data, path)?;
        if gif.is_none() {
            size = (image.width, image.height);
            let file = std::fs::File::create(out).map_err(io_error)?;
            gif = Some(Gif::new(BufWriter::new(file), image.width as usize, image.height as usize, &palette).map_err(io_error)?);
        }
        if (image.width, image.height) != size {
            return Err(format!(
                "{}: its image is {} by {} pixels, the first one {} by {}; the files of an animation need one raster",
                path.display(),
                image.width,
                image.height,
                size.0,
                size.1
            ));
        }
        // the last frame stays four times as long
        let delay = if n + 1 == args.files.len() { args.delay.saturating_mul(4) } else { args.delay };
        if let Some(gif) = gif.as_mut() {
            gif.frame(&palette.indices(&image.rgb), delay).map_err(io_error)?;
        }
        println!("frame {} of {}: {}", n + 1, args.files.len(), path.display());
    }
    if let Some(gif) = gif {
        gif.finish().map_err(io_error)?;
    }
    println!("{}: {} by {} pixels, {} frames", out.display(), size.0, size.1, args.files.len());
    Ok(())
}

fn main() -> ExitCode {
    let mut words = std::env::args().skip(1);
    let command = words.next().unwrap_or_default();
    let run = |go: fn(&Args) -> Result<(), String>| parse(words).and_then(|args| go(&args));
    let result = match command.as_str() {
        "info" => run(info),
        "png" => run(png),
        "gif" => run(animation),
        "" | "-h" | "--help" | "help" => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        other => Err(format!("unknown command `{other}`\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("lbm-slice: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> impl Iterator<Item = String> + '_ {
        text.split_whitespace().map(str::to_string)
    }

    #[test]
    fn options_are_read_in_both_forms() {
        let args = parse(words("--field speed --range=0,400 --window -0.02,0.1,-0.04,0.04 --scale=8 --smooth a.vti b.vti")).unwrap();
        assert_eq!(args.field.as_deref(), Some("speed"));
        assert_eq!(args.range, ColorRange::Fixed { min: 0.0, max: 400.0 });
        assert_eq!(args.window, Some([-0.02, 0.1, -0.04, 0.04]));
        assert_eq!((args.scale, args.shrink, args.smooth), (8, None, true));
        assert_eq!(args.files, [PathBuf::from("a.vti"), PathBuf::from("b.vti")]);
        // the defaults
        let args = parse(words("a.vti")).unwrap();
        assert_eq!((args.scale, args.smooth, args.colorbar, args.delay), (4, false, true, 8));
        assert_eq!(args.range, ColorRange::Auto);
        for bad in ["", "--field", "--range 1 a.vti", "--window 1,2,3 a.vti", "--what a.vti", "--smooth=1 a.vti", "--colormap jet a.vti"] {
            assert!(parse(words(bad)).is_err(), "`{bad}`");
        }
    }

    #[test]
    fn the_palette_of_an_animation_holds_the_colours_of_a_plot() {
        let mut palette = palette_of(Colormap::Rainbow, COLOR_MASKED);
        for c in [COLOR_CANVAS, COLOR_INK, COLOR_EMPTY, COLOR_MASKED, COLOR_NON_FINITE] {
            let i = palette.index(c);
            assert_eq!(palette.indices(&c), [i]);
        }
        // every colour of the map is within a few steps of an entry
        let rgb: Vec<u8> = (0..=1000).flat_map(|i| Colormap::Rainbow.color(f64::from(i) / 1000.0)).collect();
        let entries = palette.indices(&rgb);
        assert!(entries.iter().collect::<std::collections::HashSet<_>>().len() > 150);
    }
}
