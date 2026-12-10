//! Colour maps for slice images.

use serde::{Deserialize, Serialize};

/// Maps a value in `0..=1` to a colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Colormap {
    /// Dark purple to yellow with monotonically rising lightness; for magnitudes.
    #[default]
    Viridis,
    /// Blue, white at the middle of the range, red; for signed quantities.
    Diverging,
    /// Black to white.
    Grey,
    /// Blue, cyan, green, yellow, red: the hues from 240 to 0 degrees at full saturation
    /// and value, linear in the hue. Its lightness is not monotonic.
    Rainbow,
}

impl Colormap {
    /// Name used in configuration files.
    pub const fn name(self) -> &'static str {
        match self {
            Colormap::Viridis => "viridis",
            Colormap::Diverging => "diverging",
            Colormap::Grey => "grey",
            Colormap::Rainbow => "rainbow",
        }
    }

    /// Colour at `t`, which is clamped to `0..=1`. A NaN maps to the colour of 0.
    pub fn color(self, t: f64) -> [u8; 3] {
        let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        match self {
            Colormap::Viridis => viridis(t),
            Colormap::Diverging => {
                if t < 0.5 {
                    let s = to_byte(2.0 * t);
                    [s, s, 255]
                } else {
                    let s = to_byte(2.0 * (1.0 - t));
                    [255, s, s]
                }
            }
            Colormap::Grey => {
                let g = to_byte(t);
                [g, g, g]
            }
            Colormap::Rainbow => {
                // four pieces of equal length, each moving one channel
                let s = 4.0 * t;
                if s < 1.0 {
                    [0, to_byte(s), 255]
                } else if s < 2.0 {
                    [0, 255, to_byte(2.0 - s)]
                } else if s < 3.0 {
                    [to_byte(s - 2.0), 255, 0]
                } else {
                    [255, to_byte(4.0 - s), 0]
                }
            }
        }
    }
}

fn to_byte(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Sixth-degree polynomial fit of the viridis colour map; it stays within 4/255 of the
/// tabulated map.
fn viridis(t: f64) -> [u8; 3] {
    const C: [[f64; 3]; 7] = [
        [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
        [0.1050930431085774, 1.404613529898575, 1.384590162594685],
        [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
        [-4.634230498983486, -5.799100973351585, -19.33244095627987],
        [6.228269936347081, 14.17993336680509, 56.69055260068105],
        [4.776384997670288, -13.74514537774601, -65.35303263337234],
        [-5.435455855934631, 4.645852612178535, 26.3124352495832],
    ];
    let mut rgb = [0u8; 3];
    for (channel, out) in rgb.iter_mut().enumerate() {
        let mut v = 0.0;
        for coefficient in C.iter().rev() {
            v = v * t + coefficient[channel];
        }
        *out = to_byte(v);
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relative luminance of an sRGB colour.
    fn luminance(rgb: [u8; 3]) -> f64 {
        let lin = |u: u8| {
            let u = f64::from(u) / 255.0;
            if u <= 0.04045 {
                u / 12.92
            } else {
                ((u + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
    }

    #[test]
    fn viridis_matches_the_tabulated_map() {
        // Every eighth of the range, from the published 256-entry table.
        let anchors: [[u8; 3]; 9] = [
            [68, 1, 84],
            [71, 45, 123],
            [59, 82, 139],
            [44, 114, 142],
            [33, 145, 140],
            [40, 174, 128],
            [94, 201, 98],
            [173, 220, 48],
            [253, 231, 37],
        ];
        let tolerance = 5;
        let mut worst = 0;
        for (i, anchor) in anchors.iter().enumerate() {
            let got = Colormap::Viridis.color(i as f64 / 8.0);
            for c in 0..3 {
                worst = worst.max((i32::from(got[c]) - i32::from(anchor[c])).abs());
            }
        }
        println!("viridis: worst channel difference {worst} (tolerance {tolerance})");
        assert!(worst <= tolerance);
    }

    /// Largest drop of the luminance between consecutive steps of `map`, walking from
    /// `from` to `to` (fractions of the map) in the direction that should get lighter.
    fn largest_drop(map: Colormap, from: f64, to: f64) -> f64 {
        let steps = 512;
        let mut previous = luminance(map.color(from));
        let mut worst = 0.0f64;
        for i in 1..=steps {
            let t = from + (to - from) * i as f64 / steps as f64;
            let l = luminance(map.color(t));
            worst = worst.max(previous - l);
            previous = l;
        }
        worst
    }

    #[test]
    fn lightness_is_monotonic_where_it_must_be() {
        // Rounding a channel to 8 bits moves the luminance by up to about 0.003, so a
        // step backwards of that size is rounding noise and not a reversal of the map.
        let tolerance = 0.004;
        let cases = [
            ("viridis", Colormap::Viridis, 0.0, 1.0),
            ("grey", Colormap::Grey, 0.0, 1.0),
            // Each arm of the diverging map gets lighter towards the white midpoint.
            ("diverging, blue arm", Colormap::Diverging, 0.0, 0.5),
            ("diverging, red arm", Colormap::Diverging, 1.0, 0.5),
        ];
        for (name, map, from, to) in cases {
            let drop = largest_drop(map, from, to);
            let gain = luminance(map.color(to)) - luminance(map.color(from));
            println!(
                "{name}: largest luminance drop {drop:.5} (tolerance {tolerance}), total gain {gain:.3}"
            );
            assert!(drop <= tolerance, "{name} gets darker by {drop}");
            assert!(gain > 0.5, "{name} gains only {gain} in luminance");
        }
    }

    #[test]
    fn end_points_and_clamping() {
        assert_eq!(Colormap::Grey.color(0.0), [0, 0, 0]);
        assert_eq!(Colormap::Grey.color(1.0), [255, 255, 255]);
        assert_eq!(Colormap::Grey.color(7.0), [255, 255, 255]);
        assert_eq!(Colormap::Grey.color(-7.0), [0, 0, 0]);
        assert_eq!(Colormap::Grey.color(f64::NAN), [0, 0, 0]);
        assert_eq!(Colormap::Diverging.color(0.0), [0, 0, 255]);
        assert_eq!(Colormap::Diverging.color(0.5), [255, 255, 255]);
        assert_eq!(Colormap::Diverging.color(1.0), [255, 0, 0]);
    }

    #[test]
    fn the_rainbow_goes_from_blue_through_green_to_red() {
        let anchors = [
            (0.0, [0, 0, 255]),
            (0.25, [0, 255, 255]),
            (0.5, [0, 255, 0]),
            (0.75, [255, 255, 0]),
            (1.0, [255, 0, 0]),
        ];
        for (t, color) in anchors {
            assert_eq!(Colormap::Rainbow.color(t), color, "at {t}");
        }
        assert_eq!(Colormap::Rainbow.color(-1.0), [0, 0, 255]);
        assert_eq!(Colormap::Rainbow.color(2.0), [255, 0, 0]);
        // no jump between neighbouring values
        let steps = 1024;
        let mut worst = 0;
        for i in 0..steps {
            let a = Colormap::Rainbow.color(i as f64 / steps as f64);
            let b = Colormap::Rainbow.color((i + 1) as f64 / steps as f64);
            for c in 0..3 {
                worst = worst.max((i32::from(a[c]) - i32::from(b[c])).abs());
            }
        }
        println!("rainbow: largest channel step {worst} over {steps} steps");
        assert!(worst <= 2);
    }

    #[test]
    fn names_round_trip_through_serde() {
        for map in [
            Colormap::Viridis,
            Colormap::Diverging,
            Colormap::Grey,
            Colormap::Rainbow,
        ] {
            let json = serde_json::to_string(&map).unwrap();
            assert_eq!(json, format!("\"{}\"", map.name()));
            assert_eq!(serde_json::from_str::<Colormap>(&json).unwrap(), map);
        }
    }
}
