//! A GIF89a writer for animations of plots: one palette of at most 256 colours for all
//! frames, every frame the full image, LZW with eight-bit symbols, repeated for ever.

use std::io::{self, Write};

/// The palette of an animation and the nearest entry of any colour.
pub struct Palette {
    colors: Vec<[u8; 3]>,
    /// The entry of each colour at six bits per channel; `u16::MAX` until it is asked for.
    nearest: Vec<u16>,
}

impl Palette {
    /// A palette of the first 256 different colours of `colors`.
    pub fn new(colors: impl IntoIterator<Item = [u8; 3]>) -> Self {
        let mut unique: Vec<[u8; 3]> = Vec::new();
        for c in colors {
            if unique.len() < 256 && !unique.contains(&c) {
                unique.push(c);
            }
        }
        Self {
            colors: unique,
            nearest: vec![u16::MAX; 1 << 18],
        }
    }

    /// The entry nearest to `c` (by the sum of the squared channel differences).
    pub fn index(&mut self, c: [u8; 3]) -> u8 {
        let key = (usize::from(c[0] >> 2) << 12) | (usize::from(c[1] >> 2) << 6) | usize::from(c[2] >> 2);
        if self.nearest[key] == u16::MAX {
            let distance = |p: &[u8; 3]| -> u32 { (0..3).map(|k| u32::from(p[k].abs_diff(c[k])).pow(2)).sum() };
            let best = (0..self.colors.len()).min_by_key(|&i| distance(&self.colors[i])).unwrap_or(0);
            self.nearest[key] = best as u16;
        }
        self.nearest[key] as u8
    }

    /// The palette entries of an RGB image.
    pub fn indices(&mut self, rgb: &[u8]) -> Vec<u8> {
        rgb.as_chunks::<3>().0.iter().map(|&c| self.index(c)).collect()
    }
}

/// The LZW stream of `indices` with eight-bit symbols, before the split into sub-blocks.
pub fn lzw(indices: &[u8]) -> Vec<u8> {
    const CLEAR: u32 = 256;
    const END: u32 = 257;
    let mut out = Vec::with_capacity(indices.len() / 2 + 16);
    let (mut acc, mut bits) = (0u64, 0u32);
    let mut put = |code: u32, size: u32, out: &mut Vec<u8>| {
        acc |= u64::from(code) << bits;
        bits += size;
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    };
    // `table[prefix * 256 + symbol]`: the code of the string, 0 for none (codes start at 258)
    let mut table = vec![0u16; 4096 * 256];
    let mut used: Vec<u32> = Vec::with_capacity(4096);
    let (mut size, mut next) = (9u32, END + 1);
    put(CLEAR, size, &mut out);
    let Some((&first, rest)) = indices.split_first() else {
        put(END, size, &mut out);
        if bits > 0 {
            out.push(acc as u8);
        }
        return out;
    };
    let mut prefix = u32::from(first);
    for &symbol in rest {
        let key = prefix * 256 + u32::from(symbol);
        let code = table[key as usize];
        if code != 0 {
            prefix = u32::from(code);
            continue;
        }
        put(prefix, size, &mut out);
        if next < 4096 {
            table[key as usize] = next as u16;
            used.push(key);
            next += 1;
            // the decoder is one entry behind: it widens its codes one code later
            if next > (1 << size) && size < 12 {
                size += 1;
            }
        } else {
            put(CLEAR, size, &mut out);
            for &k in &used {
                table[k as usize] = 0;
            }
            used.clear();
            size = 9;
            next = END + 1;
        }
        prefix = u32::from(symbol);
    }
    put(prefix, size, &mut out);
    // the entry the decoder adds after that code may widen the end code
    if next < 4096 {
        next += 1;
        if next > (1 << size) && size < 12 {
            size += 1;
        }
    }
    put(END, size, &mut out);
    if bits > 0 {
        out.push(acc as u8);
    }
    out
}

/// The symbols of an LZW stream of [`lzw`]: the check of the writer.
#[cfg(test)]
pub fn unlzw(stream: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let (mut acc, mut bits, mut at) = (0u64, 0u32, 0usize);
    let (mut size, mut next) = (9u32, 258u32);
    let mut table: Vec<Vec<u8>> = Vec::new();
    let mut previous: Option<Vec<u8>> = None;
    loop {
        while bits < size {
            acc |= u64::from(stream[at]) << bits;
            at += 1;
            bits += 8;
        }
        let code = (acc & ((1 << size) - 1)) as u32;
        acc >>= size;
        bits -= size;
        if code == 256 {
            table.clear();
            size = 9;
            next = 258;
            previous = None;
            continue;
        }
        if code == 257 {
            return out;
        }
        let entry = if code < 256 {
            vec![code as u8]
        } else if ((code - 258) as usize) < table.len() {
            table[(code - 258) as usize].clone()
        } else {
            let mut e = previous.clone().expect("a first code that is not a symbol");
            e.push(e[0]);
            e
        };
        out.extend_from_slice(&entry);
        if let Some(mut p) = previous.take()
            && next < 4096
        {
            p.push(entry[0]);
            table.push(p);
            next += 1;
            if next == (1 << size) && size < 12 {
                size += 1;
            }
        }
        previous = Some(entry);
    }
}

/// An animation being written.
pub struct Gif<W: Write> {
    writer: W,
    width: u16,
    height: u16,
}

impl<W: Write> Gif<W> {
    /// Starts an animation of `width` by `height` pixels that repeats for ever.
    pub fn new(mut writer: W, width: usize, height: usize, palette: &Palette) -> io::Result<Self> {
        let (width, height) = match (u16::try_from(width), u16::try_from(height)) {
            (Ok(w), Ok(h)) if w > 0 && h > 0 => (w, h),
            _ => return Err(io::Error::other(format!("a GIF of {width} by {height} pixels cannot be written"))),
        };
        writer.write_all(b"GIF89a")?;
        writer.write_all(&width.to_le_bytes())?;
        writer.write_all(&height.to_le_bytes())?;
        // a global table of 256 colours, eight bits per channel
        writer.write_all(&[0xF7, 0, 0])?;
        let mut table = [0u8; 768];
        for (i, c) in palette.colors.iter().enumerate() {
            table[i * 3..i * 3 + 3].copy_from_slice(c);
        }
        writer.write_all(&table)?;
        writer.write_all(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")?;
        Ok(Self { writer, width, height })
    }

    /// Adds a frame of palette entries, shown for `delay` hundredths of a second.
    pub fn frame(&mut self, indices: &[u8], delay: u16) -> io::Result<()> {
        if indices.len() != usize::from(self.width) * usize::from(self.height) {
            return Err(io::Error::other(format!(
                "a frame of {} pixels for an animation of {} by {}",
                indices.len(),
                self.width,
                self.height
            )));
        }
        self.writer.write_all(&[0x21, 0xF9, 4, 0])?;
        self.writer.write_all(&delay.to_le_bytes())?;
        self.writer.write_all(&[0, 0, 0x2C, 0, 0, 0, 0])?;
        self.writer.write_all(&self.width.to_le_bytes())?;
        self.writer.write_all(&self.height.to_le_bytes())?;
        self.writer.write_all(&[0, 8])?;
        for block in lzw(indices).chunks(255) {
            self.writer.write_all(&[block.len() as u8])?;
            self.writer.write_all(block)?;
        }
        self.writer.write_all(&[0])
    }

    /// Ends the file.
    pub fn finish(mut self) -> io::Result<()> {
        self.writer.write_all(&[0x3B])?;
        self.writer.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lzw_stream_decodes_to_its_symbols() {
        // runs, a ramp, noise long enough to fill the table several times, and short inputs
        let mut state = 12345u32;
        let mut noise = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let mut cases: Vec<Vec<u8>> = vec![vec![], vec![7], vec![7, 7], vec![0; 5000], (0..=255).collect()];
        cases.push((0..60000).map(|i| (i / 7 % 251) as u8).collect());
        cases.push((0..40000).map(|_| noise()).collect());
        cases.push((0..40000).map(|i| if i % 3 == 0 { noise() & 3 } else { 9 }).collect());
        for symbols in cases {
            assert_eq!(unlzw(&lzw(&symbols)), symbols, "{} symbols", symbols.len());
        }
    }

    #[test]
    fn a_palette_gives_its_own_colours_and_the_nearest_of_others() {
        let mut palette = Palette::new([[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 0, 0], [0, 0, 255]]);
        assert_eq!(palette.colors.len(), 4);
        assert_eq!(palette.indices(&[255, 255, 255, 250, 10, 5, 20, 20, 200, 3, 3, 3]), [1, 2, 3, 0]);
    }

    #[test]
    fn an_animation_has_the_blocks_of_the_format() {
        let mut palette = Palette::new([[0, 0, 0], [255, 255, 255]]);
        let mut bytes = Vec::new();
        let mut gif = Gif::new(&mut bytes, 3, 2, &palette).unwrap();
        let frame = palette.indices(&[0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255]);
        gif.frame(&frame, 8).unwrap();
        gif.frame(&frame, 30).unwrap();
        assert!(gif.frame(&frame[..5], 8).is_err());
        gif.finish().unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert_eq!(&bytes[6..10], &[3, 0, 2, 0]);
        // header 13, table 768, loop block 19, then the first frame
        let at = 13 + 768 + 19;
        assert_eq!(&bytes[at..at + 8], &[0x21, 0xF9, 4, 0, 8, 0, 0, 0]);
        assert_eq!(bytes[at + 8], 0x2C);
        assert_eq!(*bytes.last().unwrap(), 0x3B);
        assert!(Gif::new(Vec::new(), 70000, 2, &palette).is_err());
    }
}
