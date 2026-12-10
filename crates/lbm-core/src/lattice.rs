//! D3Q27 velocity set in tensor-product order: `q = (cx+1) + 3*(cy+1) + 9*(cz+1)`.

/// Number of discrete velocities.
pub const Q: usize = 27;

/// Lattice speed of sound squared.
pub const CS2: f64 = 1.0 / 3.0;

/// Direction index of the velocity `(cx, cy, cz)`, each component in `-1..=1`.
pub const fn dir_index(cx: i32, cy: i32, cz: i32) -> usize {
    ((cx + 1) + 3 * (cy + 1) + 9 * (cz + 1)) as usize
}

/// Velocity vectors.
pub const C: [[i32; 3]; Q] = {
    let mut c = [[0i32; 3]; Q];
    let mut q = 0;
    while q < Q {
        c[q] = [(q % 3) as i32 - 1, ((q / 3) % 3) as i32 - 1, (q / 9) as i32 - 1];
        q += 1;
    }
    c
};

/// Opposite direction: `OPP[q] == 26 - q`.
pub const OPP: [usize; Q] = {
    let mut o = [0usize; Q];
    let mut q = 0;
    while q < Q {
        o[q] = Q - 1 - q;
        q += 1;
    }
    o
};

/// Weights: 8/27 (rest), 2/27 (faces), 1/54 (edges), 1/216 (corners).
pub const W: [f64; Q] = {
    let mut w = [0.0f64; Q];
    let mut q = 0;
    while q < Q {
        let nonzero = (C[q][0] != 0) as u32 + (C[q][1] != 0) as u32 + (C[q][2] != 0) as u32;
        w[q] = match nonzero {
            0 => 8.0 / 27.0,
            1 => 2.0 / 27.0,
            2 => 1.0 / 54.0,
            _ => 1.0 / 216.0,
        };
        q += 1;
    }
    w
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_and_vectors_agree() {
        for q in 0..Q {
            assert_eq!(dir_index(C[q][0], C[q][1], C[q][2]), q);
            let o = OPP[q];
            assert_eq!([-C[q][0], -C[q][1], -C[q][2]], C[o]);
        }
        assert_eq!(C[13], [0, 0, 0]);
    }

    #[test]
    fn weights_have_lattice_moments() {
        let sum: f64 = W.iter().sum();
        assert!((sum - 1.0).abs() < 1e-15);
        for a in 0..3 {
            let first: f64 = (0..Q).map(|q| W[q] * C[q][a] as f64).sum();
            assert!(first.abs() < 1e-16);
            for b in 0..3 {
                let second: f64 = (0..Q).map(|q| W[q] * (C[q][a] * C[q][b]) as f64).sum();
                let expect = if a == b { CS2 } else { 0.0 };
                assert!((second - expect).abs() < 1e-15);
            }
        }
    }
}
