//! Counts the 64-bit words of a file that repeat an earlier word exactly, by the
//! distance to the previous occurrence and by the length of the repeated run. It shows
//! what a compressor with a long window can find in a checkpoint.
//!
//! Usage: repeats <file> [low bits to ignore, default 0]
//! With low bits ignored, two words count as the same when their remaining high bits agree.

use std::collections::HashMap;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: repeats <file> [low bits to ignore]");
    let ignore: u32 = args
        .next()
        .map_or(0, |s| s.parse().expect("number of bits"));
    let raw = std::fs::read(&path).expect("read");
    let words: Vec<u64> = raw
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut last: HashMap<u64, usize> = HashMap::with_capacity(words.len());
    // Offset to the previous occurrence of each word, 0 for a first occurrence or a zero.
    let mut offset = vec![0usize; words.len()];
    let (mut zero, mut first) = (0usize, 0usize);
    for (i, &w) in words.iter().enumerate() {
        if w == 0 {
            zero += 1;
        } else if let Some(j) = last.insert(w >> ignore, i) {
            offset[i] = i - j;
        } else {
            first += 1;
        }
    }
    let total = words.len();
    let repeated = total - zero - first;
    let pct = |n: usize| 100.0 * n as f64 / total as f64;
    println!(
        "{path}: {:.1} MB, {total} words, lowest {ignore} bits ignored",
        raw.len() as f64 / 1e6
    );
    println!(
        "  zero words                      {zero:>10}  {:5.1} %",
        pct(zero)
    );
    println!(
        "  non-zero, first occurrence      {first:>10}  {:5.1} %",
        pct(first)
    );
    println!(
        "  non-zero, repeats an earlier one{repeated:>10}  {:5.1} %",
        pct(repeated)
    );

    println!("  repeats by distance to the previous occurrence:");
    let limits = [
        (1.0, "under 1 MiB"),
        (8.0, "1 to 8 MiB"),
        (32.0, "8 to 32 MiB"),
        (f64::INFINITY, "over 32 MiB"),
    ];
    let mut by_distance = [0usize; 4];
    for &d in offset.iter().filter(|&&d| d != 0) {
        let mib = (d * 8) as f64 / (1u64 << 20) as f64;
        by_distance[limits.iter().position(|&(l, _)| mib < l).unwrap()] += 1;
    }
    for (n, (_, label)) in by_distance.iter().zip(limits) {
        println!("    {label:<14} {n:>10}  {:5.1} % of the file", pct(*n));
    }

    println!("  repeats by length of the run copied from one place:");
    let bins = [
        (1, "1 word"),
        (3, "2 to 3"),
        (4, "4"),
        (15, "5 to 15"),
        (16, "16"),
        (63, "17 to 63"),
        (64, "64"),
        (usize::MAX, "over 64"),
    ];
    let mut by_run = [0usize; 8];
    let mut i = 0;
    while i < total {
        if offset[i] == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < total && offset[i] == offset[start] {
            i += 1;
        }
        let run = i - start;
        by_run[bins.iter().position(|&(l, _)| run <= l).unwrap()] += run;
    }
    for (n, (_, label)) in by_run.iter().zip(bins) {
        println!("    {label:<14} {n:>10}  {:5.1} % of the file", pct(*n));
    }
}
