//! The checkpoint container: round trip, damage, crashes and rotation.

mod common;

use std::path::Path;
use std::time::Instant;

use common::{run_script, scratch};
use lbm_io::checkpoint::{POINTER_FILE, SECTION_ALIGN};
use lbm_io::{CheckpointError, CheckpointReader, CheckpointStore, CheckpointWriter, Dtype};

/// Deterministic test data: a different stream for every seed.
fn noise(seed: u64, count: usize) -> Vec<u64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        })
        .collect()
}

/// What a solver stores: topology bytes, one distribution buffer per level (raw 8-byte
/// elements), and the configuration text.
struct State {
    topology: Vec<u8>,
    f_level0: Vec<f64>,
    f_level1: Vec<i64>,
    owners: Vec<i32>,
    config: String,
}

fn state() -> State {
    State {
        topology: noise(1, 1000).iter().map(|v| *v as u8).collect(),
        // Every bit pattern, including NaNs with payloads, must come back unchanged.
        f_level0: noise(2, 3 * 27 * 64)
            .iter()
            .map(|v| f64::from_bits(*v))
            .collect(),
        f_level1: noise(3, 5 * 27 * 64).iter().map(|v| *v as i64).collect(),
        owners: (0..8).map(|i| i - 3).collect(),
        config: "[case]\nname = \"cavity3d\"\n# 한글 주석도 그대로 남는다\n".to_string(),
    }
}

const STEP: u64 = 123_456;
// A time that is not exactly representable in decimal with few digits.
const TIME: f64 = 0.1 + 0.2;

fn meta() -> serde_json::Value {
    serde_json::json!({
        "levels": 2,
        "storage": "fp64",
        "dt0": 7.8125e-4,
        "steps_per_level": [123456, 246912],
    })
}

fn write_state(writer: &mut CheckpointWriter, state: &State) {
    writer.write("topology", &state.topology).unwrap();
    writer.write("level0/f", &state.f_level0).unwrap();
    // A buffer that arrives in pieces, as when it is downloaded from a GPU.
    let mut section = writer
        .begin("level1/f", Dtype::I64, state.f_level1.len() as u64)
        .unwrap();
    for piece in state.f_level1.chunks(1000) {
        section.write(piece).unwrap();
    }
    assert_eq!(section.remaining(), 0);
    section.finish().unwrap();
    writer.write("owners", &state.owners).unwrap();
    writer.write::<f32>("empty", &[]).unwrap();
    writer.write_text("config.toml", &state.config).unwrap();
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn file_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn a_checkpoint_comes_back_bit_for_bit() {
    let dir = scratch("chk_round_trip");
    let path = dir.join("state.chk");
    let state = state();
    let mut writer = CheckpointWriter::create(&path, STEP, TIME, meta()).unwrap();
    write_state(&mut writer, &state);
    // Nothing exists under the final name until the file is complete.
    assert_eq!(file_names(&dir), ["state.chk.tmp"]);
    let info = writer.finish().unwrap();
    assert_eq!(file_names(&dir), ["state.chk"]);
    assert_eq!(info.step, STEP);
    assert_eq!(info.bytes, std::fs::metadata(&path).unwrap().len());

    let mut reader = CheckpointReader::open(&path).unwrap();
    assert_eq!(reader.step(), STEP);
    assert_eq!(reader.time().to_bits(), TIME.to_bits());
    assert_eq!(reader.meta(), &meta());
    assert_eq!(reader.info(), info);
    let names: Vec<&str> = reader.sections().iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "topology",
            "level0/f",
            "level1/f",
            "owners",
            "empty",
            "config.toml"
        ]
    );
    for section in reader.sections() {
        assert_eq!(
            section.offset % SECTION_ALIGN,
            0,
            "{} is not aligned",
            section.name
        );
        assert_eq!(section.bytes, section.count * section.dtype.size());
    }
    assert_eq!(reader.section("level0/f").unwrap().dtype, Dtype::F64);
    assert_eq!(reader.section("level0/f").unwrap().count, 3 * 27 * 64);
    assert!(reader.has_section("owners") && !reader.has_section("level2/f"));

    // Straight into buffers the solver already owns.
    let mut f0 = vec![0.0f64; state.f_level0.len()];
    reader.read_into("level0/f", &mut f0).unwrap();
    assert_eq!(bits(&f0), bits(&state.f_level0));
    assert_eq!(reader.read_vec::<i64>("level1/f").unwrap(), state.f_level1);
    assert_eq!(reader.read_vec::<u8>("topology").unwrap(), state.topology);
    assert_eq!(reader.read_vec::<i32>("owners").unwrap(), state.owners);
    assert_eq!(reader.read_vec::<f32>("empty").unwrap(), Vec::<f32>::new());
    assert_eq!(reader.read_text("config.toml").unwrap(), state.config);

    // In pieces of the caller's choosing, as when a buffer is uploaded to a GPU.
    let mut stream = reader.stream("level1/f").unwrap();
    assert_eq!(stream.info().count, state.f_level1.len() as u64);
    let mut f1 = vec![0i64; state.f_level1.len()];
    for piece in f1.chunks_mut(777) {
        stream.read(piece).unwrap();
    }
    assert_eq!(stream.remaining(), 0);
    stream.finish().unwrap();
    assert_eq!(f1, state.f_level1);

    reader.verify().unwrap();

    // Requests that do not fit the file.
    let error = reader.read_vec::<f32>("level0/f").unwrap_err();
    println!("wrong type   -> {error}");
    assert!(matches!(error, CheckpointError::TypeMismatch { .. }));
    let error = reader.read_into("level0/f", &mut [0.0f64; 10]).unwrap_err();
    println!("wrong length -> {error}");
    assert!(matches!(
        error,
        CheckpointError::LengthMismatch {
            stored: 5184,
            requested: 10,
            ..
        }
    ));
    let error = reader.read_vec::<f64>("level7/f").unwrap_err();
    println!("no section   -> {error}");
    assert!(matches!(error, CheckpointError::NoSuchSection { .. }));
    assert!(matches!(
        reader.read_text("owners"),
        Err(CheckpointError::TypeMismatch { .. })
    ));

    // A reader written from the format description agrees on every checksum.
    let report = run_script("check_chk.py", &[path.as_os_str()]);
    let report: serde_json::Value = serde_json::from_str(report.trim()).unwrap();
    assert_eq!(report["ok"], true);
    assert_eq!(report["step"], STEP);
    assert_eq!(report["time"].as_f64().unwrap().to_bits(), TIME.to_bits());
    assert_eq!(report["meta"], meta());
    let level0: Vec<u8> = state
        .f_level0
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let level1: Vec<u8> = state
        .f_level1
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let sections = report["sections"].as_array().unwrap();
    assert_eq!(sections.len(), 6);
    assert_eq!(sections[1]["crc32"], crc32fast::hash(&level0));
    assert_eq!(sections[2]["crc32"], crc32fast::hash(&level1));
    assert_eq!(
        sections[5]["crc32"],
        crc32fast::hash(state.config.as_bytes())
    );
    println!(
        "{} bytes, {} sections; Python reader: {}",
        info.bytes,
        sections.len(),
        report["sections"]
    );
}

/// Flips one bit of the byte at `offset`.
fn flip(path: &Path, offset: u64) {
    let mut bytes = std::fs::read(path).unwrap();
    bytes[offset as usize] ^= 0x10;
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn damage_is_detected() {
    let dir = scratch("chk_damage");
    let good = dir.join("good.chk");
    let state = state();
    let mut writer = CheckpointWriter::create(&good, STEP, TIME, meta()).unwrap();
    write_state(&mut writer, &state);
    writer.finish().unwrap();
    let reader = CheckpointReader::open(&good).unwrap();
    let level0 = reader.section("level0/f").unwrap().clone();
    let length = reader.info().bytes;
    drop(reader);
    let copy = |name: &str| {
        let path = dir.join(name);
        std::fs::copy(&good, &path).unwrap();
        path
    };

    // One flipped bit in the middle of a section: the container opens, the section
    // does not read, the other sections do.
    let path = copy("bit_in_section.chk");
    flip(&path, level0.offset + level0.bytes / 2);
    let mut reader = CheckpointReader::open(&path).unwrap();
    let error = reader.read_vec::<f64>("level0/f").unwrap_err();
    println!("section bit  -> {error}");
    assert!(matches!(&error, CheckpointError::Checksum { name, .. } if name == "level0/f"));
    assert_eq!(reader.read_vec::<i64>("level1/f").unwrap(), state.f_level1);
    let error = reader.verify().unwrap_err();
    assert!(matches!(error, CheckpointError::Checksum { .. }));
    let script = common::python()
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/check_chk.py"))
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        !script.status.success(),
        "the Python reader accepted a damaged section"
    );
    assert!(String::from_utf8_lossy(&script.stdout).contains("level0/f"));

    // One flipped bit in the JSON header.
    let path = copy("bit_in_header.chk");
    flip(&path, 40 + 20);
    let error = CheckpointReader::open(&path).unwrap_err();
    println!("header bit   -> {error}");
    assert!(matches!(error, CheckpointError::HeaderChecksum { .. }));

    // The end of the file is missing.
    let path = copy("cut.chk");
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 100]).unwrap();
    let error = CheckpointReader::open(&path).unwrap_err();
    println!("truncated    -> {error}");
    assert!(
        matches!(error, CheckpointError::Truncated { expected, actual, .. } if expected == length && actual == length - 100)
    );

    // Bytes appended after the end.
    let path = copy("longer.chk");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(&[0u8; 16]);
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        CheckpointReader::open(&path),
        Err(CheckpointError::Truncated { .. })
    ));

    // Not a checkpoint at all, a future version, and a file shorter than the preamble.
    let path = copy("magic.chk");
    flip(&path, 3);
    let error = CheckpointReader::open(&path).unwrap_err();
    println!("magic        -> {error}");
    assert!(matches!(error, CheckpointError::NotACheckpoint { .. }));
    let path = copy("version.chk");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let error = CheckpointReader::open(&path).unwrap_err();
    println!("version      -> {error}");
    assert!(matches!(
        error,
        CheckpointError::UnsupportedVersion { found: 2, .. }
    ));
    let path = dir.join("tiny.chk");
    std::fs::write(&path, b"LBMCHKPT").unwrap();
    assert!(matches!(
        CheckpointReader::open(&path),
        Err(CheckpointError::NotACheckpoint { .. })
    ));
    let error = CheckpointReader::open(&dir.join("absent.chk")).unwrap_err();
    assert!(matches!(error, CheckpointError::Io { .. }));
}

#[test]
fn misuse_of_the_writer_cannot_produce_a_file() {
    let dir = scratch("chk_misuse");
    let path = dir.join("state.chk");

    // A section that received less than was declared.
    let mut writer = CheckpointWriter::create(&path, 1, 0.0, meta()).unwrap();
    let mut section = writer.begin("f", Dtype::F64, 100).unwrap();
    section.write(&[1.0f64; 60]).unwrap();
    let error = section.finish().unwrap_err();
    println!("short section  -> {error}");
    assert!(matches!(
        error,
        CheckpointError::SectionSize {
            expected: 800,
            written: 480,
            ..
        }
    ));
    let error = writer.finish().unwrap_err();
    println!("then finishing -> {error}");
    assert!(matches!(error, CheckpointError::SectionSize { .. }));
    assert!(file_names(&dir).is_empty(), "{:?}", file_names(&dir));

    // A section that is dropped without being finished (an error path in the caller).
    let mut writer = CheckpointWriter::create(&path, 1, 0.0, meta()).unwrap();
    {
        let mut section = writer.begin("f", Dtype::F64, 4).unwrap();
        section.write(&[1.0f64; 4]).unwrap();
    }
    assert!(writer.write("g", &[1u8]).is_err());
    assert!(writer.finish().is_err());
    assert!(file_names(&dir).is_empty());

    let mut writer = CheckpointWriter::create(&path, 1, 0.0, meta()).unwrap();
    // More data than declared, and data of the wrong type.
    let mut section = writer.begin("f", Dtype::F64, 2).unwrap();
    assert!(matches!(
        section.write(&[0.0f64; 3]),
        Err(CheckpointError::SectionSize { .. })
    ));
    assert!(matches!(
        section.write(&[0i64; 2]),
        Err(CheckpointError::TypeMismatch { .. })
    ));
    section.write(&[0.0f64; 2]).unwrap();
    section.finish().unwrap();
    // Names.
    assert!(matches!(
        writer.write("f", &[0u8]),
        Err(CheckpointError::DuplicateSection(_))
    ));
    for name in ["", "two words", "tab\t", &"x".repeat(65)] {
        assert!(matches!(
            writer.write(name, &[0u8]),
            Err(CheckpointError::BadName(_))
        ));
    }
    // None of the refused calls damaged the file being written.
    writer.finish().unwrap();
    let mut reader = CheckpointReader::open(&path).unwrap();
    assert_eq!(reader.read_vec::<f64>("f").unwrap(), [0.0, 0.0]);
    assert_eq!(reader.sections().len(), 1);

    // A time that is not a number.
    assert!(matches!(
        CheckpointWriter::create(&dir.join("nan.chk"), 1, f64::NAN, meta()),
        Err(CheckpointError::BadTime(_))
    ));

    // A writer that is dropped (the caller returned early) leaves nothing behind.
    let other = dir.join("dropped.chk");
    let mut writer = CheckpointWriter::create(&other, 1, 0.0, meta()).unwrap();
    writer.write("f", &[1.0f64; 10]).unwrap();
    drop(writer);
    assert_eq!(file_names(&dir), ["state.chk"]);

    // More sections than the default limit, when asked for.
    let many = dir.join("many.chk");
    let mut writer = CheckpointWriter::create_with(&many, 1, 0.0, meta(), 600).unwrap();
    for i in 0..600u32 {
        writer.write(&format!("level{i}/f"), &[i]).unwrap();
    }
    assert!(matches!(
        writer.write("one_more", &[0u32]),
        Err(CheckpointError::TooManySections(600))
    ));
    writer.finish().unwrap();
    let mut reader = CheckpointReader::open(&many).unwrap();
    assert_eq!(reader.read_vec::<u32>("level599/f").unwrap(), [599]);
}

fn commit(store: &CheckpointStore, step: u64, keep: usize) {
    let mut writer = store.begin(step, step as f64 * 0.5, meta()).unwrap();
    writer.write("f", &noise(step, 2000)).unwrap();
    store.commit(writer, keep).unwrap();
}

#[test]
fn a_crash_while_writing_leaves_the_previous_checkpoint_in_place() {
    let dir = scratch("chk_crash");
    let store = CheckpointStore::new(dir.join("checkpoints"));
    assert_eq!(
        store.latest().unwrap(),
        None,
        "an absent directory has no checkpoint"
    );
    commit(&store, 100, 2);
    let first = store.latest().unwrap().unwrap();
    assert_eq!(first.step, 100);
    assert_eq!(first.path, store.path_for(100));

    // The process dies while the second checkpoint is being written.
    let mut writer = store.begin(200, 100.0, meta()).unwrap();
    writer.write("f", &noise(200, 2000)).unwrap();
    let mut section = writer.begin("g", Dtype::F64, 1_000_000).unwrap();
    section.write(&[1.0f64; 5000]).unwrap();
    std::mem::forget(section);
    writer.simulate_crash();
    assert_eq!(
        file_names(store.dir()),
        ["chk_0000000100.chk", "chk_0000000200.chk.tmp", POINTER_FILE]
    );

    // The next start finds the first checkpoint, whole.
    let latest = store.latest().unwrap().unwrap();
    assert_eq!(latest, first);
    assert_eq!(store.pointer().unwrap().step, 100);
    assert_eq!(store.pointer().unwrap().file, "chk_0000000100.chk");
    let mut reader = CheckpointReader::open(&latest.path).unwrap();
    assert_eq!(reader.read_vec::<u64>("f").unwrap(), noise(100, 2000));
    // The leftover is recognisably incomplete.
    let error =
        CheckpointReader::open(&dir.join("checkpoints/chk_0000000200.chk.tmp")).unwrap_err();
    println!("leftover   -> {error}");
    assert!(matches!(error, CheckpointError::Incomplete { .. }));

    // Writing the next checkpoint clears the leftover away.
    commit(&store, 300, 2);
    assert_eq!(
        file_names(store.dir()),
        ["chk_0000000100.chk", "chk_0000000300.chk", POINTER_FILE]
    );
    assert_eq!(store.latest().unwrap().unwrap().step, 300);

    // The process dies after the rename but before the pointer file is updated: the
    // directory is the authority, so the new checkpoint is found.
    let mut writer = store.begin(400, 200.0, meta()).unwrap();
    writer.write("f", &noise(400, 2000)).unwrap();
    writer.finish().unwrap();
    assert_eq!(store.pointer().unwrap().step, 300);
    assert_eq!(store.latest().unwrap().unwrap().step, 400);

    // The newest file is damaged on disk: the one before it is used.
    let newest = store.path_for(400);
    let bytes = std::fs::read(&newest).unwrap();
    std::fs::write(&newest, &bytes[..bytes.len() / 2]).unwrap();
    assert_eq!(store.latest().unwrap().unwrap().step, 300);
    let steps: Vec<u64> = store.valid().unwrap().iter().map(|c| c.step).collect();
    assert_eq!(steps, [300, 100]);
    // A pointer file that is damaged does not matter either.
    std::fs::write(store.pointer_path(), b"{ not json").unwrap();
    assert_eq!(store.pointer(), None);
    assert_eq!(store.latest().unwrap().unwrap().step, 300);
}

#[test]
fn rotation_keeps_the_newest_checkpoints() {
    let dir = scratch("chk_rotation");
    let store = CheckpointStore::new(&dir);
    for step in [10, 20, 30, 40, 50] {
        commit(&store, step, 2);
        // The new file is in place before an old one goes.
        assert_eq!(store.latest().unwrap().unwrap().step, step);
        assert_eq!(store.pointer().unwrap().step, step);
    }
    assert_eq!(
        file_names(&dir),
        ["chk_0000000040.chk", "chk_0000000050.chk", POINTER_FILE]
    );
    let steps: Vec<u64> = store
        .list()
        .unwrap()
        .iter()
        .map(|(step, _)| *step)
        .collect();
    assert_eq!(steps, [40, 50]);

    // Raising the number kept takes effect from the next checkpoint on.
    commit(&store, 60, 4);
    commit(&store, 70, 4);
    assert_eq!(store.list().unwrap().len(), 4);
    // Keeping "zero" still keeps the newest: a run always has something to restart from.
    commit(&store, 80, 0);
    assert_eq!(file_names(&dir), ["chk_0000000080.chk", POINTER_FILE]);
    let pointer = store.pointer().unwrap();
    assert_eq!((pointer.step, pointer.time), (80, 40.0));
    assert_eq!(
        pointer.bytes,
        std::fs::metadata(store.path_for(80)).unwrap().len()
    );

    // Files that are not checkpoints are left alone.
    std::fs::write(dir.join("notes.txt"), b"keep me").unwrap();
    std::fs::write(dir.join("chk_backup.chk"), b"not numbered").unwrap();
    commit(&store, 90, 1);
    assert_eq!(
        file_names(&dir),
        [
            "chk_0000000090.chk",
            "chk_backup.chk",
            POINTER_FILE,
            "notes.txt"
        ]
    );

    // Writing the same step again replaces the file.
    commit(&store, 90, 1);
    assert_eq!(store.list().unwrap().len(), 1);
}

/// A section of 192 MiB goes to disk and comes back through fixed-size pieces.
#[test]
fn a_large_section_is_streamed_both_ways() {
    let dir = scratch("chk_large");
    let path = dir.join("large.chk");
    let piece: Vec<f64> = noise(9, 1 << 20)
        .iter()
        .map(|v| f64::from_bits(*v))
        .collect();
    let pieces = 24u64;
    let count = pieces * piece.len() as u64;
    let megabytes = (count * 8) as f64 / 1048576.0;

    let start = Instant::now();
    let mut writer = CheckpointWriter::create(&path, 1, 0.0, meta()).unwrap();
    let mut section = writer.begin("level0/f", Dtype::F64, count).unwrap();
    for _ in 0..pieces {
        section.write(&piece).unwrap();
    }
    section.finish().unwrap();
    let info = writer.finish().unwrap();
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "write: {megabytes:.0} MiB in {seconds:.3} s = {:.0} MiB/s (checksum, write, flush to disk, rename)",
        megabytes / seconds
    );
    // The header region, then the one section.
    assert_eq!(info.bytes % 4096, 0);
    assert!(info.bytes > count * 8 && info.bytes < count * 8 + 128 * 1024);

    let start = Instant::now();
    let mut reader = CheckpointReader::open(&path).unwrap();
    let mut stream = reader.stream("level0/f").unwrap();
    let mut buffer = vec![0.0f64; piece.len()];
    for _ in 0..pieces {
        stream.read(&mut buffer).unwrap();
        assert!(
            buffer[0].to_bits() == piece[0].to_bits()
                && buffer[4095].to_bits() == piece[4095].to_bits()
        );
    }
    stream.finish().unwrap();
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "read : {megabytes:.0} MiB in {seconds:.3} s = {:.0} MiB/s (read, checksum)",
        megabytes / seconds
    );
    assert_eq!(bits(&buffer), bits(&piece));
    drop(reader);
    std::fs::remove_file(&path).unwrap();
}

/// A section of open length takes what an encoder writes into it through `io::Write`,
/// and a decoder reads it back through `io::Read`; the end is checked like any section.
#[test]
fn a_section_of_open_length_takes_a_stream() {
    use std::io::{Read, Write};
    let dir = scratch("chk_stream");
    let path = dir.join("stream.chk");
    let data: Vec<u8> = noise(11, 40_000).iter().map(|v| (*v >> 13) as u8).collect();
    let mut writer = CheckpointWriter::create(&path, 3, 0.5, meta()).unwrap();
    writer.write("before", &[1u32, 2, 3]).unwrap();
    {
        let mut section = writer.begin_stream("packed", Dtype::U8).unwrap();
        assert_eq!(section.remaining(), u64::MAX);
        for piece in data.chunks(7_777) {
            section.write_all(piece).unwrap();
        }
        assert_eq!(section.written(), data.len() as u64);
        section.finish().unwrap();
    }
    // An open section of 8-byte elements, written in pieces that split elements.
    let words: Vec<u64> = noise(12, 999);
    {
        let mut section = writer.begin_stream("words", Dtype::U64).unwrap();
        let bytes: &[u8] = bytemuck::cast_slice(&words);
        for piece in bytes.chunks(13) {
            section.write_all(piece).unwrap();
        }
        section.finish().unwrap();
    }
    writer.write("after", &[4.5f64]).unwrap();
    writer.finish().unwrap();

    let mut reader = CheckpointReader::open(&path).unwrap();
    let info = reader.section("packed").unwrap().clone();
    assert_eq!(
        (info.dtype, info.count, info.bytes),
        (Dtype::U8, 40_000, 40_000)
    );
    assert_eq!(reader.section("words").unwrap().count, 999);
    let mut back = Vec::new();
    reader
        .stream("packed")
        .unwrap()
        .read_to_end(&mut back)
        .unwrap();
    assert_eq!(back, data);
    assert_eq!(reader.read_vec::<u64>("words").unwrap(), words);
    assert_eq!(reader.read_vec::<u32>("before").unwrap(), vec![1, 2, 3]);
    assert_eq!(reader.read_vec::<f64>("after").unwrap(), vec![4.5]);
    reader.verify().unwrap();
    drop(reader);

    // A damaged byte shows at the end of the stream.
    let offset = CheckpointReader::open(&path)
        .unwrap()
        .section("packed")
        .unwrap()
        .offset;
    flip(&path, offset + 20_000);
    let mut reader = CheckpointReader::open(&path).unwrap();
    let err = reader
        .stream("packed")
        .unwrap()
        .read_to_end(&mut Vec::new())
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("checksum mismatch"), "{err}");
    drop(reader);

    // A stream that ends inside an element cannot be finished, and the file cannot either.
    let path = dir.join("partial.chk");
    let mut writer = CheckpointWriter::create(&path, 3, 0.5, meta()).unwrap();
    let mut section = writer.begin_stream("words", Dtype::U64).unwrap();
    section.write_all(&[0u8; 12]).unwrap();
    assert!(matches!(
        section.finish(),
        Err(CheckpointError::PartialElement {
            written: 12,
            size: 8,
            ..
        })
    ));
    assert!(writer.finish().is_err());
    assert!(!path.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_reader_does_not_block_the_next_checkpoint() {
    // On Windows a file that is open cannot be replaced or deleted by default; the
    // store must cope with a checkpoint that a reader still has open.
    let dir = scratch("chk_open_reader");
    let store = CheckpointStore::new(&dir);
    commit(&store, 1, 1);
    let reader = CheckpointReader::open(&store.path_for(1)).unwrap();
    commit(&store, 2, 1);
    assert_eq!(store.latest().unwrap().unwrap().step, 2);
    drop(reader);
    commit(&store, 3, 1);
    let steps: Vec<u64> = store
        .list()
        .unwrap()
        .iter()
        .map(|(step, _)| *step)
        .collect();
    println!("checkpoints left after a reader held step 1 open: {steps:?}");
    assert!(steps.contains(&3) && !steps.contains(&2));
}

/// Steps of the valid checkpoints, the one written last first.
fn newest_first(store: &CheckpointStore) -> Vec<u64> {
    store.valid().unwrap().iter().map(|c| c.step).collect()
}

/// A run that starts again from an earlier step, in a directory that still holds the
/// later steps of an earlier run, keeps its own checkpoints: "newest" is the file
/// written last, not the one with the highest step.
#[test]
fn a_run_that_starts_over_keeps_its_own_checkpoints() {
    // The earlier run got to step 2000 with checkpoint.keep = 2.
    let dir = scratch("chk_start_over");
    let earlier = CheckpointStore::new(&dir);
    for step in [500, 1000, 1500, 2000] {
        commit(&earlier, step, 2);
    }
    assert_eq!(
        file_names(&dir),
        ["chk_0000001500.chk", "chk_0000002000.chk", POINTER_FILE]
    );

    // keep = 1: the first checkpoint of the new run, at step 100, is the only one left.
    let again = CheckpointStore::new(&dir);
    commit(&again, 100, 1);
    assert_eq!(file_names(&dir), ["chk_0000000100.chk", POINTER_FILE]);
    assert_eq!(again.latest().unwrap().unwrap().step, 100);
    assert_eq!(again.pointer().unwrap().step, 100);
    let mut reader = CheckpointReader::open(&again.path_for(100)).unwrap();
    assert_eq!(reader.read_vec::<u64>("f").unwrap(), noise(100, 2000));
    drop(reader);

    // keep = 2: the newest file of the earlier run stays until the new run has two.
    let dir = scratch("chk_start_over_keep2");
    let earlier = CheckpointStore::new(&dir);
    for step in [500, 1000, 1500, 2000] {
        commit(&earlier, step, 2);
    }
    let again = CheckpointStore::new(&dir);
    commit(&again, 100, 2);
    assert_eq!(
        file_names(&dir),
        ["chk_0000000100.chk", "chk_0000002000.chk", POINTER_FILE]
    );
    // A restart now continues from step 100, although step 2000 is on disk.
    assert_eq!(again.latest().unwrap().unwrap().step, 100);
    assert_eq!(newest_first(&again), [100, 2000]);
    // The list by name is by step and says nothing about age.
    let by_step: Vec<u64> = again.list().unwrap().iter().map(|(s, _)| *s).collect();
    assert_eq!(by_step, [100, 2000]);
    commit(&again, 200, 2);
    assert_eq!(
        file_names(&dir),
        ["chk_0000000100.chk", "chk_0000000200.chk", POINTER_FILE]
    );
    assert_eq!(newest_first(&again), [200, 100]);

    // The numbers go on across stores and processes: 4 from the earlier run, then 2.
    let sequences: Vec<u64> = [100, 200]
        .iter()
        .map(|step| {
            CheckpointReader::open(&again.path_for(*step))
                .unwrap()
                .sequence()
        })
        .collect();
    println!("sequence numbers of steps 100 and 200 after four earlier files: {sequences:?}");
    assert_eq!(sequences, [5, 6]);
    assert_eq!(again.pointer().unwrap().sequence, 6);
}

/// A step that the earlier run also stored is written again; the new file takes the
/// place of the old one and is the newest.
#[test]
fn a_step_written_again_replaces_the_earlier_file_and_is_the_newest() {
    let dir = scratch("chk_same_step");
    let store = CheckpointStore::new(&dir);
    for step in [100, 200, 300] {
        commit(&store, step, 3);
    }
    let before = CheckpointReader::open(&store.path_for(200))
        .unwrap()
        .sequence();
    // The run starts over and reaches step 200 again, with other data.
    let mut writer = store.begin(200, 1.0, meta()).unwrap();
    writer.write("f", &noise(7, 2000)).unwrap();
    store.commit(writer, 3).unwrap();
    assert_eq!(newest_first(&store), [200, 300, 100]);
    let mut reader = CheckpointReader::open(&store.path_for(200)).unwrap();
    println!(
        "step 200: sequence {before} before, {} after it was written again",
        reader.sequence()
    );
    assert_eq!((before, reader.sequence()), (2, 4));
    assert_eq!(reader.read_vec::<u64>("f").unwrap(), noise(7, 2000));
    drop(reader);
    // Rotation removes the oldest writes: steps 100 and 300.
    commit(&store, 250, 2);
    assert_eq!(newest_first(&store), [250, 200]);
}

/// Files without a sequence number, and files whose container is damaged.
#[test]
fn unnumbered_files_are_the_oldest_and_damaged_files_are_left_alone() {
    let dir = scratch("chk_unnumbered");
    let store = CheckpointStore::new(&dir);
    // Written without a store: sequence 0, as in files from before the number existed.
    for step in [900, 800] {
        let mut writer =
            CheckpointWriter::create(&store.path_for(step), step, 0.0, meta()).unwrap();
        writer.write("f", &noise(step, 100)).unwrap();
        writer.finish().unwrap();
    }
    assert_eq!(
        CheckpointReader::open(&store.path_for(900))
            .unwrap()
            .sequence(),
        0
    );
    // Among themselves they go by step, as the rotation always did.
    assert_eq!(newest_first(&store), [900, 800]);
    assert_eq!(store.latest().unwrap().unwrap().step, 900);

    // A numbered file is newer than both, whatever its step.
    commit(&store, 10, 3);
    assert_eq!(newest_first(&store), [10, 900, 800]);
    commit(&store, 20, 2);
    assert_eq!(newest_first(&store), [20, 10]);
    assert_eq!(
        file_names(&dir),
        ["chk_0000000010.chk", "chk_0000000020.chk", POINTER_FILE]
    );

    // The newest file is cut in half on disk. It is not continued from, it does not
    // count as one of the files kept, and the rotation does not delete it.
    let damaged = store.path_for(20);
    let bytes = std::fs::read(&damaged).unwrap();
    std::fs::write(&damaged, &bytes[..bytes.len() / 2]).unwrap();
    assert_eq!(store.latest().unwrap().unwrap().step, 10);
    commit(&store, 30, 2);
    assert_eq!(newest_first(&store), [30, 10]);
    assert_eq!(
        file_names(&dir),
        [
            "chk_0000000010.chk",
            "chk_0000000020.chk",
            "chk_0000000030.chk",
            POINTER_FILE
        ]
    );
    // The number of the damaged file is not given out again: the pointer file had it.
    let sequence = CheckpointReader::open(&store.path_for(30))
        .unwrap()
        .sequence();
    println!("sequence of the file written after the damaged one (which had 2): {sequence}");
    assert_eq!(sequence, 3);
    // Writing its step again repairs the file.
    commit(&store, 20, 2);
    assert_eq!(newest_first(&store), [20, 30]);
    assert_eq!(
        file_names(&dir),
        ["chk_0000000020.chk", "chk_0000000030.chk", POINTER_FILE]
    );
}
