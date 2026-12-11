//! The configuration watcher: when it reads the file, and what it does with a file
//! that cannot be used.

mod common;

use std::path::Path;
use std::time::Duration;

use common::{config_text, modified, rewrite, rewrite_keeping_the_stamp, scratch, set_modified};
use lbm_ctl::{ConfigWatcher, WatchEvent};
use lbm_io::config::Config;

/// Opens a watcher on a new file without the settle delay, and without a second read
/// to confirm a version that was read right after it was written.
fn open(dir: &Path, extra: &str) -> (ConfigWatcher, Config, std::path::PathBuf) {
    let path = dir.join("case.toml");
    std::fs::write(&path, config_text(dir, "", extra)).unwrap();
    let (watcher, config) = ConfigWatcher::open(&path).unwrap();
    let watcher = watcher
        .with_settle(Duration::ZERO)
        .with_stamp_resolution(Duration::ZERO);
    (watcher, config, path)
}

/// Writes `text` to `path` and opens a watcher on it at once, without the settle delay:
/// the version it read is younger than `resolution`, so it is to be read once more.
/// Starts over if the machine was held up for longer than that between the two.
fn open_fresh(path: &Path, text: &str, resolution: Duration) -> (ConfigWatcher, Config) {
    for _ in 0..5 {
        std::fs::write(path, text).unwrap();
        let (watcher, config) = ConfigWatcher::open(path).unwrap();
        let watcher = watcher
            .with_settle(Duration::ZERO)
            .with_stamp_resolution(resolution);
        if watcher.retry_at().is_some() {
            return (watcher, config);
        }
    }
    panic!("a file opened right after it was written is not to be read a second time");
}

/// Polls and unwraps a change.
fn changed(watcher: &mut ConfigWatcher, effective: &Config) -> (Config, lbm_io::RuntimeDiff) {
    match watcher.poll(effective) {
        WatchEvent::Changed { config, diff } => (*config, diff),
        other => panic!("expected a change, got {other:?}"),
    }
}

/// Polls and unwraps a rejection.
fn rejected(watcher: &mut ConfigWatcher, effective: &Config) -> String {
    match watcher.poll(effective) {
        WatchEvent::Rejected { error } => error,
        other => panic!("expected a rejection, got {other:?}"),
    }
}

#[test]
fn a_file_that_does_not_change_is_never_read() {
    let dir = scratch("watch_unchanged");
    let (mut watcher, config, _) = open(&dir, "");
    let start = std::time::Instant::now();
    for _ in 0..1000 {
        assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    }
    let per_poll = start.elapsed().as_secs_f64() / 1000.0;
    println!(
        "1000 polls of an unchanged file: {} checks, {} reads, {:.1} us per poll",
        watcher.checks(),
        watcher.reads(),
        per_poll * 1.0e6
    );
    assert_eq!(watcher.checks(), 1000);
    assert_eq!(watcher.reads(), 0);
    assert_eq!(watcher.retry_at(), None);
}

/// Changes the modification time of `path` and nothing else.
fn touch(path: &Path) {
    std::thread::sleep(Duration::from_millis(30));
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(std::time::SystemTime::now()).unwrap();
}

#[test]
fn a_new_time_on_the_same_content_is_read_but_not_parsed() {
    let dir = scratch("watch_checksum");
    let (mut watcher, config, path) = open(&dir, "[collision]\nsigma = 0.98\n");
    let text = std::fs::read_to_string(&path).unwrap();
    let counters =
        |watcher: &ConfigWatcher| (watcher.reads(), watcher.parses(), watcher.unchanged_saves());

    // Saved as it is, and touched: the stamp is new, the content is not.
    rewrite(&path, &text);
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    touch(&path);
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    assert_eq!(counters(&watcher), (2, 0, 2), "(reads, parses, skipped)");
    // The new stamp counts as examined: the file is not read again.
    for _ in 0..10 {
        assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    }
    assert_eq!(counters(&watcher), (2, 0, 2));

    // One byte of the content changed, at the same length: parsed.
    let edited = text.replace("sigma = 0.98", "sigma = 0.97");
    assert_eq!(edited.len(), text.len());
    rewrite(&path, &edited);
    let (effective, diff) = changed(&mut watcher, &config);
    assert_eq!(effective.collision.sigma, 0.97);
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(counters(&watcher), (3, 1, 2));

    // Back to the first content: that is a change again, not "what was examined last".
    rewrite(&path, &text);
    let (effective, _) = changed(&mut watcher, &effective);
    assert_eq!(effective.collision.sigma, 0.98);
    assert_eq!(counters(&watcher), (4, 2, 2));

    // A version that is rejected is examined too: saving it again is not reported again.
    let broken = text.replace("sigma = 0.98", "sigma = 7.25");
    rewrite(&path, &broken);
    let error = rejected(&mut watcher, &effective);
    assert!(error.contains("collision.sigma"), "{error}");
    rewrite(&path, &broken);
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    touch(&path);
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    assert_eq!(counters(&watcher), (7, 3, 4));
    println!(
        "7 saves: {} reads, {} parses, {} skipped because the content was that of the version examined last",
        watcher.reads(),
        watcher.parses(),
        watcher.unchanged_saves()
    );

    // A watcher that was handed its configuration has examined no content yet: its
    // first poll parses the file even if it holds what the run started with.
    let mut handed =
        ConfigWatcher::with_config(&path, effective.clone()).with_settle(Duration::ZERO);
    rewrite(&path, &text);
    let (same, diff) = changed(&mut handed, &effective);
    assert!(diff.is_empty());
    assert_eq!(same, effective);
    assert_eq!(counters(&handed), (1, 1, 0));
}

#[test]
fn a_poll_without_a_verdict_says_when_to_look_again() {
    let dir = scratch("watch_retry");
    let path = dir.join("case.toml");
    let text = config_text(&dir, "", "[collision]\nsigma = 0.98\n");
    std::fs::write(&path, &text).unwrap();
    let settle = Duration::from_millis(300);
    let (watcher, config) = ConfigWatcher::open(&path).unwrap();
    // The second read of a version that was read right after it was written is pending
    // too; it has its own test below.
    let mut watcher = watcher
        .with_settle(settle)
        .with_stamp_resolution(Duration::ZERO);
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    assert_eq!(
        watcher.retry_at(),
        None,
        "nothing is pending on an unchanged file"
    );

    // An edit that is too fresh: look again when the settle time is over.
    rewrite(&path, &text.replace("sigma = 0.98", "sigma = 0.9"));
    let before = std::time::Instant::now();
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    let retry = watcher.retry_at().expect("a pending edit");
    let wait = retry.saturating_duration_since(before);
    println!(
        "an edit seen right after it was written is to be looked at again {:.0} ms later (settle time {} ms)",
        wait.as_secs_f64() * 1.0e3,
        settle.as_millis()
    );
    assert!(wait <= settle, "{wait:?}");
    assert!(wait >= settle / 2, "{wait:?}");
    // At that time the file is read, and nothing is pending any more.
    std::thread::sleep(retry.saturating_duration_since(std::time::Instant::now()));
    let (effective, _) = changed(&mut watcher, &config);
    assert_eq!(effective.collision.sigma, 0.9);
    assert_eq!(watcher.retry_at(), None);
    assert_eq!(watcher.checks(), 3);

    // A file that has just disappeared: look again when it has been gone for the settle
    // time, report it then, and after that wait for it to come back.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    let retry = watcher.retry_at().expect("a file that may come back");
    std::thread::sleep(retry.saturating_duration_since(std::time::Instant::now()));
    rejected(&mut watcher, &effective);
    assert_eq!(watcher.retry_at(), None);
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    assert_eq!(watcher.retry_at(), None);

    // Bytes that are not text: look again soon, twice, then give up on that version.
    std::fs::write(&path, [0xffu8, 0xfe, 0x00, 0x41, 0x80]).unwrap();
    std::thread::sleep(settle + Duration::from_millis(50));
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    assert!(watcher.retry_at().is_some());
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    assert!(watcher.retry_at().is_some());
    rejected(&mut watcher, &effective);
    assert_eq!(watcher.retry_at(), None);
}

#[test]
fn edits_of_runtime_keys_are_applied_and_edits_of_fixed_keys_reported() {
    let dir = scratch("watch_edit");
    let (mut watcher, config, path) = open(&dir, "[collision]\nsigma = 0.98\n");

    let edited = config_text(
        &dir,
        "",
        "[collision]\nsigma = 0.9\n[storage]\nformat = \"fx64\"\nfrac_bits = 56\n",
    );
    rewrite(&path, &edited);
    let (effective, diff) = changed(&mut watcher, &config);
    for line in diff.log_lines() {
        println!("{line}");
    }
    assert_eq!(effective.collision.sigma, 0.9);
    assert_eq!(
        effective.storage, config.storage,
        "a fixed key changed during the run"
    );
    let applied: Vec<&str> = diff.applied.iter().map(|c| c.key.as_str()).collect();
    let ignored: Vec<&str> = diff.ignored.iter().map(|i| i.change.key.as_str()).collect();
    assert_eq!(applied, ["collision.sigma"]);
    assert_eq!(ignored, ["storage.format", "storage.frac_bits"]);
    assert_eq!(watcher.reads(), 1);

    // The same version is not read again.
    for _ in 0..10 {
        assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    }
    assert_eq!(watcher.reads(), 1);

    // A later edit is compared with the previous version of the file, so the fixed
    // keys that were already reported are not reported again.
    rewrite(&path, &edited.replace("sigma = 0.9", "sigma = 0.95"));
    let (effective, diff) = changed(&mut watcher, &effective);
    assert_eq!(effective.collision.sigma, 0.95);
    assert_eq!(diff.applied.len(), 1);
    assert!(diff.ignored.is_empty(), "{:?}", diff.ignored);

    // Only a comment changed: the file is read, and nothing differs.
    rewrite(
        &path,
        &(edited.replace("sigma = 0.9", "sigma = 0.95") + "# a remark\n"),
    );
    let (same, diff) = changed(&mut watcher, &effective);
    assert!(diff.is_empty());
    assert_eq!(same, effective);
    assert_eq!(watcher.reads(), 3);
}

#[test]
fn a_file_that_cannot_be_used_is_reported_once_and_changes_nothing() {
    let dir = scratch("watch_broken");
    let (mut watcher, config, path) = open(&dir, "[collision]\nsigma = 0.98\n");
    let good = config_text(
        &dir,
        "",
        "[collision]\nsigma = 0.9\n[output.vtk]\ninterval = 25\n",
    );

    // Not TOML.
    rewrite(&path, "[collision\nsigma = ");
    let error = rejected(&mut watcher, &config);
    println!("syntax error   -> {error}");
    assert!(error.contains("line 1"), "{error}");
    let reads = watcher.reads();
    for _ in 0..20 {
        assert_eq!(
            watcher.poll(&config),
            WatchEvent::Unchanged,
            "a rejected version was reported twice"
        );
    }
    assert_eq!(
        watcher.reads(),
        reads,
        "a rejected version was parsed again"
    );

    // Valid TOML with a value that fails validation.
    rewrite(&path, &config_text(&dir, "", "[collision]\nsigma = 7.0\n"));
    let error = rejected(&mut watcher, &config);
    println!("invalid value  -> {error}");
    assert!(error.contains("collision.sigma"), "{error}");

    // An unknown key.
    rewrite(&path, &config_text(&dir, "", "[collision]\nsigmma = 0.9\n"));
    let error = rejected(&mut watcher, &config);
    println!("unknown key    -> {error}");
    assert!(error.contains("collision.sigmma"), "{error}");

    // The beginning of a valid file, as a reader sees it while the file is being
    // written. A prefix is rejected until it holds every required key. A longer one
    // can be valid TOML; it then never touches a fixed key, and the only runtime keys
    // it changes are the two the complete file changes. (Their values can be cut short,
    // "0" for "0.9"; the settle time exists so that a file is not read mid-write.)
    let complete = good.find("dx0 = 0.0625").unwrap() + "dx0 = 0.0625".len();
    let mut cut_rejected = 0;
    let mut cut_accepted = 0;
    // What the run would be using: an accepted version replaces it.
    let mut effective = config.clone();
    for cut in (0..good.len()).step_by(7) {
        rewrite(&path, &good[..cut]);
        match watcher.poll(&effective) {
            WatchEvent::Rejected { .. } => cut_rejected += 1,
            WatchEvent::Changed {
                config: partial,
                diff,
            } => {
                assert!(cut >= complete, "the prefix of {cut} bytes was accepted");
                for change in &diff.applied {
                    assert!(
                        ["collision.sigma", "output.vtk.interval"].contains(&change.key.as_str()),
                        "the prefix of {cut} bytes changed {}",
                        change.key
                    );
                }
                assert_eq!(partial.domain, config.domain);
                assert_eq!(partial.control, config.control);
                effective = *partial;
                cut_accepted += 1;
            }
            WatchEvent::Unchanged => panic!("the prefix of {cut} bytes was not looked at"),
        }
    }
    println!("truncated file -> {cut_rejected} prefixes rejected, {cut_accepted} accepted");
    assert!(cut_rejected >= complete / 7);

    // An empty file, as some editors leave for a moment.
    rewrite(&path, "");
    let error = rejected(&mut watcher, &effective);
    println!("empty file     -> {error}");

    // Bytes that are not text: tried on three polls, then given up.
    std::thread::sleep(Duration::from_millis(30));
    std::fs::write(&path, [0xffu8, 0xfe, 0x00, 0x41, 0x80]).unwrap();
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    let error = rejected(&mut watcher, &effective);
    println!("not text       -> {error}");
    assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);

    // Once the file is whole again, it is compared with the last valid version, as if
    // the broken ones had never been there, and the run has the values of the file.
    rewrite(&path, &good);
    let (effective, diff) = changed(&mut watcher, &effective);
    assert_eq!(effective.collision.sigma, 0.9);
    assert_eq!(effective.output.vtk.interval, 25);
    assert!(diff.ignored.is_empty());
}

#[test]
fn a_file_that_disappears_is_reported_once_and_read_when_it_is_back() {
    let dir = scratch("watch_missing");
    let (mut watcher, config, path) = open(&dir, "");
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let error = rejected(&mut watcher, &config);
    println!("missing file -> {error}");
    assert!(error.contains("case.toml"));
    for _ in 0..5 {
        assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    }
    // Back with the same content: read, found to be what it was, and not parsed.
    std::fs::write(&path, &text).unwrap();
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    assert_eq!(
        (watcher.reads(), watcher.parses(), watcher.unchanged_saves()),
        (1, 0, 1)
    );

    // With a settle time, a file that is gone only for a moment is not reported.
    let mut patient = ConfigWatcher::open(&path)
        .unwrap()
        .0
        .with_settle(Duration::from_millis(300));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(patient.poll(&config), WatchEvent::Unchanged);
    std::fs::write(
        &path,
        text.replace("viscosity = 1.0e-3", "viscosity = 2.0e-3"),
    )
    .unwrap();
    // Too fresh to be read...
    assert_eq!(patient.poll(&config), WatchEvent::Unchanged);
    assert_eq!(patient.reads(), 0);
    // ...and read once it has been left alone for the settle time.
    std::thread::sleep(Duration::from_millis(400));
    let (effective, diff) = changed(&mut patient, &config);
    assert_eq!(effective.fluid.viscosity, 2.0e-3);
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(patient.reads(), 1);
}

#[test]
fn a_file_that_was_gone_for_a_moment_is_read_whatever_its_time_and_size() {
    let dir = scratch("watch_back_same_stamp");
    let path = dir.join("case.toml");
    let text = config_text(&dir, "", "");
    std::fs::write(&path, &text).unwrap();
    // An old file, so that neither the settle time nor the second read is in the way.
    let long_ago = std::time::SystemTime::now() - Duration::from_secs(10);
    set_modified(&path, long_ago);
    let (watcher, config) = ConfigWatcher::open(&path).unwrap();
    let mut watcher = watcher.with_settle(Duration::from_millis(300));
    assert_eq!(watcher.retry_at(), None);

    // Deleted and written again with another content of the same length and the same
    // modification time, as happens within one tick of the file system's clock. The
    // watcher saw the file missing in between, too briefly to report it.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    let edited = text.replace("viscosity = 1.0e-3", "viscosity = 2.0e-3");
    assert_eq!(edited.len(), text.len());
    std::fs::write(&path, &edited).unwrap();
    set_modified(&path, long_ago);

    let (effective, diff) = changed(&mut watcher, &config);
    assert_eq!(effective.fluid.viscosity, 2.0e-3);
    assert_eq!(diff.applied.len(), 1);
    assert_eq!((watcher.reads(), watcher.confirmations()), (1, 0));
}

#[test]
fn an_edit_that_keeps_the_time_and_the_size_is_found_by_the_second_read() {
    let dir = scratch("watch_same_stamp");
    let path = dir.join("case.toml");
    let text = config_text(&dir, "", "");
    let resolution = Duration::from_millis(500);
    // The file is read right after it is written, within the resolution of its
    // modification time: it is to be read once more, when that time is one resolution
    // old, however long opening it took.
    let (mut watcher, config) = open_fresh(&path, &text, resolution);
    let confirm = watcher.retry_at().expect("a version to confirm");
    let (now, clock) = (std::time::Instant::now(), std::time::SystemTime::now());
    let announced = clock + confirm.saturating_duration_since(now);
    let due = modified(&path) + resolution;
    let off = match announced.duration_since(due) {
        Ok(late) => late,
        Err(early) => early.duration(),
    };
    println!(
        "the second read of a file opened right after it was written is announced {:.2} ms \
         from the time its modification time is {} ms old",
        off.as_secs_f64() * 1.0e3,
        resolution.as_millis()
    );
    assert!(off <= Duration::from_millis(50), "{off:?}");

    // An edit that changes neither the modification time nor the size.
    rewrite_keeping_the_stamp(
        &path,
        text.replace("viscosity = 1.0e-3", "viscosity = 2.0e-3"),
    );
    // Nothing shows it...
    for _ in 0..5 {
        assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    }
    assert_eq!(watcher.reads(), 0);
    assert_eq!(watcher.retry_at(), Some(confirm));
    // ...until the second read, which is the last of this version.
    std::thread::sleep(confirm.saturating_duration_since(std::time::Instant::now()));
    let (effective, diff) = changed(&mut watcher, &config);
    assert_eq!(effective.fluid.viscosity, 2.0e-3);
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(watcher.retry_at(), None);
    for _ in 0..5 {
        assert_eq!(watcher.poll(&effective), WatchEvent::Unchanged);
    }
    assert_eq!(
        (
            watcher.reads(),
            watcher.parses(),
            watcher.unchanged_saves(),
            watcher.confirmations()
        ),
        (1, 1, 0, 1),
        "(reads, parses, unchanged saves, confirmations)"
    );
}

#[test]
fn only_a_version_that_was_fresh_when_it_was_read_is_read_a_second_time() {
    let dir = scratch("watch_confirm");
    let path = dir.join("case.toml");
    let (mut watcher, config) = open_fresh(
        &path,
        &config_text(&dir, "", ""),
        Duration::from_millis(300),
    );
    let counters = |watcher: &ConfigWatcher| {
        (
            watcher.reads(),
            watcher.parses(),
            watcher.unchanged_saves(),
            watcher.confirmations(),
        )
    };

    // Fresh and not edited: the second read finds what the first found. Nothing is
    // parsed or reported, and it does not count as a save without changes.
    let confirm = watcher.retry_at().expect("a version to confirm");
    std::thread::sleep(confirm.saturating_duration_since(std::time::Instant::now()));
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    assert_eq!(counters(&watcher), (1, 0, 0, 1));
    assert_eq!(watcher.retry_at(), None);
    std::thread::sleep(Duration::from_millis(350));
    for _ in 0..5 {
        assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    }
    assert_eq!(
        counters(&watcher),
        (1, 0, 0, 1),
        "a version is confirmed once"
    );

    // A touch: a new time on the same content, read after the settle time (none here)
    // and so within the resolution again.
    set_modified(&path, std::time::SystemTime::now());
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    assert_eq!(counters(&watcher), (2, 0, 1, 1));
    assert!(watcher.retry_at().is_some());

    // A modification time older than the resolution when the file is read: the time and
    // the size tell this version from any later one, also with the default resolution.
    set_modified(
        &path,
        std::time::SystemTime::now() - Duration::from_secs(10),
    );
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    assert_eq!(counters(&watcher), (3, 0, 2, 1));
    assert_eq!(watcher.retry_at(), None);
    let (old, _) = ConfigWatcher::open(&path).unwrap();
    assert_eq!(old.retry_at(), None);
}

#[test]
fn a_second_read_that_fails_is_tried_again_after_a_pause() {
    let dir = scratch("watch_confirm_unreadable");
    let path = dir.join("case.toml");
    let text = config_text(&dir, "", "");
    let (mut watcher, config) = open_fresh(&path, &text, Duration::from_millis(300));
    // The same time and size, but bytes that are not text: the second read fails.
    let mut bytes = text.into_bytes();
    bytes[0] = 0xff;
    rewrite_keeping_the_stamp(&path, &bytes);
    let confirm = watcher.retry_at().expect("a version to confirm");
    std::thread::sleep(confirm.saturating_duration_since(std::time::Instant::now()));

    // Two attempts end without a verdict. Each asks for the next one a moment later,
    // not at the time the second read was due, which is past.
    for attempt in 1..=2 {
        let before = std::time::Instant::now();
        assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
        let retry = watcher.retry_at().expect("another attempt");
        let pause = retry.saturating_duration_since(before);
        println!(
            "attempt {attempt} of the second read failed: the next is {:.1} ms later",
            pause.as_secs_f64() * 1.0e3
        );
        assert!(pause >= Duration::from_millis(10), "{pause:?}");
        std::thread::sleep(retry.saturating_duration_since(std::time::Instant::now()));
    }
    // The third gives that version up, and nothing is pending any more.
    let error = rejected(&mut watcher, &config);
    assert!(error.contains("cannot read"), "{error}");
    assert_eq!(watcher.retry_at(), None);
    assert_eq!(watcher.poll(&config), WatchEvent::Unchanged);
    assert_eq!((watcher.reads(), watcher.confirmations()), (3, 0));
}

#[test]
fn values_set_over_the_control_connection_survive_an_edit_of_the_file() {
    let dir = scratch("watch_three_way");
    let (mut watcher, file, path) = open(&dir, "[collision]\nsigma = 0.98\n");
    // What a `set` command does to the configuration in effect.
    let (effective, _) = file
        .set_json("collision.sigma", &serde_json::json!(0.9))
        .unwrap();
    let (effective, _) = effective
        .set_json("checkpoint.interval", &serde_json::json!(500))
        .unwrap();

    rewrite(
        &path,
        &config_text(
            &dir,
            "",
            "[collision]\nsigma = 0.98\n[output.vtk]\ninterval = 10\n",
        ),
    );
    let (effective, diff) = changed(&mut watcher, &effective);
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(effective.output.vtk.interval, 10);
    assert_eq!(
        effective.collision.sigma, 0.9,
        "the value set over TCP was undone"
    );
    assert_eq!(effective.checkpoint.interval, 500);
    assert_eq!(watcher.file_config().collision.sigma, 0.98);

    // An edit of the same key in the file takes over.
    rewrite(
        &path,
        &config_text(
            &dir,
            "",
            "[collision]\nsigma = 0.97\n[output.vtk]\ninterval = 10\n",
        ),
    );
    let (effective, _) = changed(&mut watcher, &effective);
    assert_eq!(effective.collision.sigma, 0.97);
    assert_eq!(effective.checkpoint.interval, 500);
}

#[test]
fn windows_line_ends_and_a_byte_order_mark_are_accepted() {
    let dir = scratch("watch_bom");
    let (mut watcher, config, path) = open(&dir, "");
    let text = config_text(&dir, "", "[collision]\nsigma = 0.91\n").replace('\n', "\r\n");
    rewrite(&path, &format!("\u{feff}{text}"));
    let (effective, diff) = changed(&mut watcher, &config);
    assert_eq!(effective.collision.sigma, 0.91);
    assert_eq!(diff.applied.len(), 1);
}

#[test]
fn a_watcher_started_with_a_configuration_compares_the_file_on_its_first_poll() {
    let dir = scratch("watch_with_config");
    let path = dir.join("case.toml");
    std::fs::write(&path, config_text(&dir, "", "")).unwrap();
    let started_with = Config::load(&path).unwrap();
    // The file is edited between the start of the run and the first poll.
    rewrite(&path, &config_text(&dir, "", "[run]\nmax_steps = 40\n"));
    let mut watcher =
        ConfigWatcher::with_config(&path, started_with.clone()).with_settle(Duration::ZERO);
    let (effective, diff) = changed(&mut watcher, &started_with);
    assert_eq!(effective.run.max_steps, Some(40));
    assert_eq!(diff.applied[0].key, "run.max_steps");

    // Starting on a file that does not exist is an error, not a panic.
    let error = ConfigWatcher::open(&dir.join("absent.toml")).unwrap_err();
    println!("absent at start -> {error}");
    assert!(error.to_string().contains("absent.toml"));
}
