//! Replace-by-rename file writing.
//!
//! A file written through this module appears under its final name only once it is
//! complete. A reader never sees a half-written file, and a crash while writing leaves
//! the previous file untouched (the leftover has the name `<file>.tmp`).

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Temporary sibling used while `path` is being written: the same name plus `.tmp`.
pub fn temp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Renames `from` onto `to`, replacing an existing file.
///
/// Windows refuses the rename with "access denied" while another process (an image
/// viewer, a virus scanner) holds the destination open, so that error is retried for
/// about half a second before it is returned.
pub fn rename_replace(from: &Path, to: &Path) -> io::Result<()> {
    const ATTEMPTS: u32 = 20;
    let mut attempt = 1;
    loop {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && attempt < ATTEMPTS => {
                attempt += 1;
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(e),
        }
    }
}

/// A file that takes its final name only when [`AtomicFile::commit`] succeeds.
///
/// Dropping it without committing removes the temporary file.
#[derive(Debug)]
pub struct AtomicFile {
    file: Option<File>,
    tmp: PathBuf,
    dst: PathBuf,
}

impl AtomicFile {
    /// Creates the temporary file next to `dst`, replacing a stale one, and the parent
    /// directory if it does not exist yet.
    pub fn create(dst: &Path) -> io::Result<Self> {
        if let Some(parent) = dst.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp = temp_path(dst);
        let file = File::create(&tmp)?;
        Ok(Self {
            file: Some(file),
            tmp,
            dst: dst.to_path_buf(),
        })
    }

    /// The open temporary file.
    pub fn file(&mut self) -> &mut File {
        self.file
            .as_mut()
            .expect("the file is open until commit or abandon consumes self")
    }

    /// Final path of the file.
    pub fn path(&self) -> &Path {
        &self.dst
    }

    /// Path the data is written to before the rename.
    pub fn temp(&self) -> &Path {
        &self.tmp
    }

    /// Closes the file and renames it into place. With `sync` the data is flushed to the
    /// device first, so the renamed file survives a power failure.
    pub fn commit(mut self, sync: bool) -> io::Result<()> {
        let file = self
            .file
            .take()
            .expect("the file is open until commit or abandon consumes self");
        let synced = if sync { file.sync_all() } else { Ok(()) };
        drop(file);
        let result = synced.and_then(|()| rename_replace(&self.tmp, &self.dst));
        if result.is_err() {
            let _ = fs::remove_file(&self.tmp);
        }
        result
    }

    /// Closes the file and leaves it under its temporary name, which is the state a
    /// crash before the rename leaves behind. Used by tests.
    pub fn abandon(mut self) {
        self.file = None;
    }
}

impl Drop for AtomicFile {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

/// Writes `bytes` to `path` through a temporary file and a rename.
pub fn write_atomic(path: &Path, bytes: &[u8], sync: bool) -> io::Result<()> {
    let mut file = AtomicFile::create(path)?;
    file.file().write_all(bytes)?;
    file.commit(sync)
}
