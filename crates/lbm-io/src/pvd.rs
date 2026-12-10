//! The `.pvd` file: ParaView's index of a time series of `.vtu` files.
//!
//! The index is kept in memory and the whole file is rewritten, through a temporary
//! name, each time a step is added. ParaView therefore always finds a complete file.

use std::path::{Path, PathBuf};

use crate::atomic::write_atomic;
use crate::vtk::VtkError;

/// One time step of the series.
#[derive(Debug, Clone, PartialEq)]
pub struct PvdEntry {
    /// Simulated time of the step.
    pub time: f64,
    /// Data file, relative to the directory of the `.pvd` file, with `/` separators.
    pub file: String,
}

/// A `.pvd` time-series index.
#[derive(Debug, Clone, PartialEq)]
pub struct PvdIndex {
    path: PathBuf,
    entries: Vec<PvdEntry>,
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn xml_unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Value of attribute `name` in an XML start tag.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let pattern = format!("{name}=\"");
    let mut search = 0;
    while let Some(found) = tag[search..].find(&pattern) {
        let at = search + found;
        // The match must be a whole attribute name, not the tail of a longer one.
        let boundary = at == 0 || tag.as_bytes()[at - 1].is_ascii_whitespace();
        let start = at + pattern.len();
        if boundary {
            let len = tag[start..].find('"')?;
            return Some(&tag[start..start + len]);
        }
        search = start;
    }
    None
}

impl PvdIndex {
    /// An empty index for `path`. Nothing is written until the first [`PvdIndex::add`];
    /// an existing file is then replaced.
    pub fn create(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            entries: Vec::new(),
        }
    }

    /// Continues the series in `path`: its entries are read so that new steps are added
    /// to them. A missing file gives an empty index.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, VtkError> {
        let path = path.into();
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(source) => {
                return Err(VtkError::Io {
                    path: path.display().to_string(),
                    source,
                });
            }
        };
        let mut entries = Vec::new();
        for tag in text.split('<').filter(|t| t.starts_with("DataSet")) {
            let time = attribute(tag, "timestep").and_then(|t| t.trim().parse::<f64>().ok());
            let file = attribute(tag, "file");
            if let (Some(time), Some(file)) = (time, file) {
                entries.push(PvdEntry {
                    time,
                    file: xml_unescape(file),
                });
            }
        }
        entries.sort_by(|a, b| a.time.total_cmp(&b.time));
        Ok(Self { path, entries })
    }

    /// Path of the `.pvd` file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The steps of the series in order of time.
    pub fn entries(&self) -> &[PvdEntry] {
        &self.entries
    }

    /// `file` as it must be written in the index: relative to the directory of the
    /// `.pvd` file when it lies below it, with `/` separators.
    pub fn relative(&self, file: &Path) -> String {
        let base = self.path.parent().unwrap_or(Path::new(""));
        let relative = file.strip_prefix(base).unwrap_or(file);
        relative.to_string_lossy().replace('\\', "/")
    }

    /// Removes the steps later than `time`. A run continued from a checkpoint calls this
    /// with the checkpoint's time, so steps written after that checkpoint by the earlier
    /// run do not appear twice.
    pub fn truncate_after(&mut self, time: f64) {
        self.entries.retain(|e| e.time <= time);
    }

    /// Adds a step and rewrites the file. An entry with the same time or the same file
    /// is replaced.
    pub fn add(&mut self, time: f64, file: &str) -> Result<(), VtkError> {
        self.entries.retain(|e| e.time != time && e.file != file);
        let at = self.entries.partition_point(|e| e.time < time);
        self.entries.insert(
            at,
            PvdEntry {
                time,
                file: file.to_string(),
            },
        );
        self.write()
    }

    /// The index as the text of a `.pvd` file.
    pub fn to_xml(&self) -> String {
        let mut text = String::from(
            "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n  <Collection>\n",
        );
        for entry in &self.entries {
            text.push_str(&format!(
                "    <DataSet timestep=\"{:?}\" group=\"\" part=\"0\" file=\"{}\"/>\n",
                entry.time,
                xml_escape(&entry.file)
            ));
        }
        text.push_str("  </Collection>\n</VTKFile>\n");
        text
    }

    /// Writes the file through a temporary name.
    pub fn write(&self) -> Result<(), VtkError> {
        write_atomic(&self.path, self.to_xml().as_bytes(), false).map_err(|source| VtkError::Io {
            path: self.path.display().to_string(),
            source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_are_found_by_whole_name() {
        let tag = "DataSet timestep=\"0.5\" group=\"\" part=\"0\" file=\"a &amp; b.vtu\"/>";
        assert_eq!(attribute(tag, "timestep"), Some("0.5"));
        assert_eq!(attribute(tag, "group"), Some(""));
        assert_eq!(attribute(tag, "file"), Some("a &amp; b.vtu"));
        assert_eq!(attribute(tag, "step"), None);
        assert_eq!(attribute(tag, "missing"), None);
    }

    #[test]
    fn xml_text_lists_entries_in_time_order() {
        let mut index = PvdIndex::create("unused.pvd");
        index.entries = vec![
            PvdEntry {
                time: 0.0,
                file: "vtk/a_0.vtu".into(),
            },
            PvdEntry {
                time: 1.5e-7,
                file: "vtk/a_1.vtu".into(),
            },
        ];
        let xml = index.to_xml();
        assert!(
            xml.contains("<DataSet timestep=\"0.0\" group=\"\" part=\"0\" file=\"vtk/a_0.vtu\"/>")
        );
        assert!(xml.contains("timestep=\"1.5e-7\""));
        assert!(xml.starts_with("<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\""));
        assert!(xml.ends_with("</VTKFile>\n"));
    }

    #[test]
    fn relative_paths_use_forward_slashes() {
        let index = PvdIndex::create(Path::new("runs").join("case").join("case.pvd"));
        let vtu = Path::new("runs")
            .join("case")
            .join("vtk")
            .join("case_00000010.vtu");
        assert_eq!(index.relative(&vtu), "vtk/case_00000010.vtu");
    }
}
