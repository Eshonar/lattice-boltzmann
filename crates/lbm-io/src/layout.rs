//! Where each kind of file goes inside the output directory of a run.
//!
//! ```text
//! <output_dir>/
//!   <case>.pvd                     time series for ParaView
//!   vtk/<case>_<step>.vtu          one file per VTK output step
//!   <case>_wall.pvd                time series of the wall surface
//!   vtk/<case>_wall_<step>.vtp     one file per surface output step
//!   slices/<slice>_<step>.png      PNG slices
//!   slices/<slice>_latest.png      the most recent image of each slice
//!   slice_data/<name>_<step>.vti   the values of a cross-section, one file per output step
//!   checkpoints/chk_<step>.chk     restart files
//!   checkpoints/latest.json        names the newest checkpoint
//!   control.json                   port and process id of the running solver
//!   STOP                           create this file to stop the run
//! ```

use std::path::{Path, PathBuf};

use crate::config::Config;

/// Paths of the files a run writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputLayout {
    root: PathBuf,
    case: String,
}

impl OutputLayout {
    /// The layout below `root` for the case named `case`.
    pub fn new(root: impl Into<PathBuf>, case: &str) -> Self {
        Self {
            root: root.into(),
            case: case.to_string(),
        }
    }

    /// The layout a configuration asks for.
    pub fn for_config(config: &Config) -> Self {
        Self::new(config.output_dir(), &config.case.name)
    }

    /// The output directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The case name used in file names.
    pub fn case(&self) -> &str {
        &self.case
    }

    /// `<root>/<case>.pvd`.
    pub fn pvd_path(&self) -> PathBuf {
        self.root.join(format!("{}.pvd", self.case))
    }

    /// `<root>/vtk`.
    pub fn vtk_dir(&self) -> PathBuf {
        self.root.join("vtk")
    }

    /// `<root>/vtk/<case>_<step, eight digits>.vtu`.
    pub fn vtu_path(&self, step: u64) -> PathBuf {
        self.vtk_dir().join(format!("{}_{step:08}.vtu", self.case))
    }

    /// `<root>/<case>_wall.pvd`: the time series of the wall surface.
    pub fn surface_pvd_path(&self) -> PathBuf {
        self.root.join(format!("{}_wall.pvd", self.case))
    }

    /// `<root>/vtk/<case>_wall_<step, eight digits>.vtp`.
    pub fn surface_path(&self, step: u64) -> PathBuf {
        self.vtk_dir()
            .join(format!("{}_wall_{step:08}.vtp", self.case))
    }

    /// `<root>/slices`.
    pub fn slice_dir(&self) -> PathBuf {
        self.root.join("slices")
    }

    /// `<root>/slices/<name>_<step, eight digits>.png`.
    pub fn slice_path(&self, name: &str, step: u64) -> PathBuf {
        self.slice_dir().join(format!("{name}_{step:08}.png"))
    }

    /// `<root>/slices/<name>_latest.png`: rewritten every time the slice is drawn, so an
    /// image viewer that reloads changed files shows the run as it goes.
    pub fn slice_latest_path(&self, name: &str) -> PathBuf {
        self.slice_dir().join(format!("{name}_latest.png"))
    }

    /// `<root>/slice_data`: made when the first file is written.
    pub fn slice_data_dir(&self) -> PathBuf {
        self.root.join("slice_data")
    }

    /// `<root>/slice_data/<name>_<step, eight digits>.vti`.
    pub fn slice_data_path(&self, name: &str, step: u64) -> PathBuf {
        self.slice_data_dir().join(format!("{name}_{step:08}.vti"))
    }

    /// `<root>/checkpoints`.
    pub fn checkpoint_dir(&self) -> PathBuf {
        self.root.join("checkpoints")
    }

    /// `<root>/STOP`: the run stops when this file exists.
    pub fn stop_file(&self) -> PathBuf {
        self.root.join("STOP")
    }

    /// `<root>/control.json`: written by the control server with its port.
    pub fn control_file(&self) -> PathBuf {
        self.root.join("control.json")
    }

    /// Creates the output directory and its subdirectories.
    pub fn create_dirs(&self) -> std::io::Result<()> {
        for dir in [self.vtk_dir(), self.slice_dir(), self.checkpoint_dir()] {
            std::fs::create_dir_all(dir)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_follow_the_documented_layout() {
        let layout = OutputLayout::new("runs/cavity", "cavity");
        let root = Path::new("runs/cavity");
        assert_eq!(layout.pvd_path(), root.join("cavity.pvd"));
        assert_eq!(
            layout.vtu_path(120),
            root.join("vtk").join("cavity_00000120.vtu")
        );
        assert_eq!(layout.surface_pvd_path(), root.join("cavity_wall.pvd"));
        assert_eq!(
            layout.surface_path(120),
            root.join("vtk").join("cavity_wall_00000120.vtp")
        );
        assert_eq!(
            layout.slice_path("mid", 7),
            root.join("slices").join("mid_00000007.png")
        );
        assert_eq!(
            layout.slice_latest_path("mid"),
            root.join("slices").join("mid_latest.png")
        );
        assert_eq!(
            layout.slice_data_path("wing", 7),
            root.join("slice_data").join("wing_00000007.vti")
        );
        assert_eq!(layout.checkpoint_dir(), root.join("checkpoints"));
        assert_eq!(layout.stop_file(), root.join("STOP"));
        assert_eq!(layout.control_file(), root.join("control.json"));
    }
}
