//! Shared by the integration tests: scratch directories, configuration files and a
//! line-oriented test client.
#![allow(dead_code)]

use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

use serde_json::Value;

/// A fresh, empty directory for one test, below the build directory.
pub fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("lbm-ctl")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    dir
}

/// A valid configuration whose output goes to `dir/out`. `control` is put into the
/// `[control]` table (the port is 0: the system chooses), `extra` after it and must
/// start with a table header.
pub fn config_text(dir: &Path, control: &str, extra: &str) -> String {
    let out = dir.join("out").display().to_string().replace('\\', "/");
    format!(
        r#"[case]
name = "ctl"
output_dir = "{out}"

[reference]
length = 1.0
velocity = 1.0
lattice_velocity = 0.05

[fluid]
viscosity = 1.0e-3

[domain]
min = [0.0, 0.0, 0.0]
max = [1.0, 1.0, 1.0]
dx0 = 0.0625

[control]
port = 0
{control}

{extra}
"#
    )
}

/// Writes `text` to `path` so that its modification time differs from the previous
/// version even on a clock with coarse steps.
pub fn rewrite(path: &Path, text: &str) {
    std::thread::sleep(Duration::from_millis(30));
    std::fs::write(path, text).expect("write the configuration file");
}

/// Sets the modification time of `path` and nothing else.
pub fn set_modified(path: &Path, time: std::time::SystemTime) {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open the file to set its time");
    file.set_modified(time).expect("set the modification time");
}

/// The modification time of `path`.
pub fn modified(path: &Path) -> std::time::SystemTime {
    std::fs::metadata(path)
        .and_then(|meta| meta.modified())
        .expect("the modification time of the file")
}

/// Replaces the content of `path` by `text`, of the same length, and leaves the
/// modification time as it was: what a second save within one tick of the file system's
/// clock leaves behind. The file is replaced in one step, so that nobody sees another
/// time or a missing file in between.
pub fn rewrite_keeping_the_stamp(path: &Path, text: impl AsRef<[u8]>) {
    let text = text.as_ref();
    let before = std::fs::metadata(path).expect("the file to replace");
    assert_eq!(before.len(), text.len() as u64, "the edit keeps the length");
    let modified = before.modified().expect("a modification time");
    let staged = path.with_extension("staged");
    std::fs::write(&staged, text).expect("write the new version");
    set_modified(&staged, modified);
    std::fs::rename(&staged, path).expect("replace the file");
    let after = std::fs::metadata(path).expect("the replaced file");
    assert_eq!(
        (after.modified().expect("a modification time"), after.len()),
        (modified, before.len()),
        "the stamp of the new version"
    );
}

/// The Python 3 interpreter: `LBM_PYTHON` if set, else the first of `python`,
/// `python3` and `py` that runs.
pub fn python() -> Command {
    static PROGRAM: OnceLock<String> = OnceLock::new();
    let program = PROGRAM.get_or_init(|| {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(path) = std::env::var("LBM_PYTHON") {
            candidates.push(path);
        }
        candidates.extend(["python", "python3", "py"].map(String::from));
        for candidate in &candidates {
            let runs = Command::new(candidate)
                .arg("--version")
                .output()
                .is_ok_and(|out| out.status.success());
            if runs {
                return candidate.clone();
            }
        }
        panic!(
            "no Python 3 interpreter found (tried {candidates:?}); run `source tools/env.sh` or set LBM_PYTHON"
        );
    });
    Command::new(program)
}

/// The root of the repository.
pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// A client that speaks the control protocol one line at a time.
pub struct Client {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
}

impl Client {
    pub fn connect(port: u16) -> Client {
        let stream =
            TcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect to the server");
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        let reader = BufReader::new(stream.try_clone().unwrap());
        Client { stream, reader }
    }

    /// Sends raw bytes, as they are.
    pub fn send_bytes(&mut self, bytes: &[u8]) {
        self.stream.write_all(bytes).expect("send to the server");
    }

    /// Sends one line.
    pub fn send(&mut self, line: &str) {
        self.send_bytes(format!("{line}\n").as_bytes());
    }

    /// The next response line, or `None` when the server closed the connection.
    pub fn try_recv(&mut self) -> Option<Value> {
        let mut line = String::new();
        let read = self
            .reader
            .read_line(&mut line)
            .expect("read from the server");
        if read == 0 {
            return None;
        }
        assert!(
            line.ends_with('\n'),
            "a response is one whole line: {line:?}"
        );
        Some(serde_json::from_str(&line).expect("a response is JSON"))
    }

    pub fn recv(&mut self) -> Value {
        self.try_recv().expect("the server closed the connection")
    }

    /// Sends a request and returns its response.
    pub fn ask(&mut self, request: Value) -> Value {
        self.send(&request.to_string());
        self.recv()
    }

    /// Tells the server that nothing more will be sent, keeping the receiving side.
    pub fn close_sending(&mut self) {
        self.stream.shutdown(Shutdown::Write).unwrap();
    }
}

/// The `result` of a response that must have succeeded.
pub fn result(response: &Value) -> &Value {
    assert_eq!(response["ok"], true, "the request failed: {response}");
    &response["result"]
}

/// The error code of a response that must have failed.
pub fn error_code(response: &Value) -> &str {
    assert_eq!(response["ok"], false, "the request succeeded: {response}");
    response["error"]["code"]
        .as_str()
        .expect("an error has a code")
}
