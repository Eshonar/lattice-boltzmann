//! The TCP control server.
//!
//! It listens on 127.0.0.1 only and runs on its own threads: one accepts connections,
//! and each connection has a reader and a writer. The reader answers queries from the
//! state published by the simulation thread and puts commands in a bounded queue. The
//! simulation thread takes them out at a step boundary and answers through a
//! [`Reply`], which hands the response line to the connection's writer. The simulation
//! thread therefore never touches a socket and cannot be held up by a slow client.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use lbm_io::config::{Config, RUNTIME_KEYS, is_runtime_key};
use serde_json::{Value, json};

use crate::protocol::{
    Command, MAX_LINE, ProtocolError, Query, Request, command_list, error_line, ok_line, parse_line,
};
use crate::status::Status;

/// Connections served at the same time; further ones are refused with an error line.
pub const MAX_CONNECTIONS: usize = 16;
/// Commands that may wait for the next step boundary; further ones are refused.
pub const QUEUE_CAPACITY: usize = 256;
/// A client that does not take a response within this time is disconnected.
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// A poisoned lock only means that another thread panicked; the data is still usable.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What a connection's writer is asked to do.
enum Out {
    Line(String),
    /// Send what is queued, then close the connection.
    Close,
}

struct Connection {
    /// Dropped when the reader ends, so that the writer ends once every pending
    /// [`Reply`] of the connection has been answered.
    out: Option<Sender<Out>>,
    writer: Option<JoinHandle<()>>,
}

struct Shared {
    status: Mutex<Value>,
    config: Mutex<Arc<Config>>,
    shutdown: AtomicBool,
    connections: Mutex<HashMap<u64, Connection>>,
    next_connection: AtomicU64,
}

/// The handle with which the simulation thread answers one queued command.
///
/// Every command gets exactly one response: if the handle is dropped without
/// [`Reply::ok`] or [`Reply::error`], the client receives an error with code `dropped`.
#[derive(Debug)]
pub struct Reply {
    id: Value,
    out: Option<Sender<Out>>,
}

impl Reply {
    /// A reply that goes nowhere, for commands that did not come from a client.
    pub fn detached() -> Reply {
        Reply {
            id: Value::Null,
            out: None,
        }
    }

    /// The `id` of the request.
    pub fn id(&self) -> &Value {
        &self.id
    }

    fn send(&mut self, line: String) {
        if let Some(out) = self.out.take() {
            // The client may have gone away; there is nobody to tell.
            let _ = out.send(Out::Line(line));
        }
    }

    /// Answers the command with a result.
    pub fn ok(mut self, result: Value) {
        let line = ok_line(&self.id, result);
        self.send(line);
    }

    /// Answers the command with an error.
    pub fn error(mut self, code: &str, message: &str) {
        let line = error_line(&self.id, code, message);
        self.send(line);
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if self.out.is_some() {
            let line = error_line(&self.id, "dropped", "the command was not carried out");
            self.send(line);
        }
    }
}

/// A command waiting for the simulation thread.
#[derive(Debug)]
pub struct Pending {
    pub command: Command,
    pub reply: Reply,
}

/// The simulation thread's end of the command queue.
#[derive(Debug)]
pub struct CommandQueue {
    receiver: Receiver<Pending>,
}

impl CommandQueue {
    /// The next command, if one is waiting. Never blocks.
    pub fn try_next(&self) -> Option<Pending> {
        self.receiver.try_recv().ok()
    }

    /// Waits up to `timeout` for a command.
    pub fn wait(&self, timeout: Duration) -> Option<Pending> {
        self.receiver.recv_timeout(timeout).ok()
    }
}

/// The running server. Dropping it closes all connections.
pub struct ControlServer {
    port: u16,
    shared: Arc<Shared>,
    accept: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for ControlServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControlServer")
            .field("port", &self.port)
            .finish()
    }
}

impl ControlServer {
    /// Starts listening on `127.0.0.1:port`; port 0 lets the system choose one (see
    /// [`ControlServer::port`]). `config` is what `get` and `keys` answer from until
    /// [`ControlServer::publish_config`] is called.
    pub fn start(port: u16, config: Arc<Config>) -> io::Result<(ControlServer, CommandQueue)> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        let port = listener.local_addr()?.port();
        let shared = Arc::new(Shared {
            status: Mutex::new(Value::Null),
            config: Mutex::new(config),
            shutdown: AtomicBool::new(false),
            connections: Mutex::new(HashMap::new()),
            next_connection: AtomicU64::new(0),
        });
        let (sender, receiver) = mpsc::sync_channel(QUEUE_CAPACITY);
        let accept_shared = Arc::clone(&shared);
        let accept = thread::Builder::new()
            .name("lbm-ctl-accept".into())
            .spawn(move || accept_loop(listener, accept_shared, sender))?;
        Ok((
            ControlServer {
                port,
                shared,
                accept: Some(accept),
            },
            CommandQueue { receiver },
        ))
    }

    /// Like [`ControlServer::start`], but when `port` cannot be bound (another run is
    /// using it) a free port is taken instead. The third value tells whether that
    /// happened.
    pub fn start_or_any_port(
        port: u16,
        config: Arc<Config>,
    ) -> io::Result<(ControlServer, CommandQueue, bool)> {
        match Self::start(port, Arc::clone(&config)) {
            Ok((server, queue)) => Ok((server, queue, false)),
            Err(_) if port != 0 => {
                let (server, queue) = Self::start(0, config)?;
                Ok((server, queue, true))
            }
            Err(error) => Err(error),
        }
    }

    /// The port the server listens on.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Replaces what `status` answers.
    pub fn publish_status(&self, status: &Status) {
        let value = serde_json::to_value(status).unwrap_or(Value::Null);
        *lock(&self.shared.status) = value;
    }

    /// Replaces the configuration `get` and `keys` answer from.
    pub fn publish_config(&self, config: Arc<Config>) {
        *lock(&self.shared.config) = config;
    }

    /// Number of open connections.
    pub fn connections(&self) -> usize {
        lock(&self.shared.connections).len()
    }

    /// Sends every response that is queued, closes all connections and stops the
    /// threads. Responses given through a [`Reply`] after this are lost.
    pub fn shutdown(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        if self.shared.shutdown.swap(true, Ordering::SeqCst) {
            return;
        }
        // The accept loop notices the flag when the next connection arrives: make one.
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let _ = TcpStream::connect_timeout(&address, Duration::from_secs(1));
        if let Some(accept) = self.accept.take() {
            let _ = accept.join();
        }
        let connections: Vec<Connection> = lock(&self.shared.connections)
            .drain()
            .map(|(_, connection)| connection)
            .collect();
        for connection in &connections {
            if let Some(out) = &connection.out {
                let _ = out.send(Out::Close);
            }
        }
        for connection in connections {
            if let Some(writer) = connection.writer {
                let _ = writer.join();
            }
        }
    }
}

impl Drop for ControlServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn accept_loop(listener: TcpListener, shared: Arc<Shared>, commands: SyncSender<Pending>) {
    for stream in listener.incoming() {
        if shared.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let Ok(mut stream) = stream else {
            continue;
        };
        if lock(&shared.connections).len() >= MAX_CONNECTIONS {
            let line = error_line(
                &Value::Null,
                "too_many_connections",
                &format!("the server already has {MAX_CONNECTIONS} connections"),
            );
            let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
            let _ = stream.write_all(line.as_bytes());
            continue;
        }
        let id = shared.next_connection.fetch_add(1, Ordering::SeqCst);
        if start_connection(stream, id, &shared, commands.clone()).is_err() {
            lock(&shared.connections).remove(&id);
        }
    }
}

fn start_connection(
    stream: TcpStream,
    id: u64,
    shared: &Arc<Shared>,
    commands: SyncSender<Pending>,
) -> io::Result<()> {
    let _ = stream.set_nodelay(true);
    let write_half = stream.try_clone()?;
    let (out, out_receiver) = mpsc::channel::<Out>();
    // Registered before the threads start, so that they find their entry.
    lock(&shared.connections).insert(
        id,
        Connection {
            out: Some(out.clone()),
            writer: None,
        },
    );
    let writer_shared = Arc::clone(shared);
    let writer = thread::Builder::new()
        .name(format!("lbm-ctl-write-{id}"))
        .spawn(move || {
            write_loop(write_half, out_receiver);
            lock(&writer_shared.connections).remove(&id);
        })?;
    if let Some(connection) = lock(&shared.connections).get_mut(&id) {
        connection.writer = Some(writer);
    }
    let reader_shared = Arc::clone(shared);
    thread::Builder::new()
        .name(format!("lbm-ctl-read-{id}"))
        .spawn(move || {
            read_loop(stream, &reader_shared, &commands, &out);
            // The client sends nothing more. Its connection stays open until the
            // commands it has waiting are answered: the writer ends when the last
            // sender of its channel is gone.
            drop(out);
            if let Some(connection) = lock(&reader_shared.connections).get_mut(&id) {
                connection.out = None;
            }
        })?;
    Ok(())
}

fn write_loop(mut stream: TcpStream, lines: Receiver<Out>) {
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    for out in lines {
        match out {
            Out::Line(line) => {
                if stream.write_all(line.as_bytes()).is_err() {
                    break;
                }
            }
            Out::Close => break,
        }
    }
    // Also ends a reader that is still waiting for input.
    let _ = stream.shutdown(Shutdown::Both);
}

enum Line {
    Eof,
    Text,
    TooLong,
}

/// Reads one line into `buffer`. A line longer than [`MAX_LINE`] is discarded up to
/// its end, in bounded memory.
fn read_request(reader: &mut BufReader<TcpStream>, buffer: &mut Vec<u8>) -> io::Result<Line> {
    buffer.clear();
    let read = reader
        .by_ref()
        .take(MAX_LINE as u64 + 1)
        .read_until(b'\n', buffer)?;
    if read == 0 {
        return Ok(Line::Eof);
    }
    if buffer.last() == Some(&b'\n') || buffer.len() <= MAX_LINE {
        return Ok(Line::Text);
    }
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(Line::TooLong);
        }
        match available.iter().position(|byte| *byte == b'\n') {
            Some(end) => {
                reader.consume(end + 1);
                return Ok(Line::TooLong);
            }
            None => {
                let length = available.len();
                reader.consume(length);
            }
        }
    }
}

fn read_loop(
    stream: TcpStream,
    shared: &Shared,
    commands: &SyncSender<Pending>,
    out: &Sender<Out>,
) {
    let mut reader = BufReader::new(stream);
    let mut buffer = Vec::new();
    loop {
        let line = match read_request(&mut reader, &mut buffer) {
            Ok(Line::Eof) | Err(_) => return,
            Ok(Line::TooLong) => {
                let message = format!("a request line may have at most {MAX_LINE} bytes");
                let _ = out.send(Out::Line(error_line(&Value::Null, "too_long", &message)));
                continue;
            }
            Ok(Line::Text) => match std::str::from_utf8(&buffer) {
                Ok(text) => text.trim(),
                Err(_) => {
                    let _ = out.send(Out::Line(error_line(
                        &Value::Null,
                        "bad_json",
                        "the line is not valid UTF-8",
                    )));
                    continue;
                }
            },
        };
        if line.is_empty() {
            continue;
        }
        let (id, request) = parse_line(line);
        match request {
            Err(error) => {
                let _ = out.send(Out::Line(error_line(&id, error.code, &error.message)));
            }
            Ok(Request::Query(query)) => {
                let line = match answer(&query, shared) {
                    Ok(result) => ok_line(&id, result),
                    Err(error) => error_line(&id, error.code, &error.message),
                };
                let _ = out.send(Out::Line(line));
            }
            Ok(Request::Command(command)) => {
                let pending = Pending {
                    command,
                    reply: Reply {
                        id,
                        out: Some(out.clone()),
                    },
                };
                match commands.try_send(pending) {
                    Ok(()) => {}
                    Err(TrySendError::Full(pending)) => pending.reply.error(
                        "busy",
                        "too many commands are waiting for the next step boundary",
                    ),
                    Err(TrySendError::Disconnected(pending)) => pending.reply.error(
                        "shutting_down",
                        "the run is ending and takes no more commands",
                    ),
                }
            }
        }
    }
}

/// Answers a query from the published state.
fn answer(query: &Query, shared: &Shared) -> Result<Value, ProtocolError> {
    match query {
        Query::Status => Ok(lock(&shared.status).clone()),
        Query::List => Ok(command_list()),
        Query::Get { key: None } => {
            let config = Arc::clone(&lock(&shared.config));
            Ok(json!({ "config": config.to_json() }))
        }
        Query::Get { key: Some(key) } => {
            let config = Arc::clone(&lock(&shared.config));
            match config.get_json(key) {
                Some(value) => Ok(json!({
                    "key": key,
                    "value": value,
                    "runtime": is_runtime_key(key),
                })),
                None => Err(ProtocolError::new(
                    "unknown_key",
                    format!("`{key}` is not set or is not a key of the configuration"),
                )),
            }
        }
        Query::Keys => {
            let config = Arc::clone(&lock(&shared.config));
            let runtime: Vec<Value> = RUNTIME_KEYS
                .iter()
                .map(|k| json!({ "pattern": k.pattern, "help": k.help }))
                .collect();
            Ok(json!({ "runtime": runtime, "keys": config.entries_json() }))
        }
    }
}
