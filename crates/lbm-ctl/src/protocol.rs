//! The control protocol: one JSON object per line in each direction.
//!
//! A request is `{"id": <any JSON>, "cmd": "<name>", ...arguments}`. `id` is optional
//! and is echoed in the response, which is either
//! `{"id": ..., "ok": true, "result": {...}}` or
//! `{"id": ..., "ok": false, "error": {"code": "...", "message": "..."}}`.
//!
//! `status`, `get`, `keys` and `list` are answered at once by the server thread from
//! the state the solver published last. The other commands are put in a queue, carried
//! out by the simulation thread at the next step boundary and answered then, so their
//! responses can arrive later and out of order; `id` tells them apart.

use serde_json::{Map, Value, json};

/// Longest request line accepted, in bytes.
pub const MAX_LINE: usize = 64 * 1024;

/// Description of one command, as returned by `list`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandInfo {
    pub name: &'static str,
    /// Arguments besides `id` and `cmd`; a trailing `?` marks an optional one.
    pub args: &'static [&'static str],
    pub help: &'static str,
}

/// Every command of the protocol.
pub const COMMANDS: &[CommandInfo] = &[
    CommandInfo {
        name: "status",
        args: &[],
        help: "step, time, cells per level, throughput, memory, last checkpoint",
    },
    CommandInfo {
        name: "get",
        args: &["key?"],
        help: "value of one configuration key, or the whole configuration",
    },
    CommandInfo {
        name: "set",
        args: &["key", "value"],
        help: "change a runtime key at the next step boundary; value null unsets an optional key",
    },
    CommandInfo {
        name: "keys",
        args: &[],
        help: "the keys that may be changed while running, and every key with its value",
    },
    CommandInfo {
        name: "pause",
        args: &[],
        help: "hold the run at the next step boundary",
    },
    CommandInfo {
        name: "resume",
        args: &[],
        help: "continue a paused run",
    },
    CommandInfo {
        name: "stop",
        args: &[],
        help: "write a checkpoint, then end the run; answered when the checkpoint is on disk",
    },
    CommandInfo {
        name: "checkpoint",
        args: &[],
        help: "write a checkpoint at the next step boundary and go on",
    },
    CommandInfo {
        name: "slice",
        args: &[
            "name?",
            "plane?",
            "position?",
            "field?",
            "range?",
            "colormap?",
            "outlines?",
            "wireframe?",
            "grid?",
            "pixel_size?",
            "scale?",
            "max_side?",
            "window?",
        ],
        help: "write a PNG slice now: a configured slice by name, optionally with changes, or a new one from plane, position and field",
    },
    CommandInfo {
        name: "list",
        args: &[],
        help: "this list of commands",
    },
];

/// A request that could not be understood or carried out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolError {
    /// Short machine-readable name: `bad_json`, `bad_request`, `unknown_command`,
    /// `bad_argument`, ...
    pub code: &'static str,
    pub message: String,
}

impl ProtocolError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// A request the server thread answers itself.
#[derive(Debug, Clone, PartialEq)]
pub enum Query {
    Status,
    Get { key: Option<String> },
    Keys,
    List,
}

/// A request the simulation thread carries out at a step boundary.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Set {
        key: String,
        value: Value,
    },
    Pause,
    Resume,
    Stop,
    Checkpoint,
    /// `name` selects a configured slice; `changes` are keys of a slice table that
    /// replace those of the configured slice or, without one, describe a new slice.
    Slice {
        name: Option<String>,
        changes: Map<String, Value>,
    },
}

impl Command {
    /// Name of the command in the protocol.
    pub fn name(&self) -> &'static str {
        match self {
            Command::Set { .. } => "set",
            Command::Pause => "pause",
            Command::Resume => "resume",
            Command::Stop => "stop",
            Command::Checkpoint => "checkpoint",
            Command::Slice { .. } => "slice",
        }
    }
}

/// A parsed request.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Query(Query),
    Command(Command),
}

fn string_argument(
    object: &Map<String, Value>,
    name: &str,
) -> Result<Option<String>, ProtocolError> {
    match object.get(name) {
        None => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(ProtocolError::new(
            "bad_argument",
            format!("`{name}` must be a string, got {other}"),
        )),
    }
}

/// Parses one request line. Returns the request's `id` (null when there is none or
/// the line is not a JSON object) and the request or what is wrong with it.
pub fn parse_line(line: &str) -> (Value, Result<Request, ProtocolError>) {
    let value: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(error) => {
            return (
                Value::Null,
                Err(ProtocolError::new(
                    "bad_json",
                    format!("the line is not valid JSON: {error}"),
                )),
            );
        }
    };
    let Value::Object(mut object) = value else {
        return (
            Value::Null,
            Err(ProtocolError::new(
                "bad_request",
                "a request must be a JSON object such as {\"id\": 1, \"cmd\": \"status\"}",
            )),
        );
    };
    let id = object.remove("id").unwrap_or(Value::Null);
    let request = parse_object(object);
    (id, request)
}

fn parse_object(mut object: Map<String, Value>) -> Result<Request, ProtocolError> {
    let name = match object.remove("cmd") {
        Some(Value::String(name)) => name,
        Some(other) => {
            return Err(ProtocolError::new(
                "bad_request",
                format!("`cmd` must be a string, got {other}"),
            ));
        }
        None => {
            return Err(ProtocolError::new(
                "bad_request",
                "the request has no `cmd`; send {\"cmd\": \"list\"} for the commands",
            ));
        }
    };
    let Some(info) = COMMANDS.iter().find(|c| c.name == name) else {
        let names: Vec<&str> = COMMANDS.iter().map(|c| c.name).collect();
        return Err(ProtocolError::new(
            "unknown_command",
            format!(
                "unknown command `{name}`; the commands are {}",
                names.join(", ")
            ),
        ));
    };
    // An argument the command does not have is more likely a typing error than
    // something to ignore.
    for key in object.keys() {
        let known = info.args.iter().any(|a| a.trim_end_matches('?') == key);
        if !known {
            let allowed = if info.args.is_empty() {
                "it takes no arguments".to_string()
            } else {
                format!("its arguments are {}", info.args.join(", "))
            };
            return Err(ProtocolError::new(
                "bad_argument",
                format!("`{name}` has no argument `{key}`; {allowed}"),
            ));
        }
    }
    let request = match name.as_str() {
        "status" => Request::Query(Query::Status),
        "keys" => Request::Query(Query::Keys),
        "list" => Request::Query(Query::List),
        "get" => Request::Query(Query::Get {
            key: string_argument(&object, "key")?,
        }),
        "set" => {
            let key = string_argument(&object, "key")?.ok_or_else(|| {
                ProtocolError::new("bad_argument", "`set` needs `key` and `value`")
            })?;
            let value = object.remove("value").ok_or_else(|| {
                ProtocolError::new(
                    "bad_argument",
                    "`set` needs `value`; null unsets an optional key",
                )
            })?;
            Request::Command(Command::Set { key, value })
        }
        "pause" => Request::Command(Command::Pause),
        "resume" => Request::Command(Command::Resume),
        "stop" => Request::Command(Command::Stop),
        "checkpoint" => Request::Command(Command::Checkpoint),
        "slice" => {
            let name = string_argument(&object, "name")?;
            object.remove("name");
            if name.is_none() && object.is_empty() {
                return Err(ProtocolError::new(
                    "bad_argument",
                    "`slice` needs the `name` of a configured slice, or `plane`, `position` and `field`",
                ));
            }
            Request::Command(Command::Slice {
                name,
                changes: object,
            })
        }
        _ => unreachable!("every entry of COMMANDS is handled"),
    };
    Ok(request)
}

fn finish_line(value: Value) -> String {
    let mut line = value.to_string();
    line.push('\n');
    line
}

/// The response line for a request that succeeded.
pub fn ok_line(id: &Value, result: Value) -> String {
    finish_line(json!({ "id": id, "ok": true, "result": result }))
}

/// The response line for a request that failed.
pub fn error_line(id: &Value, code: &str, message: &str) -> String {
    finish_line(json!({
        "id": id,
        "ok": false,
        "error": { "code": code, "message": message },
    }))
}

/// The result of `list`.
pub fn command_list() -> Value {
    let commands: Vec<Value> = COMMANDS
        .iter()
        .map(|c| json!({ "name": c.name, "args": c.args, "help": c.help }))
        .collect();
    json!({ "commands": commands })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Request, ProtocolError> {
        parse_line(line).1
    }

    fn code(line: &str) -> &'static str {
        parse(line).unwrap_err().code
    }

    #[test]
    fn well_formed_requests() {
        assert_eq!(
            parse(r#"{"cmd":"status"}"#),
            Ok(Request::Query(Query::Status))
        );
        assert_eq!(
            parse(r#"{"id":7,"cmd":"get","key":"collision.sigma"}"#),
            Ok(Request::Query(Query::Get {
                key: Some("collision.sigma".into())
            }))
        );
        assert_eq!(
            parse(r#"{"cmd":"get"}"#),
            Ok(Request::Query(Query::Get { key: None }))
        );
        assert_eq!(
            parse(r#"{"cmd":"set","key":"run.max_steps","value":null}"#),
            Ok(Request::Command(Command::Set {
                key: "run.max_steps".into(),
                value: Value::Null
            }))
        );
        for (name, command) in [
            ("pause", Command::Pause),
            ("resume", Command::Resume),
            ("stop", Command::Stop),
            ("checkpoint", Command::Checkpoint),
        ] {
            assert_eq!(
                parse(&format!(r#"{{"cmd":"{name}"}}"#)),
                Ok(Request::Command(command.clone()))
            );
            assert_eq!(command.name(), name);
        }
        let Ok(Request::Command(Command::Slice { name, changes })) =
            parse(r#"{"cmd":"slice","name":"mid","position":0.25}"#)
        else {
            panic!("slice did not parse");
        };
        assert_eq!(name.as_deref(), Some("mid"));
        assert_eq!(changes.len(), 1);
        assert_eq!(changes["position"], 0.25);
    }

    #[test]
    fn ids_are_echoed_whatever_they_are() {
        assert_eq!(parse_line(r#"{"id":"a-1","cmd":"list"}"#).0, "a-1");
        assert_eq!(parse_line(r#"{"id":[1,2],"cmd":"list"}"#).0, json!([1, 2]));
        assert_eq!(parse_line(r#"{"cmd":"list"}"#).0, Value::Null);
        // The id survives a request that is otherwise wrong.
        let (id, request) = parse_line(r#"{"id":5,"cmd":"fly"}"#);
        assert_eq!(id, 5);
        assert_eq!(request.unwrap_err().code, "unknown_command");
    }

    #[test]
    fn malformed_requests_have_codes() {
        assert_eq!(code("not json"), "bad_json");
        assert_eq!(code(r#"{"cmd":"status""#), "bad_json");
        assert_eq!(code(""), "bad_json");
        assert_eq!(code("[1,2,3]"), "bad_request");
        assert_eq!(code("42"), "bad_request");
        assert_eq!(code(r#"{"id":1}"#), "bad_request");
        assert_eq!(code(r#"{"cmd":5}"#), "bad_request");
        assert_eq!(code(r#"{"cmd":"fly"}"#), "unknown_command");
        assert_eq!(code(r#"{"cmd":"status","verbose":true}"#), "bad_argument");
        assert_eq!(code(r#"{"cmd":"get","key":5}"#), "bad_argument");
        assert_eq!(code(r#"{"cmd":"set","key":"a.b"}"#), "bad_argument");
        assert_eq!(code(r#"{"cmd":"set","value":1}"#), "bad_argument");
        assert_eq!(code(r#"{"cmd":"slice"}"#), "bad_argument");
        assert_eq!(code(r#"{"cmd":"slice","nmae":"mid"}"#), "bad_argument");
        let message = parse(r#"{"cmd":"status","verbose":true}"#)
            .unwrap_err()
            .message;
        assert!(
            message.contains("verbose") && message.contains("no arguments"),
            "{message}"
        );
    }

    #[test]
    fn response_lines_are_single_lines_of_json() {
        let ok = ok_line(&json!(3), json!({ "text": "two\nlines" }));
        assert!(ok.ends_with('\n') && ok.matches('\n').count() == 1);
        let parsed: Value = serde_json::from_str(&ok).unwrap();
        assert_eq!(
            parsed,
            json!({ "id": 3, "ok": true, "result": { "text": "two\nlines" } })
        );
        let error = error_line(&Value::Null, "bad_json", "no");
        let parsed: Value = serde_json::from_str(&error).unwrap();
        assert_eq!(parsed["ok"], false);
        assert_eq!(parsed["error"]["code"], "bad_json");
        assert_eq!(parsed["id"], Value::Null);
    }

    #[test]
    fn the_command_list_names_every_command_once() {
        let list = command_list();
        let names: Vec<&str> = list["commands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "status",
                "get",
                "set",
                "keys",
                "pause",
                "resume",
                "stop",
                "checkpoint",
                "slice",
                "list"
            ]
        );
    }
}
