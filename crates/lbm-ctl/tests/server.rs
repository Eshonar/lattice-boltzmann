//! The TCP control server on its own: queries, the command queue, bad input and
//! several clients at once.

mod common;

use std::net::{Ipv4Addr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use common::{Client, config_text, error_code, result, scratch};
use lbm_ctl::protocol::{Command, MAX_LINE};
use lbm_ctl::server::{MAX_CONNECTIONS, QUEUE_CAPACITY};
use lbm_ctl::{CommandQueue, ControlServer, Progress, RunState, Status};
use lbm_io::config::Config;
use serde_json::{Value, json};

fn config(name: &str) -> Arc<Config> {
    let dir = scratch(name);
    Arc::new(Config::from_toml_str(&config_text(&dir, "", "")).unwrap())
}

fn start(name: &str) -> (ControlServer, CommandQueue) {
    ControlServer::start(0, config(name)).unwrap()
}

fn wait(queue: &CommandQueue) -> lbm_ctl::Pending {
    queue
        .wait(Duration::from_secs(20))
        .expect("a command should have arrived")
}

#[test]
fn queries_are_answered_from_the_published_state() {
    let (server, _queue) = start("server_queries");
    let mut client = Client::connect(server.port());

    // Before the solver has reported anything.
    assert_eq!(
        *result(&client.ask(json!({"id": 1, "cmd": "status"}))),
        Value::Null
    );

    let progress = Progress {
        step: 1200,
        time: 0.9375,
        cells_per_level: vec![4096, 32768],
        mlups: 512.5,
        host_memory_bytes: 1 << 20,
        gpu_memory_bytes: vec![1 << 30],
        extra: Value::Null,
    };
    server.publish_status(&Status::new(
        "ctl",
        "out",
        RunState::Running,
        &progress,
        3.5,
        None,
        None,
    ));
    let response = client.ask(json!({"id": "s-2", "cmd": "status"}));
    assert_eq!(response["id"], "s-2");
    let status = result(&response);
    assert_eq!(status["step"], 1200);
    assert_eq!(status["time"], 0.9375);
    assert_eq!(status["cells_per_level"], json!([4096, 32768]));
    assert_eq!(status["cells"], 36864);
    assert_eq!(status["mlups"], 512.5);
    assert_eq!(status["memory"]["host_bytes"], 1 << 20);
    assert_eq!(status["state"], "running");
    assert_eq!(status["last_checkpoint"], Value::Null);

    // One key, a table, the whole configuration, and a key that does not exist.
    let response = client.ask(json!({"id": 3, "cmd": "get", "key": "collision.sigma"}));
    assert_eq!(
        *result(&response),
        json!({"key": "collision.sigma", "value": 0.98, "runtime": true})
    );
    let response = client.ask(json!({"id": 4, "cmd": "get", "key": "domain.dx0"}));
    assert_eq!(result(&response)["runtime"], false);
    let response = client.ask(json!({"id": 5, "cmd": "get", "key": "devices.balance"}));
    assert_eq!(result(&response)["value"]["enabled"], true);
    let response = client.ask(json!({"id": 6, "cmd": "get"}));
    assert_eq!(
        result(&response)["config"]["fluid"]["bulk_viscosity_ratio"],
        0.6
    );
    let response = client.ask(json!({"id": 7, "cmd": "get", "key": "collision.sigmma"}));
    assert_eq!(error_code(&response), "unknown_key");
    assert_eq!(response["id"], 7);

    let response = client.ask(json!({"id": 8, "cmd": "keys"}));
    let keys = result(&response);
    assert!(
        keys["runtime"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k["pattern"] == "devices.balance.*")
    );
    let entries = keys["keys"].as_array().unwrap();
    assert!(
        entries
            .iter()
            .any(|e| e["key"] == "fluid.viscosity" && e["runtime"] == true)
    );
    assert!(
        entries
            .iter()
            .any(|e| e["key"] == "domain.dx0" && e["runtime"] == false)
    );

    let response = client.ask(json!({"id": 9, "cmd": "list"}));
    let names: Vec<&str> = result(&response)["commands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    println!("commands: {names:?}");
    assert_eq!(names.len(), 10);

    // A newer configuration is what `get` answers from, at once.
    let (changed, _) = config("server_queries_2")
        .set_json("collision.sigma", &json!(0.9))
        .unwrap();
    server.publish_config(Arc::new(changed));
    let response = client.ask(json!({"cmd": "get", "key": "collision.sigma"}));
    assert_eq!(result(&response)["value"], 0.9);
    assert_eq!(response["id"], Value::Null);
}

#[test]
fn commands_wait_in_the_queue_and_each_gets_exactly_one_answer() {
    let (server, queue) = start("server_commands");
    let mut client = Client::connect(server.port());
    assert!(queue.try_next().is_none());

    client
        .send(&json!({"id": 10, "cmd": "set", "key": "collision.sigma", "value": 0.9}).to_string());
    client.send(&json!({"id": 11, "cmd": "pause"}).to_string());
    client.send(&json!({"id": 12, "cmd": "checkpoint"}).to_string());
    client.send(&json!({"id": 13, "cmd": "slice", "name": "mid", "position": 0.25}).to_string());
    client.send(&json!({"id": 14, "cmd": "stop"}).to_string());
    client.send(&json!({"id": 15, "cmd": "resume"}).to_string());

    // The commands arrive in the order they were sent.
    let set = wait(&queue);
    assert_eq!(
        set.command,
        Command::Set {
            key: "collision.sigma".into(),
            value: json!(0.9)
        }
    );
    assert_eq!(*set.reply.id(), json!(10));
    let pause = wait(&queue);
    assert_eq!(pause.command, Command::Pause);
    let checkpoint = wait(&queue);
    assert_eq!(checkpoint.command, Command::Checkpoint);
    let slice = wait(&queue);
    assert!(
        matches!(&slice.command, Command::Slice { name: Some(n), changes } if n == "mid" && changes.len() == 1)
    );
    let stop = wait(&queue);
    assert_eq!(stop.command, Command::Stop);
    let resume = wait(&queue);
    assert_eq!(resume.command, Command::Resume);

    // Answered out of order; a query in between is answered at once.
    stop.reply.ok(json!({"stopped": true}));
    assert_eq!(
        client.recv(),
        json!({"id": 14, "ok": true, "result": {"stopped": true}})
    );
    assert_eq!(client.ask(json!({"id": 99, "cmd": "list"}))["id"], 99);
    set.reply.error("invalid_value", "no");
    let response = client.recv();
    assert_eq!(response["id"], 10);
    assert_eq!(error_code(&response), "invalid_value");
    // A reply that is dropped still answers, so no client waits for ever.
    drop(pause);
    let response = client.recv();
    assert_eq!(response["id"], 11);
    assert_eq!(error_code(&response), "dropped");
    checkpoint.reply.ok(json!({}));
    slice.reply.ok(json!({}));
    resume.reply.ok(json!({}));
    let ids: Vec<Value> = (0..3).map(|_| client.recv()["id"].clone()).collect();
    assert_eq!(ids, [json!(12), json!(13), json!(15)]);
    assert!(queue.try_next().is_none());
}

#[test]
fn malformed_input_gets_an_error_and_the_connection_goes_on() {
    let (server, queue) = start("server_bad_input");
    let mut client = Client::connect(server.port());
    let healthy = |client: &mut Client| {
        let response = client.ask(json!({"id": "ping", "cmd": "list"}));
        assert_eq!(response["id"], "ping");
        assert_eq!(response["ok"], true);
    };

    let cases: [(&str, &str); 9] = [
        ("this is not json", "bad_json"),
        ("{\"cmd\": \"status\"", "bad_json"),
        ("[1, 2, 3]", "bad_request"),
        ("\"status\"", "bad_request"),
        ("{\"id\": 1}", "bad_request"),
        ("{\"id\": 1, \"cmd\": 7}", "bad_request"),
        ("{\"id\": 1, \"cmd\": \"explode\"}", "unknown_command"),
        (
            "{\"id\": 1, \"cmd\": \"status\", \"loud\": true}",
            "bad_argument",
        ),
        (
            "{\"id\": 1, \"cmd\": \"set\", \"key\": \"run.stop\"}",
            "bad_argument",
        ),
    ];
    for (line, code) in cases {
        client.send(line);
        let response = client.recv();
        println!(
            "{line:45} -> {}: {}",
            response["error"]["code"], response["error"]["message"]
        );
        assert_eq!(error_code(&response), code, "{line}");
        healthy(&mut client);
    }

    // Empty lines and Windows line ends are not requests and not errors.
    client.send_bytes(b"\n   \n\r\n{\"id\": 2, \"cmd\": \"list\"}\r\n");
    assert_eq!(client.recv()["id"], 2);

    // Bytes that are not UTF-8.
    client.send_bytes(&[0xff, 0xfe, 0x80, b'\n']);
    assert_eq!(error_code(&client.recv()), "bad_json");
    healthy(&mut client);

    // A NUL byte and control characters inside a line.
    client.send_bytes(b"{\"cmd\": \"st\x00atus\"}\n");
    let response = client.recv();
    assert_eq!(response["ok"], false);
    healthy(&mut client);

    // A line of 1 MiB: refused without being kept, and the next request is read.
    let mut long = vec![b'x'; 1 << 20];
    long.push(b'\n');
    client.send_bytes(&long);
    let response = client.recv();
    assert_eq!(error_code(&response), "too_long");
    healthy(&mut client);
    // The longest line that is allowed is parsed (and is not JSON).
    let mut limit = vec![b'y'; MAX_LINE - 1];
    limit.push(b'\n');
    client.send_bytes(&limit);
    assert_eq!(error_code(&client.recv()), "bad_json");
    // A valid request with a very long id, just under the limit.
    let id = "i".repeat(MAX_LINE - 100);
    let response = client.ask(json!({"id": id, "cmd": "list"}));
    assert_eq!(response["id"].as_str().unwrap().len(), MAX_LINE - 100);

    // A request that arrives in pieces is one request.
    client.send_bytes(b"{\"id\": 3, \"cm");
    std::thread::sleep(Duration::from_millis(100));
    client.send_bytes(b"d\": \"li");
    std::thread::sleep(Duration::from_millis(100));
    client.send_bytes(b"st\"}\n");
    assert_eq!(client.recv()["id"], 3);

    // Two requests in one packet are two requests.
    client.send_bytes(b"{\"id\": 4, \"cmd\": \"list\"}\n{\"id\": 5, \"cmd\": \"list\"}\n");
    assert_eq!(client.recv()["id"], 4);
    assert_eq!(client.recv()["id"], 5);

    // None of this put anything in the command queue.
    assert!(queue.try_next().is_none());

    // A client that vanishes in the middle of a line does not disturb the others.
    let mut rude = Client::connect(server.port());
    rude.send_bytes(b"{\"id\": 1, \"cmd\": \"st");
    drop(rude);
    healthy(&mut client);
}

#[test]
fn two_clients_at_once_get_their_own_answers() {
    let (server, queue) = start("server_two_clients");
    let port = server.port();
    const REQUESTS: usize = 200;

    let clients: Vec<std::thread::JoinHandle<usize>> = (0..2)
        .map(|n| {
            std::thread::spawn(move || {
                let mut client = Client::connect(port);
                let mut answered = 0;
                for i in 0..REQUESTS {
                    let id = format!("client{n}-{i}");
                    // Queries and queued commands alternate.
                    let response = if i % 2 == 0 {
                        client.ask(json!({"id": id, "cmd": "get", "key": "collision.sigma"}))
                    } else {
                        client.ask(json!({"id": id, "cmd": "set", "key": format!("key.of.client{n}"), "value": i}))
                    };
                    assert_eq!(response["id"], id.as_str(), "client {n} got someone else's answer");
                    if i % 2 == 1 {
                        // The simulation thread echoes what it was sent.
                        assert_eq!(result(&response)["key"], format!("key.of.client{n}"));
                        assert_eq!(result(&response)["value"], i);
                    }
                    answered += 1;
                }
                answered
            })
        })
        .collect();

    // The simulation thread: takes commands from the queue until both clients are done.
    let mut carried_out = 0;
    while carried_out < REQUESTS {
        let pending = wait(&queue);
        let Command::Set { key, value } = &pending.command else {
            panic!("unexpected command {:?}", pending.command);
        };
        let echo = json!({"key": key, "value": value});
        pending.reply.ok(echo);
        carried_out += 1;
    }
    for client in clients {
        assert_eq!(client.join().unwrap(), REQUESTS);
    }
    println!("2 clients, {REQUESTS} requests each, {carried_out} commands through the queue");
    assert!(queue.try_next().is_none());
}

#[test]
fn a_client_that_stops_sending_still_gets_its_answer() {
    let (server, queue) = start("server_half_close");
    let mut client = Client::connect(server.port());
    client.send(&json!({"id": 1, "cmd": "checkpoint"}).to_string());
    // Like `echo '{"cmd": "checkpoint"}' | nc`: the sending side is closed at once.
    client.close_sending();
    let pending = wait(&queue);
    std::thread::sleep(Duration::from_millis(200));
    pending.reply.ok(json!({"path": "chk"}));
    assert_eq!(
        client.recv(),
        json!({"id": 1, "ok": true, "result": {"path": "chk"}})
    );
    // Then the server closes its side too.
    assert_eq!(client.try_recv(), None);
    // The connection is forgotten once it is closed.
    for _ in 0..100 {
        if server.connections() == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(server.connections(), 0);
}

#[test]
fn shutdown_delivers_what_was_answered_and_closes_everything() {
    let (server, queue) = start("server_shutdown");
    let port = server.port();
    let mut idle = Client::connect(port);
    let mut waiting = Client::connect(port);
    let mut unanswered = Client::connect(port);
    waiting.send(&json!({"id": 1, "cmd": "stop"}).to_string());
    let stop = wait(&queue);
    unanswered.send(&json!({"id": 2, "cmd": "checkpoint"}).to_string());
    let never = wait(&queue);
    assert_eq!(idle.ask(json!({"id": 0, "cmd": "list"}))["ok"], true);

    stop.reply.ok(json!({"stopped": true}));
    drop(never);
    server.shutdown();

    // The answers given before the shutdown arrive; then every connection ends.
    assert_eq!(waiting.recv()["result"]["stopped"], true);
    assert_eq!(waiting.try_recv(), None);
    assert_eq!(error_code(&unanswered.recv()), "dropped");
    assert_eq!(unanswered.try_recv(), None);
    assert_eq!(idle.try_recv(), None);
    // Nobody listens any more.
    assert!(TcpStream::connect((Ipv4Addr::LOCALHOST, port)).is_err());
    // The queue reports that nothing more will come.
    assert!(queue.wait(Duration::from_millis(50)).is_none());
}

#[test]
fn limits_on_connections_and_on_waiting_commands() {
    let (server, queue) = start("server_limits");
    let port = server.port();

    // More commands than the queue holds: the surplus is refused, nothing is lost.
    let mut client = Client::connect(port);
    for i in 0..QUEUE_CAPACITY + 10 {
        client.send(&json!({"id": i, "cmd": "pause"}).to_string());
    }
    for i in QUEUE_CAPACITY..QUEUE_CAPACITY + 10 {
        let response = client.recv();
        assert_eq!(response["id"], i);
        assert_eq!(error_code(&response), "busy");
    }
    let mut taken = 0;
    while let Some(pending) = queue.try_next() {
        pending.reply.ok(json!({}));
        taken += 1;
    }
    assert_eq!(taken, QUEUE_CAPACITY);
    for i in 0..QUEUE_CAPACITY {
        assert_eq!(client.recv()["id"], i);
    }

    // More connections than are served at once.
    let mut clients: Vec<Client> = (1..MAX_CONNECTIONS)
        .map(|_| Client::connect(port))
        .collect();
    for client in &mut clients {
        assert_eq!(client.ask(json!({"cmd": "list"}))["ok"], true);
    }
    assert_eq!(server.connections(), MAX_CONNECTIONS);
    let mut one_too_many = Client::connect(port);
    let response = one_too_many.recv();
    assert_eq!(error_code(&response), "too_many_connections");
    assert_eq!(one_too_many.try_recv(), None);
    // When one leaves, another can come.
    drop(clients.pop());
    for _ in 0..100 {
        if server.connections() < MAX_CONNECTIONS {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let mut next = Client::connect(port);
    assert_eq!(next.ask(json!({"cmd": "list"}))["ok"], true);
}

#[test]
fn a_port_that_is_taken_is_replaced_by_a_free_one() {
    let (first, _queue) = start("server_port");
    let (second, _queue2, moved) =
        ControlServer::start_or_any_port(first.port(), config("server_port_2")).unwrap();
    assert!(moved);
    assert_ne!(second.port(), first.port());
    assert!(ControlServer::start(first.port(), config("server_port_3")).is_err());
    // Both answer on their own port.
    for server in [&first, &second] {
        let mut client = Client::connect(server.port());
        assert_eq!(client.ask(json!({"cmd": "list"}))["ok"], true);
    }
    // A free port is used as asked.
    let (probe, _queue3) = start("server_port_4");
    let free = probe.port();
    drop(probe);
    let (third, _queue4, moved) =
        ControlServer::start_or_any_port(free, config("server_port_5")).unwrap();
    assert!(!moved);
    assert_eq!(third.port(), free);
}
