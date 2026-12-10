#!/usr/bin/env python3
"""Command-line client for the control server of a running lbm simulation.

    python tools/lbmctl.py status
    python tools/lbmctl.py get collision.sigma
    python tools/lbmctl.py set collision.sigma 0.95
    python tools/lbmctl.py set boundary.zmax.velocity "[2.0, 0.0, 0.0]"
    python tools/lbmctl.py set frame.free_stream "[30.0, 0.0, 0.0]"
    python tools/lbmctl.py set run.steady_tolerance 1e-6
    python tools/lbmctl.py unset run.max_steps
    python tools/lbmctl.py pause
    python tools/lbmctl.py resume
    python tools/lbmctl.py checkpoint
    python tools/lbmctl.py slice --name mid_speed
    python tools/lbmctl.py slice --plane z --position 0.5 --field velocity_x --open
    python tools/lbmctl.py stop

The server listens on 127.0.0.1. The port is taken from --port, else from
control.json in --run-dir (the output directory of the run), else from the environment
variable LBM_PORT, else it is 47800.

`status`, `get`, `keys` and `list` are answered at once. The other commands are carried
out at the next step boundary of the simulation, and `stop` is answered when the final
checkpoint is on disk, so they can take a while; see --timeout.

Exit code 0: done. 1: the server refused the command. 2: no connection or bad usage.
Python standard library only.
"""

import argparse
import json
import os
import socket
import sys

DEFAULT_PORT = 47800


def fail(message, code=2):
    sys.stderr.write("lbmctl: " + message + "\n")
    sys.exit(code)


def find_port(args):
    if args.port is not None:
        return args.port
    if args.run_dir is not None:
        path = os.path.join(args.run_dir, "control.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                return int(json.load(f)["port"])
        except FileNotFoundError:
            fail("%s does not exist: no run is active in %s" % (path, args.run_dir))
        except (ValueError, KeyError, TypeError) as error:
            fail("%s is not a control file: %s" % (path, error))
    if os.environ.get("LBM_PORT"):
        try:
            return int(os.environ["LBM_PORT"])
        except ValueError:
            fail("LBM_PORT is not a number: %r" % os.environ["LBM_PORT"])
    return DEFAULT_PORT


def exchange(args, request):
    """Sends one request and returns the response object."""
    port = find_port(args)
    timeout = args.timeout if args.timeout > 0 else None
    try:
        connection = socket.create_connection((args.host, port), timeout=5.0)
    except OSError as error:
        fail("no run is listening on %s:%d (%s)" % (args.host, port, error))
    with connection:
        connection.settimeout(timeout)
        request = dict(request, id=1)
        try:
            connection.sendall((json.dumps(request) + "\n").encode("utf-8"))
            reader = connection.makefile("r", encoding="utf-8", newline="\n")
            line = reader.readline()
        except socket.timeout:
            fail("no answer within %g s; the command may still be carried out" % args.timeout)
        except OSError as error:
            fail("connection lost: %s" % error)
    if not line:
        fail("the server closed the connection without an answer")
    try:
        return json.loads(line)
    except ValueError:
        fail("the server sent something that is not JSON: %r" % line[:200])


def call(args, request):
    """Sends a request; returns its result or exits with the server's error."""
    response = exchange(args, request)
    if not response.get("ok"):
        error = response.get("error") or {}
        fail("%s (%s)" % (error.get("message", "unknown error"), error.get("code", "?")), code=1)
    return response.get("result")


def parse_value(text):
    """A value typed on the command line: JSON if it parses, else a string."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def show(value):
    """A configuration value the way it is written in a TOML file."""
    return json.dumps(value)


def size(count):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(count) < 1024.0 or unit == "TiB":
            return ("%d %s" if unit == "B" else "%.2f %s") % (count, unit)
        count /= 1024.0


def print_status(status):
    if status is None:
        print("the run has not reported its status yet")
        return
    rows = [
        ("case", "%s  (%s)" % (status["case"], status["output_dir"])),
        ("state", status["state"]),
        ("step", "%d   t = %.6g s" % (status["step"], status["time"])),
    ]
    levels = ", ".join("level %d: %d" % (i, n) for i, n in enumerate(status["cells_per_level"]))
    rows.append(("cells", "%d   %s" % (status["cells"], levels)))
    rows.append(("speed", "%.1f MLUPS" % status["mlups"]))
    memory = ["host " + size(status["memory"]["host_bytes"])]
    memory += ["GPU %d %s" % (i, size(n)) for i, n in enumerate(status["memory"]["gpu_bytes"])]
    rows.append(("memory", ", ".join(memory)))
    rows.append(("wall", "%.1f s" % status["wall_seconds"]))
    checkpoint = status.get("last_checkpoint")
    if checkpoint:
        rows.append(("checkpoint", "%s  (step %d, %s)" % (checkpoint["path"], checkpoint["step"], size(checkpoint["bytes"]))))
    else:
        rows.append(("checkpoint", "none written by this run yet"))
    if status.get("stop"):
        rows.append(("stopping", status["stop"]["reason"]))
    if status.get("extra") is not None:
        rows.append(("extra", json.dumps(status["extra"])))
    for name, text in rows:
        print("%-11s%s" % (name, text))


def command_status(args):
    result = call(args, {"cmd": "status"})
    if args.json:
        print(json.dumps(result))
    else:
        print_status(result)


def command_get(args):
    request = {"cmd": "get"}
    if args.key is not None:
        request["key"] = args.key
    result = call(args, request)
    if args.json:
        print(json.dumps(result))
    elif args.key is None:
        print(json.dumps(result["config"], indent=2))
    else:
        note = "" if result["runtime"] else "   (fixed while running)"
        print("%s = %s%s" % (result["key"], show(result["value"]), note))


def print_applied(result):
    if not result["applied"]:
        print("%s is already %s" % (result["key"], show(result["value"])))
    for change in result["applied"]:
        old = "(not set)" if change["old"] is None else show(change["old"])
        new = "(not set)" if change["new"] is None else show(change["new"])
        print("%s: %s -> %s   (step %d)" % (change["key"], old, new, result["step"]))


def command_set(args):
    result = call(args, {"cmd": "set", "key": args.key, "value": parse_value(args.value)})
    if args.json:
        print(json.dumps(result))
    else:
        print_applied(result)


def command_unset(args):
    result = call(args, {"cmd": "set", "key": args.key, "value": None})
    if args.json:
        print(json.dumps(result))
    else:
        print_applied(result)


def command_keys(args):
    result = call(args, {"cmd": "keys"})
    if args.json:
        print(json.dumps(result))
        return
    if args.all:
        for entry in result["keys"]:
            mark = "runtime" if entry["runtime"] else "fixed  "
            print("%s  %s = %s" % (mark, entry["key"], show(entry["value"])))
    else:
        width = max(len(entry["pattern"]) for entry in result["runtime"])
        for entry in result["runtime"]:
            print("%-*s  %s" % (width, entry["pattern"], entry["help"]))


def command_simple(name):
    def run(args):
        result = call(args, {"cmd": name})
        if args.json:
            print(json.dumps(result))
        elif name in ("pause", "resume"):
            print("%s at step %d" % (result["state"], result["step"]))
        elif name == "checkpoint":
            print("checkpoint %s  (step %d, %s)" % (result["path"], result["step"], size(result["bytes"])))
        elif name == "stop":
            checkpoint = result["checkpoint"]
            print("stopped (%s)" % result["detail"])
            print("checkpoint %s  (step %d, %s)" % (checkpoint["path"], checkpoint["step"], size(checkpoint["bytes"])))
        elif name == "list":
            for command in result["commands"]:
                print("%-11s%s" % (command["name"], command["help"]))
                if command["args"]:
                    print("%-11sarguments: %s" % ("", ", ".join(command["args"])))

    return run


def numbers(text, count, what):
    try:
        values = [float(part) for part in text.replace(",", " ").split()]
    except ValueError:
        values = []
    if len(values) != count:
        fail("%s needs %d numbers separated by commas, got %r" % (what, count, text))
    return values


def command_slice(args):
    request = {"cmd": "slice"}
    for key in ("name", "plane", "position", "field", "colormap", "scale", "max_side"):
        value = getattr(args, key)
        if value is not None:
            request[key] = value
    if args.pixel_size is not None:
        request["pixel_size"] = args.pixel_size
    if args.outlines:
        request["outlines"] = True
    if args.wireframe:
        request["wireframe"] = True
    if args.grid:
        request["grid"] = True
    if args.range is not None:
        request["range"] = "auto" if args.range == "auto" else numbers(args.range, 2, "--range")
    if args.window is not None:
        request["window"] = numbers(args.window, 4, "--window")
    if len(request) == 1:
        fail("slice needs --name of a configured slice, or --plane, --position and --field")
    result = call(args, request)
    if args.json:
        print(json.dumps(result))
    else:
        print("%s  (%dx%d px, range %g to %g, step %d)" % (result["path"], result["width"], result["height"], result["range"][0], result["range"][1], result["step"]))
    if args.open:
        if hasattr(os, "startfile"):
            os.startfile(result["path"])
        else:
            sys.stderr.write("lbmctl: --open works on Windows only; the image is at the path above\n")


def command_raw(args):
    try:
        request = json.loads(args.request)
    except ValueError as error:
        fail("the request is not JSON: %s" % error)
    if not isinstance(request, dict):
        fail("the request must be a JSON object")
    response = exchange(args, request)
    print(json.dumps(response))
    if not response.get("ok"):
        sys.exit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="lbmctl",
        description="Control a running lbm simulation.",
        epilog="See the top of this file, or docs/reports/io_control.md, for examples.",
    )
    parser.add_argument("--port", type=int, help="port of the control server (default: see --run-dir)")
    parser.add_argument("--run-dir", help="output directory of the run; its control.json names the port")
    parser.add_argument("--host", default="127.0.0.1", help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for an answer, 0 for no limit (default 600)")
    parser.add_argument("--json", action="store_true", help="print the result as one line of JSON")
    commands = parser.add_subparsers(dest="command", metavar="command")
    commands.required = True

    commands.add_parser("status", help="step, time, cells, speed, memory, last checkpoint").set_defaults(run=command_status)

    get = commands.add_parser("get", help="show one configuration key, or the whole configuration")
    get.add_argument("key", nargs="?")
    get.set_defaults(run=command_get)

    set_ = commands.add_parser("set", help="change a runtime key at the next step boundary")
    set_.add_argument("key")
    set_.add_argument("value", help='a number, true/false, a string, or JSON such as "[1.0, 0.0, 0.0]"')
    set_.set_defaults(run=command_set)

    unset = commands.add_parser("unset", help="put an optional runtime key back to not set")
    unset.add_argument("key")
    unset.set_defaults(run=command_unset)

    keys = commands.add_parser("keys", help="list the keys that can be changed while running")
    keys.add_argument("--all", action="store_true", help="list every key with its value")
    keys.set_defaults(run=command_keys)

    for name, text in (
        ("pause", "hold the run at the next step boundary"),
        ("resume", "continue a paused run"),
        ("stop", "write a checkpoint, then end the run"),
        ("checkpoint", "write a checkpoint now and go on"),
        ("list", "list the commands of the server"),
    ):
        commands.add_parser(name, help=text).set_defaults(run=command_simple(name))

    slice_ = commands.add_parser("slice", help="write a PNG slice now")
    slice_.add_argument("--name", help="a slice of the configuration, or the file name for a new one")
    slice_.add_argument("--plane", choices=("x", "y", "z"), help="normal of the cutting plane")
    slice_.add_argument("--position", type=float, help="coordinate of the plane along its normal")
    slice_.add_argument("--field", help="for example velocity_magnitude, velocity_x, density, level")
    slice_.add_argument("--range", help="auto, or MIN,MAX")
    slice_.add_argument("--colormap", choices=("viridis", "diverging", "grey", "rainbow"))
    slice_.add_argument("--outlines", action="store_true", help="draw the patch outlines")
    slice_.add_argument("--wireframe", action="store_true", help="draw every cell as its outline instead of filling it")
    slice_.add_argument("--grid", action="store_true", help="fill every cell and draw the grid over it in grey")
    slice_.add_argument("--pixel-size", type=float, dest="pixel_size", help="edge of a pixel in m (default: the finest cell)")
    slice_.add_argument("--scale", type=int, help="pixels per finest cell")
    slice_.add_argument("--max-side", type=int, dest="max_side", help="largest side of the plot in pixels before the pixel size is doubled (default 4096)")
    slice_.add_argument("--window", help="part of the plane: U_MIN,U_MAX,V_MIN,V_MAX")
    slice_.add_argument("--open", action="store_true", help="open the image when it is written")
    slice_.set_defaults(run=command_slice)

    raw = commands.add_parser("raw", help="send one request as JSON and print the response")
    raw.add_argument("request", help='for example \'{"cmd": "status"}\'')
    raw.set_defaults(run=command_raw)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
