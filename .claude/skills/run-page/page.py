"""The record page of a run: pictures of its slice data files, one record for every n-th step, and a viewer
that draws the bodies and the wall elements over them as lines.

    python page.py VIEW.toml [--last STEP]          draw what is missing and write the page
    python page.py VIEW.toml files                  the files the artifact does not have yet, as JSON
    python page.py VIEW.toml uploaded SLUG VERSION  they are in the artifact now

SKILL.md says what goes into VIEW.toml (an example is example.toml). Paths in it are relative to the repository.
In the directory `out`: site/ is the page, notes.json the texts of the records (written by hand), and
walls.json, drawn.json and artifact.json belong to this script. Python standard library only."""
import argparse, hashlib, html, json, os, re, struct, subprocess, sys, time, tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# one call of the artifact tool takes 256 files and 64 MiB
BATCH_FILES, BATCH_BYTES = 250, 60 << 20
# the small pictures are drawn with as many pixels a cell as give this width
SMALL_WIDTH = 1000

TEXT = {
    "en": dict(
        step="Step", steps="Recorded steps", newest="Newest record", of="of {} steps", edited="page written", press=
        "Press a picture to open it large. The mouse wheel zooms, dragging moves it.", walls=
        "In the large pictures the bodies and the sections of the wall elements (surfels) are lines, not pixels, so "
        "they stay smooth at any size. Close up, white dots mark where one element ends and the next begins.",
        foot="One record every {} steps, the newest first. The times are those of the files, on the clock of the "
        "computer of the run. Each picture has the range of its own values, so the colours of two steps differ.",
        time="Time in the run", pace="One step (mean)", cells="Cells", s="{:.0f} s", big="Large picture", out="Zoom out", into=
        "Zoom in", fit="Fit", shut="Close", px="pixels", loading="loading", failed="could not be loaded"),
    "ko": dict(
        step="스텝", steps="기록한 스텝", newest="가장 새 기록", of="전체 {}스텝", edited="페이지를 고친 시각", press=
        "그림을 누르면 크게 열립니다. 마우스 휠로 확대하거나 축소하고, 끌어서 움직입니다.", walls=
        "큰 그림의 물체와 surfel(벽 요소)의 단면은 픽셀이 아니라 선으로 그려서, 확대해도 매끈하게 이어집니다. "
        "크게 확대하면 surfel 하나하나의 경계가 흰 점으로 보입니다.",
        foot="{}스텝마다 기록하며 새 기록이 위에 옵니다. 시각은 계산하는 컴퓨터의 시계로 그 스텝의 파일이 쓰인 때입니다. "
        "색의 범위는 그림마다 그 안의 최솟값과 최댓값이라 스텝마다 다릅니다.",
        time="계산 속 시간", pace="스텝 하나 (평균)", cells="셀", s="{:.0f} 초", big="큰 그림", out="축소", into="확대", fit="맞춤", shut=
        "닫기", px="픽셀", loading="불러오는 중", failed="불러오지 못했습니다"),
}


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


class View:
    def __init__(self, path):
        v = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        self.title, self.about, self.search = v["title"], v.get("about", []), v.get("search", v["title"])
        self.lang, self.every, self.steps = v.get("lang", "en"), v.get("every", 1), v.get("steps")
        self.data, self.name = ROOT / v["data"], v["name"]
        self.case = ROOT / v["case"] if "case" in v else None
        self.log = ROOT / v["log"] if "log" in v else None
        self.out = ROOT / v["out"]
        self.site = self.out / "site"
        self.pictures = v["picture"]
        self.text = TEXT[self.lang]
        for p in self.pictures:
            p.setdefault("label", p["field"])
            p.setdefault("scale", 4)

    def file(self, step):
        return self.data / f"{self.name}_{step:08d}.vti"

    def dir(self, step):
        return self.site / "r" / f"{step:04d}"


def head_of(path):
    """Pixels across, size of a pixel (m) and time (s) of a slice data file."""
    with open(path, "rb") as f:
        head = f.read(65536).decode("ascii", "replace")
    one = lambda pattern: re.search(pattern, head).group(1)
    time_s = re.search(r'Name="TimeValue"[^>]*>([^<]+)<', head)
    extent, spacing = one(r'WholeExtent="([^"]+)"').split(), one(r'Spacing="([^"]+)"').split()
    return int(extent[1]), float(spacing[0]), float(time_s.group(1)) if time_s else None


def slice_tool(*args):
    """Runs lbm-slice with few threads and behind other programs: a run may be going on."""
    tool = ROOT / "target" / "release" / ("lbm-slice.exe" if os.name == "nt" else "lbm-slice")
    if not tool.exists():
        sys.exit(f"{tool} is missing: cargo build --release -p lbm-slice")
    env = {"RAYON_NUM_THREADS": "4", **os.environ}
    behind = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {"preexec_fn": lambda: os.nice(10)}
    done = subprocess.run([str(tool), *map(str, args)], capture_output=True, encoding="utf-8", env=env, **behind)
    if done.returncode:
        sys.exit(f"lbm-slice {args[0]}: {done.stderr.strip()}")
    return done.stdout


def draw(view, last):
    """Draws the pictures that are missing or were drawn with other settings; the steps of the page."""
    steps = []
    for path in sorted(view.data.glob(f"{view.name}_*.vti")):
        step = int(path.stem[len(view.name) + 1 :])
        # the newest file may still be being written
        if step % view.every == 0 and (last is None or step <= last) and time.time() - path.stat().st_mtime > 5:
            steps.append(step)
    if not steps:
        sys.exit(f"no slice data for the page in {view.data}")
    if view.case and not (view.out / "walls.json").exists():
        slice_tool("walls", "--case", view.case, "--out", view.out / "walls.json", view.file(steps[0]))
    width, pixel, _ = head_of(view.file(steps[0]))
    # what each picture was drawn with, and where the plot lies in it
    record = read_json(view.out / "drawn.json", {})
    tmp = view.out / "tmp"
    for p in view.pictures:
        window = p.get("window")
        across = round((window[1] - window[0]) / pixel) if window else width
        small = p.get("small", max(1, -(-SMALL_WIDTH // across)))
        options = ["--field", p["field"], "--colormap", p.get("colormap", "rainbow")]
        options += ["--window", ",".join(map(str, window))] if window else []
        options += ["--range", ",".join(map(str, p["range"]))] if "range" in p else []
        body = ["--case", str(view.case)] if view.case else []
        # the large one shows the cells only: the viewer draws the bodies over them
        for name, how in ((p["name"], ["--scale", str(small), *body]), (f"{p['name']}_x{p['scale']}", ["--scale", str(p["scale"])])):
            how = options + how
            new = [s for s in steps if record.get(f"{s}/{name}", {}).get("how") != how or not (view.dir(s) / f"{name}.png").exists()]
            if not new:
                continue
            tmp.mkdir(parents=True, exist_ok=True)
            # a command line holds only so many paths
            for part in (new[i : i + 100] for i in range(0, len(new), 100)):
                told = slice_tool("png", *how, "--out", tmp, *(view.file(s) for s in part))
                for step, line in zip(part, told.splitlines(), strict=True):
                    view.dir(step).mkdir(parents=True, exist_ok=True)
                    os.replace(tmp / f"{view.file(step).stem}_{p['field']}.png", view.dir(step) / f"{name}.png")
                    plot = line.split(", plot ")[1].replace(" of ", " ")
                    record[f"{step}/{name}"] = {"how": how, "plot": plot}
                write_json(view.out / "drawn.json", record)
            print(f"drew {name} of {len(new)} steps, {new[0]} to {new[-1]}")
    return steps, record


def pace_of(view, step):
    """Mean wall time of a step before `step`, from the times of the files; a stop of the run is left out."""
    found = [(s, view.file(s).stat().st_mtime) for s in range(max(0, step - view.every), step + 1) if view.file(s).exists()]
    each = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(found, found[1:])]
    if not each:
        return None
    middle = sorted(each)[len(each) // 2]
    kept = [t for t in each if 0 < t < 5 * middle]
    return sum(kept) / len(kept) if kept else None


def lines_of(lines, cell):
    """Lines in thousandths of a cell: the first point, then the steps from point to point."""
    out = []
    for line in lines:
        q = [round(x / cell * 1000) for x in line]
        out.append(q[:2] + [q[i] - q[i - 2] for i in range(2, len(q))])
    return out


def png_size(path):
    with open(path, "rb") as f:
        return struct.unpack(">II", f.read(24)[16:24])


def build(view, steps, drawn):
    t, esc = view.text, html.escape
    notes = read_json(view.out / "notes.json", {})
    steps = sorted(steps, reverse=True)
    log = view.log.read_text(encoding="utf-8", errors="replace") if view.log and view.log.exists() else ""
    grids = [(int(a), int(b), int(c)) for a, b, c in re.findall(r"^regrid \d+ after step (\d+):.*?cells (\d+) -> (\d+)", log, re.M)]
    when = lambda at, form: time.strftime(form, time.localtime(at))
    records, nav = [], []
    for s in steps:
        at, note = view.file(s).stat().st_mtime, notes.get(str(s), {})
        _, _, run_time = head_of(view.file(s))
        pace = pace_of(view, s)
        cells = next((c for g, _, c in reversed(grids) if g <= s), grids[0][1] if grids else None)
        tiles = [(t["time"], f"{run_time * 1e3:.4g} ms", "")] if run_time is not None else []
        tiles += [(a, b, c) for a, b, c in note.get("numbers", [])]
        tiles += [(t["pace"], t["s"].format(pace), "")] if pace else []
        tiles += [(t["cells"], f"{cells:,}", "")] if cells else []
        figures = []
        for p in view.pictures:
            small, large = f"{p['name']}.png", f"{p['name']}_x{p['scale']}.png"
            (w, h), (bw, bh) = png_size(view.dir(s) / small), png_size(view.dir(s) / large)
            label, text, at_r = esc(p["label"]), note.get(p["name"], ""), f"r/{s:04d}"
            figures.append(
                f'<figure><button type="button" data-big="{at_r}/{large}" data-size="{bw} × {bh}" data-plot="{drawn[f"{s}/{large[:-4]}"]["plot"]}">'
                f'<img src="{at_r}/{small}" width="{w}" height="{h}" alt="{label}, {t["step"]} {s}" loading="{"eager" if s == steps[0] else "lazy"}"></button>'
                f'<figcaption><b>{label}</b><time>{t["step"]} {s} · {when(at, "%m-%d %H:%M")}</time>{f"<span>{esc(text)}</span>" if text else ""}</figcaption></figure>')
        numbers = "".join(f"<div><dt>{esc(a)}</dt><dd>{esc(b)}{f'<small>{esc(c)}</small>' if c else ''}</dd></div>" for a, b, c in tiles)
        records.append(
            f'<article id="s{s}"><h2>{t["step"]} {s}<time datetime="{when(at, "%Y-%m-%dT%H:%M:%S%z")}">{when(at, "%Y-%m-%d %H:%M:%S")}</time></h2>'
            f'{f"<p>{esc(note["lead"])}</p>" if "lead" in note else ""}<dl>{numbers}</dl><section class="figs">{"".join(figures)}</section></article>')
        nav.append(f'<a href="#s{s}"><b>{s}</b><span>{when(at, "%H:%M")}</span></a>')
    walls = read_json(view.out / "walls.json", {"cell": 0, "bodies": [], "surfels": []}) if view.case else {"cell": 0, "bodies": [], "surfels": []}
    cell = walls["cell"]
    newest = f'{t["newest"]} <b>{t["step"]} {steps[0]}, {when(view.file(steps[0]).stat().st_mtime, "%Y-%m-%d %H:%M")}</b>'
    newest += f' ({t["of"].format(view.steps)})' if view.steps else ""
    about = [*view.about, t["press"], *([t["walls"]] if view.case else [])]
    fill = {
        "LANG": view.lang, "TITLE": esc(view.title), "SEARCH": esc(view.search),
        "ABOUT": "".join(f"<p>{esc(a)}</p>" for a in about) + f'<p>{newest} · {t["edited"]} <b>{when(time.time(), "%Y-%m-%d %H:%M")}</b></p>',
        "STEPS": t["steps"], "NAV": "".join(nav), "RECORDS": "".join(records), "FOOT": esc(t["foot"].format(view.every)),
        "WALLS": json.dumps({"cell": cell, **{k: lines_of(walls[k], cell) for k in ("bodies", "surfels")}}, separators=(",", ":")),
        "WORDS": json.dumps({k: t[k] for k in ("px", "loading", "failed")}, ensure_ascii=False),
        **{k.upper(): t[k] for k in ("big", "out", "into", "fit", "shut")},
    }
    page = re.sub(r"@@([A-Z]+)@@", lambda m: fill[m.group(1)], (HERE / "page.html").read_text(encoding="utf-8"))
    (view.site / "index.html").write_text(page, encoding="utf-8")
    print(f"{view.site / 'index.html'}: {len(steps)} records, the newest is step {steps[0]}")


def files(view):
    """Prints the next files to send (`files` of the artifact tool); index.html is in the last part."""
    state = read_json(view.out / "artifact.json", {"files": {}})
    changed, size = {}, 0
    paths = sorted((p for p in view.site.rglob("*") if p.is_file()), key=lambda p: (p.name == "index.html", p.as_posix()))
    left = 0
    for path in paths:
        name, data = path.relative_to(view.site).as_posix(), path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if state["files"].get(name) == digest:
            continue
        if left or len(changed) == BATCH_FILES or size + len(data) > BATCH_BYTES:
            left += 1
            continue
        changed[name], size = digest, size + len(data)
    state["sending"] = changed
    write_json(view.out / "artifact.json", state)
    print(json.dumps([{"as": n, "path": (view.site / n).as_posix()} for n in changed]))
    print(f"{len(changed)} files, {size / 2**20:.1f} MiB; {left} more after these; artifact {state.get('slug', 'not made yet')}, version {state.get('version', '-')}", file=sys.stderr)


def uploaded(view, slug, version):
    state = read_json(view.out / "artifact.json", {"files": {}})
    state["files"].update(state.pop("sending", {}))
    write_json(view.out / "artifact.json", {**state, "slug": slug, "version": version})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("view")
    a.add_argument("what", nargs="*", help="files, or uploaded SLUG VERSION")
    a.add_argument("--last", type=int)
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    view = View(args.view)
    view.site.mkdir(parents=True, exist_ok=True)
    match args.what:
        case []:
            build(view, *draw(view, args.last))
        case ["files"]:
            files(view)
        case ["uploaded", slug, version]:
            uploaded(view, slug, version)
        case _:
            a.error(f"unknown command {' '.join(args.what)}")


main()
