"""The record page of a run: pictures of its slice data files, one record for every n-th step, and a viewer
that draws the bodies and the wall elements over them as lines.

    python page.py VIEW.toml [--last STEP]          draw what is missing and write the page
    python page.py VIEW.toml files                  the files the artifact does not have yet, as JSON
    python page.py VIEW.toml uploaded SLUG VERSION  they are in the artifact now

SKILL.md says what goes into VIEW.toml (an example is example.toml). Paths in it are relative to the repository.
In the directory `out`: site/ is the page, pictures/ its pictures one by one, notes.json the texts of the records
(written by hand), and walls.json, drawn.json and artifact.json belong to this script. Python standard library only."""
import argparse, base64, hashlib, html, json, math, os, re, struct, subprocess, sys, time, tomllib, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# one call of the artifact tool takes 256 files and 64 MiB
BATCH_FILES, BATCH_BYTES = 250, 60 << 20
# and an artifact holds 512 files and 256 MiB, so a record is one file, and its pictures have no more pixels than
# they need: the viewer makes the cells larger
ARTIFACT_FILES, ARTIFACT_BYTES = 512, 256 << 20
# the pictures are drawn with as many pixels a cell as give this width
WIDTH = 1000
# a chart: its size, the margins of the plot (left, top, right, bottom) and the colours of the series, in this order
CHART, MARGIN = (720, 507), (62, 44, 18, 50)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]

TEXT = {
    "en": dict(
        step="Step", steps="Recorded steps", newest="Newest record", of="of {} steps", edited="page written", press=
        "Press a picture to open it large. The mouse wheel zooms, dragging moves it.", walls=
        "In the large pictures the bodies and the sections of the wall elements (surfels) are lines, not pixels, so "
        "they stay smooth at any size. Close up, white dots mark where one element ends and the next begins.",
        foot="One record every {} steps, the newest first. The times are those of the files, on the clock of the "
        "computer of the run. Each picture has the range of its own values, so the colours of two steps differ.",
        time="Time in the run", pace="One step (mean)", cells="Cells", s="{:.0f} s", big="Large picture", out="Zoom out", into=
        "Zoom in", fit="Fit", shut="Close", size="{} × {} cells of the finest level", loading="loading", failed="could not be loaded",
        point="Point at the chart to read the values."),
    "ko": dict(
        step="스텝", steps="기록한 스텝", newest="가장 새 기록", of="전체 {}스텝", edited="페이지를 고친 시각", press=
        "그림을 누르면 크게 열립니다. 마우스 휠로 확대하거나 축소하고, 끌어서 움직입니다.", walls=
        "큰 그림의 물체와 surfel(벽 요소)의 단면은 픽셀이 아니라 선으로 그려서, 확대해도 매끈하게 이어집니다. "
        "크게 확대하면 surfel 하나하나의 경계가 흰 점으로 보입니다.",
        foot="{}스텝마다 기록하며 새 기록이 위에 옵니다. 시각은 계산하는 컴퓨터의 시계로 그 스텝의 파일이 쓰인 때입니다. "
        "색의 범위는 그림마다 그 안의 최솟값과 최댓값이라 스텝마다 다릅니다.",
        time="계산 속 시간", pace="스텝 하나 (평균)", cells="셀", s="{:.0f} 초", big="큰 그림", out="축소", into="확대", fit="맞춤", shut=
        "닫기", size="가장 작은 셀로 {} × {}", loading="불러오는 중", failed="불러오지 못했습니다",
        point="그림 위에 올리면 값이 나옵니다."),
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
            p.setdefault("label", p.get("field", p["name"]))
            p.setdefault("scale", 4)

    def file(self, step):
        return self.data / f"{self.name}_{step:08d}.vti"

    def dir(self, step):
        return self.out / "pictures" / f"{step:04d}"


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
        if "chart" in p:
            continue
        window = p.get("window")
        across = round((window[1] - window[0]) / pixel) if window else width
        p["pixels"] = p.get("pixels", max(1, -(-WIDTH // across)))
        options = ["--field", p["field"], "--colormap", p.get("colormap", "rainbow")]
        options += ["--window", ",".join(map(str, window))] if window else []
        options += ["--range", ",".join(map(str, p["range"]))] if "range" in p else []
        # the edges of the cells, from the levels in the file and the domain of the case
        if p.get("grid"):
            if not view.case:
                sys.exit(f"picture {p['name']}: grid = true needs the case of the view")
            options += ["--grid", str(view.case)]
        # the cells only: the page draws the bodies over them
        name, how = p["name"], [*options, "--scale", str(p["pixels"])]
        new = [s for s in steps if record.get(f"{s}/{name}", {}).get("how") != how or not (view.dir(s) / f"{name}.png").exists()]
        # a command line holds only so many paths
        for part in (new[i : i + 100] for i in range(0, len(new), 100)):
            tmp.mkdir(parents=True, exist_ok=True)
            told = slice_tool("png", *how, "--out", tmp, *(view.file(s) for s in part))
            for step, line in zip(part, told.splitlines(), strict=True):
                view.dir(step).mkdir(parents=True, exist_ok=True)
                os.replace(tmp / f"{view.file(step).stem}_{p['field']}.png", view.dir(step) / f"{name}.png")
                squeeze(view.dir(step) / f"{name}.png")
                record[f"{step}/{name}"] = {"how": how, "plot": line.split(", plot ")[1].replace(" of ", " ")}
            write_json(view.out / "drawn.json", record)
        if new:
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


def squeeze(path):
    """Writes the PNG at `path` again with its image data deflated as tightly as zlib can: lbm-slice compresses
    for speed, and drawn cell edges or flat colours then take tens of times the bytes they need. The pixels
    stay the same."""
    data, at, kept, image = path.read_bytes(), 8, [], b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        if kind == b"IDAT":
            image += data[at + 8 : at + 8 + size]
            if not kept or kept[-1] is not None:
                kept.append(None)  # where the image data goes
        else:
            kept.append(data[at : at + 12 + size])
        at += 12 + size
    packed = zlib.compress(zlib.decompress(image), 9)
    chunk = struct.pack(">I", len(packed)) + b"IDAT" + packed + struct.pack(">I", zlib.crc32(b"IDAT" + packed))
    out = data[:8] + b"".join(chunk if c is None else c for c in kept)
    if len(out) < len(data):
        path.write_bytes(out)


def pack(path, pictures):
    """Writes pictures into a script that hands them to the page: a page opened from the disk may load scripts
    but not read files."""
    if not path.exists() or path.stat().st_mtime < max(p.stat().st_mtime for p in pictures):
        kind = {".png": "png", ".svg": "svg+xml"}
        one = {p.name: f"data:image/{kind[p.suffix]};base64,{base64.b64encode(p.read_bytes()).decode()}" for p in pictures}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"pictures({json.dumps(path.stem)}, {json.dumps(one, indent=0)});\n", encoding="utf-8")


def png_size(path):
    with open(path, "rb") as f:
        return struct.unpack(">II", f.read(24)[16:24])


def ticks(a, b):
    """About six round values between a and b, with the decimals they need."""
    lo, hi = min(a, b), max(a, b)
    power = 10 ** math.floor(math.log10((hi - lo) / 6))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= (hi - lo) / 8)
    places = max(0, -math.floor(math.log10(step) + 1e-9))
    return [f"{i * step:.{places}f}" for i in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]


def chart(view, p, step):
    """The chart of a step as an SVG picture, and what the page needs to read values from it; None without data."""
    path = ROOT / p["chart"].format(step=step)
    if not path.exists():
        return None
    data, esc = read_json(path, {}), html.escape
    series = data["series"]
    if len(series) > len(SERIES):
        sys.exit(f"{path}: a chart takes {len(SERIES)} series at most")
    (w, h), (left, top, right, bottom) = CHART, MARGIN
    (x0, x1), (y0, y1) = p["x_range"], p["y_range"]
    wide, high = w - left - right, h - top - bottom
    px = lambda x: round(left + (x - x0) / (x1 - x0) * wide, 1)
    py = lambda y: round(top + (y1 - y) / (y1 - y0) * high, 1)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * w}" height="{2 * h}" viewBox="0 0 {w} {h}" '
           'font-family="\'Malgun Gothic\',\'Noto Sans KR\',sans-serif" font-size="15" fill="#46545a">'
           f'<clipPath id="c"><rect x="{left}" y="{top}" width="{wide}" height="{high}"/></clipPath><rect width="{w}" height="{h}" fill="#fff"/>']
    for v in ticks(y0, y1):
        out.append(f'<path d="M{left} {py(float(v))}h{wide}" stroke="{"#aab4b8" if float(v) == 0 else "#e3e8ea"}"/>'
                   f'<text x="{left - 8}" y="{py(float(v)) + 5}" text-anchor="end">{v.replace("-", "−")}</text>')
    for v in ticks(x0, x1):
        out.append(f'<path d="M{px(float(v))} {h - bottom}v5" stroke="#aab4b8"/><text x="{px(float(v))}" y="{h - bottom + 21}" text-anchor="middle">{v.replace("-", "−")}</text>')
    out.append(f'<text x="{left + wide / 2}" y="{h - 8}" text-anchor="middle">{esc(p["x"])}</text><text x="10" y="{top + 5}">{esc(p["y"])}</text>')
    for at, label in data.get("levels", []):
        out.append(f'<path d="M{left} {py(at)}h{wide}" stroke="#7b888d" stroke-dasharray="5 5"/><text x="{w - right - 4}" y="{py(at) - 6}" text-anchor="end">{esc(label)}</text>')
    key, read = left, []
    for one, colour in zip(series, SERIES):
        line, points = one.get("line", []), one.get("points", [])
        out.append(f'<g clip-path="url(#c)" fill="none" stroke="{colour}">')
        out += [f'<circle cx="{px(x)}" cy="{py(y)}" r="4" stroke-width="1.75"/>' for x, y in points]
        out.append(f'<polyline points="{" ".join(f"{px(x)},{py(y)}" for x, y in line)}" stroke-width="2" stroke-linejoin="round"/></g>')
        out.append(f'<g fill="none" stroke="{colour}" stroke-width="2"><path d="M{key} 20h22"/>{f"""<circle cx="{key + 34}" cy="20" r="4"/>""" if points else ""}</g>'
                   f'<text x="{key + 46}" y="25" fill="#1b2529">{esc(one["label"])}</text>')
        key += 46 + 15 * len(one["label"]) + 24
        # the values at the points, with the line's nearest one; without points those of the line
        near = lambda x: min(line, key=lambda q: abs(q[0] - x))[1] if line else None
        rows = [[x, near(x), y] for x, y in points] or [[x, y, None] for x, y in line[:: max(1, len(line) // 100)]]
        read.append([one["label"], [[round(v, 3) if v is not None else None for v in r] for r in rows]])
    out.append(f'<text x="{key}" y="25">{esc(p.get("legend", ""))}</text><text x="{w - right}" y="25" text-anchor="end">{view.text["step"]} {step}</text></svg>')
    # fractions of the picture, the range of x, the names of x, the line and the points
    return "".join(out), {"box": [left / w, wide / w, top / h, high / h], "x": [x0, x1], "names": [p["x"], *p.get("names", ["", ""])], "series": read}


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
        figures, shown = [], []
        for p in view.pictures:
            label, text = esc(p["label"]), note.get(p["name"], "")
            if "chart" in p:
                made = chart(view, p, s)
                if not made:
                    continue
                file, over = view.dir(s) / f"{p['name']}.svg", ""
                view.dir(s).mkdir(parents=True, exist_ok=True)
                if not file.exists() or file.read_text(encoding="utf-8") != made[0]:
                    file.write_text(made[0], encoding="utf-8")
                (w, h), value = CHART, f'<output>{t["point"]}</output>'
                facts = f'data-chart="{esc(json.dumps(made[1], ensure_ascii=False, separators=(",", ":")))}"'
            else:
                file, value = view.dir(s) / f"{p['name']}.png", ""
                (w, h), plot = png_size(file), drawn[f"{s}/{p['name']}"]["plot"]
                x, y, wide, high, u0, u1, v0, v1 = map(float, plot.split())
                size = t["size"].format(round(wide / p["pixels"]), round(high / p["pixels"]))
                facts = f'data-size="{size}" data-plot="{plot}" data-full="{p["scale"] / p["pixels"]:g}"'
                over = (f'<svg viewBox="0 0 {w} {h}" aria-hidden="true"><svg x="{x:g}" y="{y:g}" width="{wide:g}" height="{high:g}" preserveAspectRatio="none" '
                        f'viewBox="{u0:g} {-v1:g} {u1 - u0:g} {v1 - v0:g}"><use href="#bodies"/></svg></svg>') if view.case else ""
            shown.append(file)
            figures.append(
                f'<figure><button type="button" {facts}>'
                f'<img data-name="{file.name}" style="aspect-ratio:{w}/{h}" alt="{label}, {t["step"]} {s}">{over}</button>'
                f'<figcaption><b>{label}</b><time>{t["step"]} {s} · {when(at, "%m-%d %H:%M")}</time>{value}{f"<span>{esc(text)}</span>" if text else ""}</figcaption></figure>')
        pack(view.site / "r" / f"{s:04d}.js", shown)
        numbers = "".join(f"<div><dt>{esc(a)}</dt><dd>{esc(b)}{f'<small>{esc(c)}</small>' if c else ''}</dd></div>" for a, b, c in tiles)
        records.append(
            f'<article id="s{s}" data-pack="{s:04d}"><h2>{t["step"]} {s}<time datetime="{when(at, "%Y-%m-%dT%H:%M:%S%z")}">{when(at, "%Y-%m-%d %H:%M:%S")}</time></h2>'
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
        "WORDS": json.dumps({k: t[k] for k in ("loading", "failed", "point")}, ensure_ascii=False),
        **{k.upper(): t[k] for k in ("big", "out", "into", "fit", "shut")},
    }
    page = re.sub(r"@@([A-Z]+)@@", lambda m: fill[m.group(1)], (HERE / "page.html").read_text(encoding="utf-8"))
    (view.site / "index.html").write_text(page, encoding="utf-8")
    print(f"{view.site / 'index.html'}: {len(steps)} records, the newest is step {steps[0]}")


def files(view):
    """Prints the next files to send (`files` of the artifact tool) and, with the last part, those to take away
    (`remove`); index.html is in the last part."""
    state = read_json(view.out / "artifact.json", {"files": {}})
    changed, size = {}, 0
    paths = sorted((p for p in view.site.rglob("*") if p.is_file()), key=lambda p: (p.name == "index.html", p.as_posix()))
    total = sum(p.stat().st_size for p in paths)
    if len(paths) > ARTIFACT_FILES or total > ARTIFACT_BYTES:
        sys.exit(f"{len(paths)} files, {total / 2**20:.0f} MiB, but an artifact holds {ARTIFACT_FILES} and "
                 f"{ARTIFACT_BYTES >> 20} MiB: set a larger `every` in the view file, or fewer pictures")
    left, here = 0, {p.relative_to(view.site).as_posix() for p in paths}
    for path in paths:
        name, data = path.relative_to(view.site).as_posix(), path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if state["files"].get(name) == digest:
            continue
        if left or len(changed) == BATCH_FILES or size + len(data) > BATCH_BYTES:
            left += 1
            continue
        changed[name], size = digest, size + len(data)
    gone = [] if left else [n for n in state["files"] if n not in here][:BATCH_FILES]
    state["sending"], state["removing"] = changed, gone
    write_json(view.out / "artifact.json", state)
    print(json.dumps([{"as": n, "path": (view.site / n).as_posix()} for n in changed]))
    if gone:
        print(json.dumps({"remove": gone}))
    print(f"{len(changed)} files, {size / 2**20:.1f} MiB; {left} more after these; artifact {state.get('slug', 'not made yet')}, version {state.get('version', '-')}", file=sys.stderr)


def uploaded(view, slug, version):
    state = read_json(view.out / "artifact.json", {"files": {}})
    state["files"].update(state.pop("sending", {}))
    for name in state.pop("removing", []):
        del state["files"][name]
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
