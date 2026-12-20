---
name: run-page
description: Show a run of this solver as a web page (artifact) and keep it up to date - one record for every n-th step, newest first, with numbers, notes, pictures of the slice data and charts; pressing a picture opens a viewer with wheel zoom in which the bodies and the wall elements (surfels) are lines. Use it when the user wants to see, share or follow the progress or the results of a run as a page or an artifact, asks for a record of the steps with time stamps, or wants to look closely at the flow near a wall. Also "계산 기록 페이지", "중간 결과를 artifact로 보여줘", "진행 상황 페이지 만들어줘".
---

# The record page of a run

`page.py` (Python standard library only) draws the pictures with `lbm-slice` and writes the page;
you write the texts, check the page and put it into an artifact. Run everything from the root of
the repository, in Git Bash after `source tools/env.sh`.

## What it needs

- Slice data files of the run: `[[output.slice_data]]` in the case file (`docs/spec/compressible.md`
  16.10). `lbm-slice info FILE.vti` lists the fields in a file.
- `target/release/lbm-slice`: `cargo build --release -p lbm-slice`. It holds no solver kernels, so
  the build is short and can go on beside a run; set `CARGO_BUILD_JOBS=2` then.
- A view file: copy `example.toml` to a place beside the results (`runs/` is not in git), for example
  `runs/<case>/page.toml`, and set the paths, the texts, `every` and the pictures. Write the texts in
  the language of the user (`lang` = `"en"` or `"ko"` sets the fixed ones).

## Make or renew the page

```bash
python .claude/skills/run-page/page.py runs/<case>/page.toml            # draws only what is missing
```

It writes `<out>/site/index.html` and, for every record, one script that holds its pictures
(`r/<step>.js`), which the page loads when the reader comes near the record. An artifact holds 512 files and
256 MiB, so `files` refuses a page that is larger. The pictures themselves are in `<out>/pictures/<step>/`.
Everything is drawn again from the slice data, so `<out>` can be made anew at any time, except `notes.json`
(your texts) and `artifact.json` (which artifact the page is in, and what it holds).

Then:

1. **Look at it before you show it.** Serve the directory (`python -m http.server 8765 --bind 127.0.0.1
   --directory <out>/site`, in the background), open it in a browser, press a picture and zoom in to the
   wall. Stop the server afterwards. Without a browser, read a few of the pictures themselves.
2. **Write the notes** in `<out>/notes.json` and run the script again. Every entry is optional; a picture's
   text stands under its key, the `name` from the view file:

   ```json
   {"176": {"lead": "One or two sentences: what is new at this step.",
            "numbers": [["Fastest place", "318 m/s", "95 % of the speed of sound"]],
            "speed": "What to look at in this picture."}}
   ```

   Write only what you have seen in the picture or computed from the data, and say where a value comes
   from if that is not plain. `numbers` are label, value and a small line below it (may be `""`). The
   time in the run, the mean time of a step and the number of cells (with `log`) are there without you.

## Put it into an artifact

Use the artifact tool of the session that takes files from the disk (`publish_files`); read its guide first.

1. `python .claude/skills/run-page/page.py VIEW files` prints the `files` argument: what the artifact
   does not have yet, at most 250 files and 60 MiB. How many are left is on the last line (stderr).
   With the last part it may print a second line, `{"remove": [...]}`: files the page no longer uses. Give
   them as the `remove` argument of the same call.
2. The first time, give the title and an icon and no slug: that makes a new artifact, private to the
   user. Later give the slug and, as `base_version`, the version from `<out>/artifact.json`, and keep
   the same artifact: its address must not change. If the version is no longer the live one, somebody
   changed the page: read it before you replace it.
3. `python .claude/skills/run-page/page.py VIEW uploaded SLUG VERSION` with the slug and version of the
   answer. If files were left, go back to 1. `index.html` is in the last part, so the page never shows
   pictures that are not there yet.
4. Give the user the link and say in a sentence or two what is new. Only the user can share it.

Without such a tool, `<out>/site/index.html` opens from the disk as it is: give the user its path.

## While the run goes on

- Ask for or choose a pace that fits the length of a step, tell the user, and keep to it. New steps need
  only the commands above.
- Only look at the run. Do not stop, restart or slow it down for the page: the script draws with four
  threads and low priority, and it skips a file that is still being written.
- Choose `every` so that the page stays readable; a record of five pictures is about 1.2 MB, and
  an artifact holds 256 MiB.
- A chart (an entry with `chart` in the view file, see `example.toml`) is drawn from JSON files that you
  write, one for a step. Write the file of a new step before you run the script. Fixed ranges keep the
  steps comparable, and the page shows the values under the pointer.
- If you change a picture in the view file, the script draws that picture again for all steps. If the
  bodies of the case change, delete `<out>/walls.json`.

## How the viewer draws walls

The pictures show the cells only, as few pixels each as the page needs (`pixels`): more of them would only
repeat the same colour. The viewer makes a cell `scale` screen pixels large at 100 %. The outlines of the
bodies and the sections of the wall elements come from `lbm-slice walls` as coordinates (`walls.json`,
the same for all steps), and the page draws them over the picture, also over the one in the record, for the
zoom in use. Keep it so: lines drawn into the pixels of a picture turn into steps when the user zooms in.
White dots mark the ends of the elements when a cell is ten pixels or more. Where a body is thinner than the pieces the wall
elements are made of (a quarter of a cell), as at the tip of a sharp trailing edge, the run has no wall
element, and the page shows the body without a line there.

A picture with `grid = true` (field `level`, see `example.toml`) is the exception: the edges of the cells are
drawn into its pixels (`lbm-slice png --grid`), each in its cell's colour darkened, because there are far too
many of them to send as lines. They are axis-aligned and lie on pixel boundaries, so zooming makes them wider
but never stepped. Give such a picture `pixels` of 2 or more: a cell gets edges only where it is two pixels
across. The script deflates every new picture tightly (`squeeze`), which makes these edges cost little.
