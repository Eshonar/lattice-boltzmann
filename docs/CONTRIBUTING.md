# Working rules

These apply to everyone editing this repository, including subagents working in parallel.

## Environment

- Windows 11, Git Bash. Start every shell command with `source tools/env.sh`.
- Toolchain: Rust stable (1.100), MSVC 14.44 (VS 2022 Build Tools), CUDA Toolkit 13.5,
  Python 3.12 (standard library only: do not `pip install` anything).
- GPU: RTX 3090 24 GB (sm_86). CPU: Threadripper 3970X, 32 cores / 64 threads (AVX2, no AVX-512).
  128 GB RAM. Other agents share the GPU and the CPU: keep benchmarks short and say in your
  report when a timing may have been disturbed by other load.
- Linux builds use the containers of `docker/` instead (`docs/docker.md`): run a command as
  `tools/docker.sh <linux|windows> <command...>`. They carry the same Rust and Python versions
  and GCC 13; build output goes to `target-docker-<linux|windows>/`.

## Parallel work

- Several agents work in the same checkout at once. Edit only the paths assigned to you.
  If you need a change elsewhere (for example a new constant in `lbm-core`), do not make it:
  describe it in your report.
- Build only your own crates: `cargo build -p <crate>`, `cargo test -p <crate> --release`.
- Use your own target directory so builds do not block each other:
  `export CARGO_TARGET_DIR=J:/workspace/lbm/target-<your-name>`.
- Never leave a `Cargo.toml` in a state that does not parse: a broken manifest breaks every
  other agent's build.
- Do not create git commits, branches or stashes.

## Code

- Rust edition 2024. Run `cargo fmt` on your crates and keep `cargo clippy -p <crate>` free of
  warnings you introduced.
- Comments and identifiers in English. A comment states what the code does or why; no
  narration of how you got there.
- Prefer pure-Rust dependencies. Avoid crates that need a C library other than what the
  workspace already builds.
- No `unwrap()` on I/O or user input in library code: return errors (`thiserror` is fine).
- Numerical tests print the measured value and the tolerance, so a failure is diagnosable from
  the log alone.

## Specifications

- `docs/spec/*.md` are normative. If you believe a formula is wrong, keep your implementation
  faithful to the spec where you can, and report the discrepancy with a minimal reproduction.
  `tools/check_collision_spec.py` is an executable copy of the collision spec that has been
  checked; use it to generate reference numbers.

## Report format

End with a report containing:
1. what you built (files, public API in a few lines),
2. test results with the actual numbers,
3. anything that does not work or was left out, stated plainly,
4. deviations from the spec or the design and why,
5. changes you need from other crates.
