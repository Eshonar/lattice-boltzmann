# lbm

CUDA-accelerated 3D lattice-Boltzmann solver for Windows. Host code is Rust; numerical
kernels are C++ compiled twice (MSVC for CPU, nvcc for GPU) behind a C ABI.

Read `docs/DESIGN.md` first, then `docs/spec/collision.md` and `docs/spec/layout.md`.
Working rules for contributors and subagents are in `docs/CONTRIBUTING.md`.

## Build and test

```bash
source tools/env.sh                      # puts cargo, nvcc and python on PATH (Git Bash)
cargo test -p <crate> --release
python tools/check_collision_spec.py     # checks the collision spec itself
```

On Linux, or for a Linux build on Windows, the toolchain is a container (`docs/docker.md`):

```bash
tools/docker.sh linux cargo test -p <crate> --release     # CPU-only image
tools/docker.sh windows cargo test -p <crate> --release   # CUDA image, Docker Desktop (WSL 2)
```

## Rules

- Do not create git commits; the user commits.
- Code, comments and identifiers are in English. Documents under `docs/` that the user reads
  are in Korean.
- If a formula in `docs/spec/` looks wrong, do not silently change the code or the spec:
  report it with evidence.
- CPU and GPU builds of the kernels must stay bit-identical in fp64 (GPU FMA contraction is
  off by default).
