# lbm

A three-dimensional lattice-Boltzmann flow solver with adaptive mesh refinement that computes on
the CPU and a CUDA GPU together. The host code is Rust; the numerical kernels are C++ compiled
twice (MSVC or GCC for the CPU, nvcc for the GPU) behind a C ABI. It runs on Windows and on Linux.

> This program was written largely with AI coding tools and is work in progress. Its results may
> be wrong, even where the tests pass: read [DISCLAIMER.md](DISCLAIMER.md) before you rely on it.

![Velocity magnitude around the RAE 2822 wing section at Mach 0.75](examples/rae2822_case10/speed.jpg)

*RAE 2822 wing section at Mach 0.75: velocity magnitude (m/s) on the mid-span plane at the end of
the run described below.*

## What is in it

- **Lattice and collision.** D3Q27 with a cumulant collision operator and a blending of the
  stress ([docs/spec/collision.md](docs/spec/collision.md)).
- **Compressible flow.** An energy equation solved by finite differences beside the lattice
  ([docs/spec/compressible.md](docs/spec/compressible.md)). Real runs compute in 64-bit
  fixed-point numbers ([docs/spec/fixedpoint.md](docs/spec/fixedpoint.md)).
- **Adaptive grid.** Cubic cells in patches of 4 × 4 × 4, refined by factors of two. The grid is
  made anew during the run from what the flow and the pressure waves need
  ([docs/spec/amr_pool.md](docs/spec/amr_pool.md)).
- **One grid on several devices.** The CPU threads and the GPU each hold a part of the same grid,
  and patches move between them so that no device waits for the other
  ([docs/spec/load_queue.md](docs/spec/load_queue.md)).
- **Walls.** Bodies come from STL files as cut cells with a closed, reconstructed surface
  ([docs/spec/wall.md](docs/spec/wall.md)). A wall model solves the boundary layer on columns of
  fine rows on the wall ([docs/spec/wall_column.md](docs/spec/wall_column.md)).
- **Turbulence.** The WALE subgrid model, Spalart-Allmaras and k-omega SST, the last two also as
  a DDES ([docs/spec/turbulence.md](docs/spec/turbulence.md)).
- **Boundaries.** Periodic faces, a far field with absorbing layers, inflow and outflow
  ([docs/spec/boundary.md](docs/spec/boundary.md)).
- **Runs.** Case files in TOML ([cases/](cases/)), restart checkpoints, slice pictures and VTK
  files, and control of a running case from another terminal (`tools/lbmctl.py`).

## Result so far: RAE 2822, AGARD AR 138 case 10

A transonic wing section: Mach 0.750, angle of attack 2.81° (the experiment's own wall
correction), Reynolds number 6.2 × 10⁶. The wing is straight, 0.25 chords wide and periodic
across the span. The finest cells are 1/1024 of the chord, and the grid held 1.3 × 10⁸ cells at
the end. The case file is
[cases/rae2822_case10_columns.toml](cases/rae2822_case10_columns.toml).

The run ended at 0.1176 s, 30 chord lengths of the free stream (1264 steps of the coarsest cells,
each of them 64 steps of the finest). The turbulence model was changed on the way: Spalart-Allmaras
to step 795, then as a DDES to step 903, k-omega SST to step 931, and SST as a DDES from there to
the end.

![Surface pressure coefficient, computed and measured](examples/rae2822_case10/cp.svg)

| | This run, step 1264 | Experiment |
| --- | --- | --- |
| Shock on the upper surface, x/c | 0.56 | about 0.57 |
| Lift coefficient | 0.697 | 0.743 |
| Drag coefficient | 0.0218 | 0.0242 |

What the comparison says, and what it does not:

- The numbers of the run are those of its last step, not means, and the flow had not settled. The
  lift fell to 0.676 at step 1133 and was still rising when the run ended
  ([history](examples/rae2822_case10/history.svg)).
- From 0.10 c to 0.50 c the pressure on the upper surface follows the taps (rms difference in Cp
  0.02). Nearer the leading edge it does not: the computed suction peak at 0.05 c is weaker than
  measured by 0.11 in Cp. Behind the shock the computed pressure is higher than measured, by 0.12
  in Cp on average between 0.65 c and 0.90 c and by 0.10 near the trailing edge.
- Over all taps the rms difference in Cp is 0.107 on the upper surface and 0.053 on the lower one.

| | |
| --- | --- |
| ![Schlieren picture of the shock](examples/rae2822_case10/schlieren.jpg) | ![Pressure](examples/rae2822_case10/pressure.jpg) |
| *Schlieren (size of the density gradient): the shock and its foot, the layers on the wing and the wake.* | *Pressure relative to the free stream (Pa).* |
| ![Refinement levels of the grid](examples/rae2822_case10/levels.jpg) | ![Speed and grid at the foot of the shock](examples/rae2822_case10/shock_foot_speed_mesh.jpg) |
| *Refinement levels 1 to 6 with the cells drawn: the finest cells lie on the wing, the shock and the near wake.* | *Speed with the cells at the foot of the shock, at 4 pixels per finest cell.* |

More pictures of this run, and of a circular cylinder, are in [examples/](examples/).

On one workstation (32 cores, one GPU with 24 GiB, 128 GiB of memory) a step of the coarsest
cells took about 200 s over the last 333 steps.

## Build and run

```bash
source tools/env.sh                       # puts cargo, nvcc and python on PATH (Git Bash on Windows)
cargo build --release -p lbm-cli          # the program is target/release/lbm
cargo test -p <crate> --release
target/release/lbm run cases/<case>.toml
```

Built without CUDA (`LBM_GPU=0`, or no CUDA Toolkit) the program computes on the CPU alone. On
Linux, or for a Linux build on Windows, the toolchain is a container: see
[docs/docker.md](docs/docker.md).

## Documents

The documents under `docs/` are written in Korean.

- [docs/DESIGN.md](docs/DESIGN.md): the design and the decisions behind it. Read it first.
- [docs/spec/](docs/spec/): what the code must compute, formula by formula.
- [docs/reports/](docs/reports/): measurements and the studies behind the decisions.
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md): working rules.
- [cases/validation/](cases/validation/): the experimental data the runs are compared with.

## License

[MIT](LICENSE), with the notes of [DISCLAIMER.md](DISCLAIMER.md). The papers and reports the
program is based on, and the experiment of the comparison above (Cook, McDonald and Firmin,
AGARD AR 138, 1979), are listed in [REFERENCES.md](REFERENCES.md).
