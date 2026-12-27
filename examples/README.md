# Example pictures

Pictures and charts of runs of this program. The pictures are the slice pictures the runs wrote
themselves (`[[output.slice]]` in the case files), on the plane in the middle of the span, scaled
down or cut out and saved as JPEG. Where a picture has a colour bar, the colours run from the
smallest to the largest value in its window, blue to red. Bodies are drawn in grey.

The results may be wrong: see [DISCLAIMER.md](../DISCLAIMER.md).

## RAE 2822, AGARD AR 138 case 10

Folder [rae2822_case10/](rae2822_case10/), case file
[cases/rae2822_case10_columns.toml](../cases/rae2822_case10_columns.toml): Mach 0.750, angle of
attack 2.81°, Reynolds number 6.2 × 10⁶, finest cells 1/1024 of the chord, k-omega SST as a DDES
over the last 333 steps, wall columns on the wing. Unless a caption says otherwise the pictures
show the last step of the run, 1264 (0.1176 s, 30 chord lengths of the free stream). The
[README](../README.md) compares the run with the experiment.

### Charts

![Surface pressure coefficient, computed and measured](rae2822_case10/cp.svg)

*Pressure coefficient on the wing against the pressure taps of the experiment. The computed
values are those of the cells at the wall on the mid-span plane, as means over 1/400 of the
chord; the numbers are in [cp_step1264.csv](rae2822_case10/cp_step1264.csv).*

![Lift and drag coefficients over the steps of the run](rae2822_case10/history.svg)

*Lift and drag over the whole run, with the turbulence model of each stretch. The free stream is
brought up to speed over the first 211 steps. The values had not settled when the run ended.*

### The wing

| | |
| --- | --- |
| ![Velocity magnitude](rae2822_case10/speed.jpg) | ![Velocity magnitude with the cells](rae2822_case10/speed_mesh.jpg) |
| *Velocity magnitude, 0.3 to 410.5 m/s (free stream 255.2 m/s).* | *The same with the edges of the cells in grey.* |
| ![Schlieren](rae2822_case10/schlieren.jpg) | ![Pressure](rae2822_case10/pressure.jpg) |
| *Schlieren, the size of the density gradient over the density: 0 to 110.9 per metre.* | *Pressure relative to the free stream, −53.8 to 44.0 kPa.* |
| ![Vorticity](rae2822_case10/vorticity.jpg) | ![Eddy viscosity](rae2822_case10/eddy_viscosity.jpg) |
| *Vorticity across the span, −63 800 to 47 100 per second.* | *Eddy viscosity of the turbulence model, up to 0.061 m²/s (1474 times the viscosity of the air).* |

### The grid

| | |
| --- | --- |
| ![Refinement levels around the wing](rae2822_case10/levels.jpg) | ![Refinement levels of the wing and its wake](rae2822_case10/levels_near_field.jpg) |
| *Refinement levels around the wing, 1 (blue) to 6 (red), with the cells drawn. Cells of level 6 are 1/1024 of the chord; each level below is twice as coarse.* | *Levels 0 to 6 from 1.5 chords ahead of the leading edge to 5.3 chords behind the trailing edge, at step 1240: the grid follows the shock and the wake.* |
| ![Refinement levels at the leading edge](rae2822_case10/levels_leading_edge.jpg) | ![Refinement levels at the trailing edge](rae2822_case10/levels_trailing_edge.jpg) |
| *Levels at the leading edge, a window of a quarter chord.* | *Levels at the trailing edge, a window of a quarter chord.* |

### Close views

These are cut out of the pictures above at their own scale, 4 pixels per finest cell, so they
have no colour bar: the colours are those of the whole picture of the same field.

| | |
| --- | --- |
| ![Schlieren at the foot of the shock](rae2822_case10/shock_foot_schlieren.jpg) | ![Speed and cells at the foot of the shock](rae2822_case10/shock_foot_speed_mesh.jpg) |
| *Schlieren at the foot of the shock, near 0.56 of the chord.* | *Velocity magnitude there, with the cells: the layer on the wall thickens behind the shock.* |
| ![Eddy viscosity and cells at the foot of the shock](rae2822_case10/shock_foot_eddy_viscosity_mesh.jpg) | ![Speed and cells at the leading edge](rae2822_case10/leading_edge_speed_mesh.jpg) |
| *Eddy viscosity at the foot of the shock, with the cells.* | *Velocity magnitude at the leading edge, with the cells: the stagnation point and the flow speeding up over the nose.* |
| ![Speed and cells at the trailing edge](rae2822_case10/trailing_edge_speed_mesh.jpg) | ![Vorticity in the near wake](rae2822_case10/wake_vorticity.jpg) |
| *Velocity magnitude at the trailing edge, with the cells.* | *Vorticity from 0.8 of the chord to half a chord behind the trailing edge (scaled to 0.73 of the picture): the wake starts to roll up.* |

## Circular cylinder at a Reynolds number of 3.6 × 10⁶

Folder [cylinder_re3p6e6/](cylinder_re3p6e6/), case file
[cases/cylinder_re3p6e6.toml](../cases/cylinder_re3p6e6.toml): Mach 0.3, span of half a
diameter, Spalart-Allmaras as a DDES, finest cells 1/256 of the diameter. Step 1280 (0.238 s).

**This run does not match the experiments.** The boundary layer, about two cells thick, left the
wall too late (142° to 150° from the front), and the drag coefficient stayed near 0.1, several
times below the measured values at this Reynolds number (the case file names the references).
Finer cells at the wall moved the separation forward, and this is what the wall columns of the
wing run were made for. The pictures are kept for what they show of the grid following a
turbulent wake. Steps 815 to 1296 of this run were computed with a 32-bit variant of the
arithmetic that has since been taken out of the program; the 64-bit steps before them showed
the same late separation.

| | |
| --- | --- |
| ![Vorticity behind the cylinder](cylinder_re3p6e6/vorticity.jpg) | ![Velocity magnitude around the cylinder](cylinder_re3p6e6/speed.jpg) |
| *Vorticity across the span.* | *Velocity magnitude (free stream 102.1 m/s).* |
| ![Eddy viscosity behind the cylinder](cylinder_re3p6e6/eddy_viscosity.jpg) | ![Refinement levels around the cylinder](cylinder_re3p6e6/levels.jpg) |
| *Eddy viscosity of the turbulence model.* | *Refinement levels 0 to 5 with the cells drawn: the finest cells follow the eddies of the wake.* |

![Velocity magnitude close to the cylinder](cylinder_re3p6e6/near_speed.jpg)

*Velocity magnitude close to the cylinder.*
