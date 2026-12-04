# GDC floor plan as a physical-environment input for STREAM † (2026-12-04)

**Status: checkpoint A (plan extracted and aligned to the STEPS frame). Waiting for the user to confirm the
alignment. No training has been run.**

Paths are relative to `/scratch/09865/mmunje/stars-final/`.

## 1. Extraction (`simplenavsim/scripts/floorplan_extract.py`)

* Source: `experiments/GDC_floorplan.pdf`, page 2 (second floor), converted to SVG with poppler
  (`pdftocairo -svg`). PyMuPDF was tried first, but `get_drawings` silently drops about a quarter of this file's
  paths, including many walls, so it is not used. All drawing paths are 0.06 pt black strokes; the only filled
  paths are the title-block logo.
* Units: 1 pt = 1/72 in on paper = 32/72 ft = **0.135467 m** (scale 1/32" = 1'). The page is 17 x 11 in with
  MediaBox = CropBox, so there is no page scaling. Check: the 3'-0" door-swing symbols measure 0.91-0.92 m.
  Corridors 2.200 and 2.600 measure about 3.8 m and 3.9 m.
* Plan frame: X = east, Y = north, metres (PDF y flipped). Region of interest: PDF points 280-660 in both axes
  (51 x 51 m around 2.100).
* Layers (`geometry/plan_layers.npz`):
  * `text`: room labels (vector-font glyphs 2.16 pt tall, in rows). Dropped.
  * `door`: door symbols (one arc and a ~0.9 m square bounding box). Not walls; they only separate open space
    from rooms.
  * `tread`: stair treads (>= 4 parallel equal segments 0.2-0.4 m apart). Not walls.
  * `line`: everything else.
* Raster (`src/baselines/floorplan.py`, 0.05 m): lines are drawn one cell wide. Thin enclosed cavities
  (inscribed radius < 0.3 m: double-line wall interiors, column interiors) are filled. The result is split into:
  * **wall**: what survives a 3 x 3 opening, i.e. >= 0.15 m thick (double-line walls, columns, stair divider).
  * **thin**: single drawn lines (glazing, railings, overhead or floor-edge lines, counters). These are ambiguous.
    They are reported separately and not used as walls in the fit.
  * **open**: the component reachable from the 2.100 label, with door symbols closed.
  * **behind**: rooms reachable only through a door, shafts, and three hand-marked exterior areas
    (`EXTERIOR_SEEDS`): the large unlabelled rectangle west of the atrium's glazed wall and double-door vestibule,
    the terrace east of the glazed wall (free-standing columns, doors from 2.100), and the outdoors west of the
    building.

## 2. Registration (`simplenavsim/scripts/floorplan_align.py fit`)

A similarity maps STEPS to the plan: `plan = s R(theta) diag(1, reflect) steps + t`. It is fitted on the
**157 TRAIN recordings only**.

Objective: `J = bad + 0.01 * chamfer`.

* `bad`: the share of **moving** train samples that land in a wall or behind cell.
  * Moving means consecutive recorded steps at 0.3-3 m/s with gap <= 2 steps, densified every 0.05 m.
  * Stationary detections are excluded because the camera projection smears seated or standing people radially
    by up to ~2 m. For example, the "fan" at STEPS (-1.5, 6) is 96 % stationary.
* `chamfer`: the mean distance, capped at 1 m, from the outer edge of the visited region to the nearest drawn
  element.
  * Edge cells on the data's own crop are excluded: every recording stops exactly at x = 14 and y = 15.
  * Camera field-of-view edges are straight lines too and contaminate this term, so it is only a tie-breaker.

Search procedure:

1. Both reflections x 360 rotations (1°) x all translations (0.2 m), by FFT correlation.
2. The 8 best separated local optima are refined with Nelder-Mead over (θ, t, log s) on a 0.1 m-smoothed raster.
   Each optimum gets 4 jittered restarts plus 1 restart with the scale fixed at 1.

### Result (`transform.json`)

| | value |
|---|---|
| reflection | **mirrored** (`reflect = -1`) |
| rotation | **6.0°** |
| translation | (65.85, -50.72) m (plan frame) |
| scale | **0.997** |
| matrix | `plan = [[0.9919, 0.1046], [0.1046, -0.9919]] @ steps + [65.847, -50.715]` |

In words: STEPS +x points (almost) east and STEPS +y points (almost) south. These are the axes of the plan drawn as
an image. The STEPS origin is at the north-west corner of room 2.100. The camera data covers room 2.100 proper:
east of the single line at plan x = 65.8, which separates 2.100 from the stair hall with stair 2.1S1, and south of
the elevator core 2.2E2 / 2.2E3. The y = 15 crop falls on the south wall and the x = 14 crop is ~1 m short of the
east glazing.

Restart spread in the selected basin: 5/40 restarts converge to it, with θ sd 0.17°, t sd 0.05 m and s sd 0.001.

### Residuals: share of samples inside the plan

Rates are pooled over samples. Per-recording values are the median / max over recordings.

| split | samples | in wall | behind a door / exterior | on a single thin line | per-recording in wall: median / max |
|---|---|---|---|---|---|
| train, all | 10.7 M | 0.068 % | 0.000 % | 0.30 % | 0.004 % / 5.3 % |
| train, moving | 3.9 M | 0.031 % | 0.000 % | 0.35 % | 0 % / 0.81 % |
| **test (held out), all** | 1.25 M | **0.021 %** | 0.000 % | 0.36 % | 0 % / 0.29 % |
| **test (held out), moving** | 0.50 M | **0.016 %** | 0.001 % | 0.32 % | 0 % / 0.08 % |

The train maximum is `atrium_20260910_124501`: 5.3 % of all samples but 0.8 % of moving ones, so this is
stationary projection smear into the elevator core. Per-recording tables are in `fit/residual_*.csv`.

### Is the solution unique?

`figures/d_objective_landscape.png` shows the landscape. `fit/basins_lambda_sensitivity.csv` lists the 8 refined
basins.

* **Location is unique.** All 8 basins put the data inside room 2.100. They are the 8 symmetries of the almost
  square room and data region (~15 x 16 m), each a few degrees off axis.
* **Orientation is decided by the in-wall share.** The selected basin has 0.030 % of moving train samples in
  walls. The runner-up is the transposed room frame (proper rotation, 275.7°): it has 0.098 %, 3.3x more, and a
  worse edge term (0.55 m against 0.39 m). The other six have 0.3-0.9 %.
  * The selected basin ranks first at every λ in {0, 0.01, 0.03, 0.1} when the 8 basins are compared at their
    λ = 0.01 optima.
  * Re-refined with λ = 0.1 (`fit/refine_restarts_lambda0.1.csv`), the edge term wins instead: a proper 94.5°
    placement with 1.9 % of moving samples in walls. We rejected λ = 0.1 for that reason, since people do not walk
    through walls. This choice is a judgement call and is flagged for the user.
* `figures/e_selected_vs_runner_up.png` puts the selected placement next to the runner-up. In the runner-up, the
  elevator-side corridor runs into a wall and the stair-side data spills through walls.

Independent consistency checks, not used by the fit:

* The high-traffic corridor at STEPS (12.3-13.7, y < 0), moving at 0.84 m/s along y, lands in the opening between
  the elevator core and the east wing (plan corridor 2.200).
* The y = 15 crop lands on the south wall of 2.100.
* The dense west-to-east flow at STEPS y ≈ 13-14.5 heads for the east double door at y ≈ 13.5.
* The trajectory-derived "never visited" cells (`figures/c`) sit just outside the single line at x ≈ 0 and in
  the stair-top box.

## 3. Ambiguities for the user to check

1. **Small rotation (about ±3°).** The in-wall share is flat for θ ∈ [0°, 6°] (0.02-0.03 %). The edge term picks
   6°, so θ = 0° (STEPS axes exactly along the building axes) is almost as good.
2. **Mirror.** The selected frame is mirrored relative to a north-up plan, i.e. STEPS (x, y) = (east, south).
   This is the image convention, and it is what we would expect if the STEPS ground plane was built from a plan
   image. Please confirm against the camera layout if known.
3. **The single line at plan x = 65.8 (STEPS x ≈ 0, the west edge of the data)** is drawn as a single thin line
   with a stepped outline. It could be glazing, a railing, a floor-finish boundary or an overhead line.
   * The data stays east of it, except a stationary smear at STEPS y ≈ 6 and some crossings at y ≈ 13-15.
   * It is in the `thin` class: not a wall in the fit. It is reported separately in all metrics.
   * Decide whether it is a barrier for the wall-violation metric.
4. **Stair-top box** (thin lines, STEPS x 0.5-4, y 1-5): the upper part of stair 2.1S1, or an opening above.
   The data enters its east half, so it is treated as walkable (`thin` outline only).
5. **Elevator core (2.2E2 / 2.2E3)**, STEPS y ≈ -0.6 to -5.
   * A few samples fall inside the core near STEPS (10-12, -1 to -3), at the mouth of the corridor.
   * This is either a sub-metre translation error or a recess in front of the elevator doors that is not drawn.
6. **Not covered by the cameras:**
   * the stair hall west of the single line (with stair 2.1S1);
   * the east glazing and its two terrace doors (x ≈ 15, beyond the x = 14 crop);
   * the south wall and its doors (y ≈ 16, beyond the y = 15 crop);
   * corridor 2.200 north of the core.
7. **Exterior areas are an assumption.** The two large unlabelled rectangles either side of the atrium are marked
   exterior (`behind`): the west one behind the vestibule, the east one a column terrace. If either is interior
   floor, it does not affect the camera area.
8. **Furniture is not in the plan.** This includes the long table at STEPS y ≈ 2.2 (people seated on both sides,
   97 % stationary) and the five table clusters. The plan carries walls, columns, the core and doors only.

## 4. Files

* `transform.json`: the selected transform and its residuals.
* `fit/`: `coarse_landscape.csv`, refined restarts (λ = 0.01 and 0.1), basin λ-sensitivity, per-recording
  residuals.
* `geometry/plan_layers.npz`: segments in the plan frame (layers `line`, `door`, `tread`, `text`).
* `geometry/steps_frame_geometry.npz`: the same segments in the STEPS frame.
* `geometry/steps_frame_occupancy_0p1.npz`: 0.1 m class grid in the STEPS frame over x ∈ [-10, 24),
  y ∈ [-10, 25).
  * Classes: open 0, wall 1, behind 2, thin 3. Each cell takes the highest-priority class of 4 x 4 sub-samples.
* `figures/`:
  * `a_plan_over_train_density`
  * `b_atrium_zoom_test_tracks`
  * `c_plan_vs_walkability_map`
  * `d_objective_landscape`
  * `e_selected_vs_runner_up`

To reproduce, run in the project venv with `PYTHONPATH=src`:

```
python simplenavsim/scripts/floorplan_extract.py
python simplenavsim/scripts/floorplan_align.py fit        # ~20 min on one core
python simplenavsim/scripts/floorplan_figs.py export
python simplenavsim/scripts/floorplan_figs.py figures
```

The scripts write to `experiments/floorplan/` (git-ignored), which has been copied here.
