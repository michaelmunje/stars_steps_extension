# GDC floor plan as a physical-environment input for STREAM † (2026-12-04)

**Status (2026-12-04 17:10):**

* Checkpoint A is done and the user confirmed the alignment.
* Checkpoint B is **incomplete: stopped by the usage guard** (exit 1, week usage 26 % > 25 %).
  * Training is about 2/3 through RFT (epochs 7-8 of 12).
  * No closed-loop or probe evaluation has run, so there are **no results and no conclusions** for the map
    question yet. See section 5.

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


## 5. Checkpoint B: map-conditioned STREAM † (in progress, stopped by the usage guard)

User decisions (2026-12-04):

* The alignment is confirmed: mirrored, 6.0°.
* The single line at STEPS x ≈ 0 is **not** a wall. It is walkable in the model's map. The wall-violation metric
  is reported both without it (primary) and with it (secondary).
* Furniture is not added (limitation).
* Added: an eval-only, test-time **wall constraint**.

### What is implemented

Commit c6d3174. Every change is off by default; existing checkpoints load unchanged (checked on `ep_rft_tsg_s1`
and on the rays model `wm_ft_map_s1`).

* **Map input** (`walkmap.map_patches`, `walkmap.PatchEncoder`; decoder recipe `map_kind = "patch"`;
  `train_stars_ma --walk-maps <bank> --map-kind patch`):
  * The patch is egocentric, 8 x 8 m at 0.25 m (32 x 32), in the agent's `node_features` frame: rows are the
    forward axis, columns the left axis.
  * Each cell holds the obstacle fraction of 2 x 2 sub-samples.
  * Obstacle means wall or non-floor (`floorplan.steps_grid('model')`, 0.1 m); single thin lines are free.
  * A 3-layer stride-2 CNN produces a 32-d embedding, which is appended to the decoder context. The CNN belongs to
    the decoder, so it trains with the decoder parameter group.
  * The patch is recomputed from the current positions at every encode: every RFT rollout step and every
    closed-loop step.
  * Checks:
    * Frame invariance: identical patches under a graph-frame change.
    * Orientation: an agent facing the elevator core sees occupancy 0.6-2.7 m ahead.
    * Map references: `with_map = 1.0` for all 76,675 train and 7,493 val STEPS windows.
* **Plan map bank:** `experiments/floorplan/plan_bank.pt` (`floorplan.build_plan_bank`), in the walkability
  bank format. It holds one STEPS map, and every STEPS recording maps to it.
* **Runs** (`runs/floorplan/`, queue / worker / keeper pattern, 30-min resumable chunks, one worker per GPU,
  account IRI26025, at most 2 gpu nodes):
  * Stage A (`pretrain.sh`): `runs/paper_runs/pretrain_goal.sh` exactly (E3 SSL encoder fine-tuned, CVAE,
    60 epochs, `--goal`), with the data set to **STEPS only**.
  * RFT (`rft.sh`): `runs/paper_runs/rft.sh` exactly, with STEPS only.
  * Arms: `nomap`, and `map` (the floor-plan patch from the start, in both stages). Seeds 1-3, breadth-first.
  * Outputs: `experiments/stars_ma/runs/fp_{pre,rft}_{nomap,map}_s{1,2,3}`.
* **Test-time wall constraint** (`floorplan.WallConstraint`): an executor used only in closed-loop simulation, as
  methods `fp_*_wall_s<k>`.
  * Each executed step is walked in 0.02 m sub-steps against the clearance to plan **wall** cells (the thin line
    is excluded).
  * Where the clearance would drop below 0.1 m, the step is cut. The rest of the step slides along the wall: its
    component into the wall (along the clearance gradient) is removed, and the slide is cut again at 0.1 m.
  * An agent that starts within 0.1 m of a wall may only move away.
  * The constraint records the agent-steps it modified and the ones that slid.
  * Smoke test (undertrained model, 8 windows): 255 wall agent-steps without the constraint, **0 with it**. The
    figure check (`i_wall_constraint_example`) on smoke output shows the slide.
* **Evaluation** (`simplenavsim/scripts/floorplan_bench.py`, `floorplan_results_figs.py`), tested end to end on
  smoke outputs:
  * Variants: `fp_nomap`, `fp_map`, `fp_nomap_wall`, `fp_map_wall` × 3 training seeds × 5 rollouts on the 600
    held-out STEPS windows, no soft ORCA filter.
  * Standard metrics come from `paper_bench`: ADE at 4.8 / 8 / 12 s, contacts, goal reached, freezing, speed W1.
  * Wall violations (position or 0.4 s segment touching a wall cell): agents ever inside a wall and agent-steps
    inside, at 4.8 / 8 / 12 / 20 s. Primary uses walls; secondary uses walls plus the thin line.
  * The constraint's modified and sliding step shares.
  * Paired block-bootstrap 95 % CIs per training seed for four pairs: map − nomap, nomap_wall − nomap,
    map_wall − map, map_wall − nomap_wall. The claim rule is the same sign in all 3 seeds.
* **Floor-plan obstacle probe** (`probe/cases.csv`, `probe/selection.json`):
  * Selection: `walkability_probe`'s rule, re-targeted to the plan, with 100 cases from 600 windows (190
    candidates in coverage).
  * A moving test pedestrian gets a goal 2.5-6 m ahead, behind ≥ 0.2 m of plan obstacle whose crossed cells lie
    within the camera coverage (+1 m), and a free detour ≤ 2x exists.
  * Obstacles involved: the stair-hall walls, the elevator core and the south wall.
  * Metrics: enters a wall, reaches the goal, detour, minimum clearance, time sliding along walls.

### State when stopped

Stage A finished for all 6 runs. The table shows the best validation selection metric (closed-loop-free, macro;
lower is better) and its epoch.

| seed | nomap | map |
|---|---|---|
| 1 | 0.0648 (ep 3) | 0.0646 (ep 36) |
| 2 | 0.0666 (ep 3) | 0.0657 (ep 6) |
| 3 | 0.0648 (ep 39) | 0.0654 (ep 3) |

For both arms on STEPS alone, the best epoch is often 3-6: validation plateaus early.

RFT was at epoch 7-8 of 12 for all 6 runs. Its best closed-loop validation ADE so far: nomap 0.106 / 0.107 / 0.100,
map 0.098 / 0.104 / 0.106 (seeds 1 / 2 / 3). These numbers are **interim and not a result**.

Not run: the closed-loop STEPS evaluation, the probe simulations, the metrics and the result figures
(requests `1c_eval`, `2c_eval`, `3c_eval`, `4d_metrics` are queued).

### To resume

Nothing needs re-running. RFT resumes from `latest.pt`, and the evaluation requests wait for the RFT `DONE` files.

```
rm runs/floorplan/STOP_KEEPER
nohup bash runs/floorplan/keeper.sh >> runs/floorplan/logs/keeper.log 2>&1 &
```

Expected remaining time: about 2 chunks (~1 h) of RFT, then about 30 min for evaluation, metrics and figures.

Outputs:

* `steps/metrics/{levels,paired}.csv`, `wall_per_window.csv.gz`, `kinematics_*.csv`
* `probe/{levels,paired,per_case}.csv`
* `figures/f_steps_bars`, `g_probe_bars`, `h_probe_rollouts`, `i_wall_constraint_example`

Limitations:

* Furniture (tables, the long table) is not in the plan.
* Doors are passable.
* The thin line is free in the model's map.
