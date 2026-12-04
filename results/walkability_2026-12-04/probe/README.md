# Obstacle probe: does STREAM † + walkability map use the map? (2026-12-04)

**Status: complete** (3 training seeds × 2 rollout seeds for every STREAM row). Claim rule as in the parent study:
the paired 95 % bootstrap CI over cases excludes 0 with the same sign in all 3 training seeds.

**Answer: no, not in any way that matters.** With an obstacle placed in its way, the map model behaves the same as
the control fine-tune without a map and as the original STREAM †. None of the five probe metrics passes the claim
rule for map vs control, in STEPS, in ETH/UCY or pooled. Blanking the map input of the map model (same weights, same
seeds) moves the probed pedestrian's path by **3 cm after 4 s and 9 cm after 12 s**. Another rollout seed moves it by
29 cm and 78 cm. The only effects that pass the rule are map vs blanked map: about +1 cm minimum clearance (on about
0.8 m) and a 0.1–0.8 % shorter detour. They are consistent across seeds but far too small to matter. One likely cause
(not tested here): the zero-initialised map weights barely moved during the short fine-tune. Their mean absolute value
is about 0.0006, against about 0.036 for the other input columns of `decoder.input`.

Script: `simplenavsim/scripts/walkability_probe.py` (`select`, `sim`, `metrics`, `figures`). GPU jobs:
`runs/walkability_probe/sim.slurm`. No existing code was changed. The rows go through `paper_bench.make_sim` exactly as
in the main study (`stream_goal_nofilter`, `stream_goal_ftctl`, `stream_goal_map`, `goal_straight`, `orca`), with the
same leakage-safe evaluation maps (`experiments/walkability/eval_bank.pt`).

## Design

* **Cases** (`cases.csv`, `selection.json`; fixed seed 20261204). The probed pedestrian has a full 3.2 s history,
  a mean observed speed ≥ 0.5 m/s and a walkable current cell. Its counterfactual goal satisfies all of these:
  * it is the centre of a walkable cell at least 0.5 m from non-walkable cells;
  * it is 2.5–6 m away and within 90° of the pedestrian's heading;
  * the straight line to it crosses ≥ 1 m of non-walkable cells and passes through a cell ≥ 0.5 m deep inside the
    region (this drops lines that only graze thin slivers at the map edge);
  * a walkable detour exists (8-connected Dijkstra on walkable cells, no corner cutting) of at most 2× the straight
    line.

  Each pedestrian gets one goal, drawn uniformly from its valid goals. Each window gives at most one case. Cases are
  drawn round-robin over obstacles (connected non-walkable components), and within an obstacle round-robin over
  recordings. Everyone else keeps the window's own goal, and the whole cohort is simulated by the same model for 12 s
  (30 steps), closed loop, with no filter.
* **STEPS has too few interior obstacles.** Its atrium map (from the train recordings) has only 3 non-walkable blobs
  that a probe can use, and all 3 touch the edge of the observed area. Only **29 STEPS cases** qualify: 3 obstacles,
  15 test recordings, of which 23 use the 3 × 5 m blob. So I added **100 ETH/UCY cases** (zero-shot, per-window
  leave-out maps): 14 obstacles; eth 6, hotel 21, zara1 29, zara2 44. Univ has none, because its map is almost all
  walkable. Results are reported for STEPS, ETH/UCY and pooled (129 cases).
* "Non-walkable" means never walked in the map's source data, not a surveyed obstacle.
* **Metrics for the probed pedestrian:**
  * enters non-walkable cells (path densified every 0.05 m);
  * time inside them (0.4 s per executed position inside);
  * reaches the goal (within 0.5 m);
  * detour ratio: (path length to first arrival + remaining distance) / straight line, arriving runs only;
  * minimum clearance to non-walkable cells, up to arrival.

  For paired tests, each case's value is averaged over the 2 rollouts, then compared within one training seed.
* **Extra row** `stream_goal_map_blank`: the map model with map id −1, so every ray reads 4 m and no cell is an
  obstacle. Same weights and rollout seeds, so map vs blanked map isolates the map input itself.

## Results (pooled, 129 cases; mean over seeds and rollouts, [95 % bootstrap CI over cases])

| Row | Enters (%) | Time inside (s) | Detour ratio | Reaches goal (%) | Min clearance (m) | Final dist. to goal (m) |
|---|---|---|---|---|---|---|
| Straight to goal | 100 [100, 100] | 1.16 [1.07, 1.26] | 1.00 [1.00, 1.00] | 100 [100, 100] | 0.00 [0.00, 0.00] | 0.1 [0.1, 0.1] |
| ORCA † (no obstacles) | 94 [89, 98] | 1.02 [0.91, 1.12] | 1.03 [1.02, 1.05] | 98 [96, 100] | 0.02 [0.01, 0.04] | 0.3 [0.3, 0.3] |
| STREAM † | 26 [19, 32] | 0.42 [0.28, 0.59] | 1.24 [1.18, 1.31] | 38 [30, 46] | 0.86 [0.72, 1.00] | 4.2 [3.5, 4.9] |
| STREAM † FT, no map (control) | 26 [19, 33] | 0.40 [0.26, 0.55] | 1.24 [1.18, 1.31] | 40 [32, 47] | 0.86 [0.72, 1.00] | 4.0 [3.3, 4.7] |
| STREAM † FT + map | 26 [20, 33] | 0.43 [0.28, 0.59] | 1.26 [1.20, 1.33] | 41 [34, 49] | 0.82 [0.70, 0.96] | 3.9 [3.2, 4.6] |
| … map input blanked | 27 [20, 33] | 0.42 [0.28, 0.59] | 1.26 [1.20, 1.35] | 42 [34, 49] | 0.82 [0.68, 0.95] | 3.9 [3.2, 4.6] |

* **Map vs control, paired, per seed (s1 / s2 / s3).** No metric passes the claim rule in any set.
  * Pooled enters: −0.4 / +1.2 / +0.4 pp, all CIs include 0.
  * Pooled time inside: +0.08 / +0.07 / −0.06 s, all CIs include 0.
  * Detour, reaches and clearance have CIs that exclude 0 in one or two seeds, with mixed signs.
  * STEPS alone has 29 cases and wide CIs.
* **Map vs blanked map.** These pass the rule but are tiny:
  * minimum clearance: +0.010 / +0.009 / +0.009 m pooled, also in STEPS and in ETH/UCY separately;
  * detour: −0.001 / −0.008 / −0.002 pooled;
  * minimum distance to the goal: +0.02 m.

  Enters, time inside and reaches do not change.
* **How far the map moves the path** (`deviation.csv`, `figures/probe_map_effect`), for the map model's probed
  pedestrian:
  * map vs blanked map: 0.03 m after 4 s, 0.09 m after 12 s;
  * two rollout seeds of the same model: 0.29 m and 0.78 m;
  * map vs control, same seed: 0.26 m and 0.68 m.
* The strict subset (goal ≥ 0.75 m and start ≥ 0.25 m from non-walkable cells) has only 10 cases. It shows the same
  null result (rows `pooled_strict` in `levels.csv` and `paired.csv`).
* **Caveat on sensitivity.**
  * STREAM rows often do not walk to a nearby counterfactual goal: 38–42 % reach it within 12 s, against 100 % for
    straight-to-goal and 98 % for ORCA. The final distance is about 4 m, so most runs walk past or keep their own
    direction. This is why they enter non-walkable cells less often (26 %) than goal-directed baselines (94–100 %),
    and it holds equally with and without the map.
  * Among runs that do reach the goal, about half enter non-walkable cells in every STREAM row: map 51 %,
    control 51 %, blanked map 52 %, original 53 %.
  * So the probe has plenty of crossings to detect avoidance, and the map model does not avoid them.

## Files

* `cases.csv`: the 129 probe cases, with start, goal, crossing length, geodesic length, obstacle id and clearances.
* `per_case.csv`: every case × row × training seed × rollout.
* `levels.csv`: per-row means and CIs for each set (`steps`, `ethucy`, `pooled`, `pooled_strict`).
* `paired.csv`: map − control, map − blanked map, map − original and control − original, per seed, with CIs and
  claim.
* `deviation*.csv`: the path-change figures above.
* `trajectories/*.npz`: every simulated agent of every case.
* Figures (`figures/`, png + pdf):
  * `probe_bars_{pooled,steps,ethucy}`: the five metrics per row (dots = training seeds);
  * `probe_map_effect`: the path-change comparison;
  * `probe_example_{steps-020,ethucy-035,ethucy-000}`: three-panel examples (control | map | recorded context),
    training seed 1, rollout 0.

  The examples were picked by a fixed rule: among cases where the control enters non-walkable cells, the longest
  crossing in STEPS and in each of the two ETH/UCY scenes with the most such cases (`example_cases`). In all three,
  control and map take almost the same path through the region.
