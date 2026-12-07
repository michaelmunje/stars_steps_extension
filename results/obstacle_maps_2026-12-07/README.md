# Data-derived obstacle maps ("where people do not walk") for STREAM † (2026-12-07)

**Status:** see `STATUS` in the worktree root. Steps 1-2 (map extraction, tuning, time variation) are complete.
Step 3 (training from the start, 2 arms x 3 seeds) is RESULTS_PENDING. Step 4 (multi-dataset) is not started.

Worktree `/scratch/09865/mmunje/stars-obstmaps`, branch `obstacle-maps`. Paths are relative to the worktree.

Question: can an obstacle map built only from trajectories stand in for a real floor plan? Here "obstacle" means a
cell near walking people that people never walk through. Ground truth is the aligned GDC floor plan of the STEPS
atrium (`results/floorplan_2026-12-04`).

## 1. Extraction rule and tuning against the floor plan

Code: `src/baselines/obstmap.py` (rule) and `simplenavsim/scripts/obstmap_study.py` (`cache`, `tune`, `amount`,
`time`, `bank`). Figures: `simplenavsim/scripts/obstmap_figs.py`.

**Rule** (`MapSpec`). Every map source is STEPS **train** recordings only.

1. Use moving samples only. These are segments between consecutive recorded steps (gap ≤ 2 steps) at 0.3-3 m/s,
   densified every 0.05 m. Standing and seated people are agents, not obstacles. The camera projection also smears
   them radially by up to ~2 m. Train data: 3.9 M moving samples from 157 recordings, 19 h of video.
2. **Visited** cell: at least `k` distinct moving tracks pass through it.
3. **Walkable** = visited cells dilated by `dilate`.
4. **Known region**, where an unvisited cell counts as an obstacle. Three rules were compared:
   * `hull`: inside the convex hull of the visited cells. This was the earlier walkability rule.
   * `band`: within `band` m of a visited cell. Here the edge of the walked area becomes an obstacle.
   * `band_ends`: `band`, minus cells within `end_r` of a cell where at least `end_k` tracks start or end. In
     words, an edge that people cross into or out of the view (a camera edge or a doorway) is not an obstacle.
     An edge that people walk along but never cross stays an obstacle.
5. Optionally, remove obstacle specks smaller than `min_area`.

**Scoring** (`Scorer`) uses 0.1 m cells inside the camera coverage. Coverage = cells within 1 m of a cell with ≥ 5
recorded train samples, the same rule as the probe's coverage mask.

* Truth is the plan's `model` obstacle: wall or behind-a-door. Single drawn lines count as free.
* `P/R@0.3` are precision and recall where a cell counts as matched if it is within 0.3 m of the other map.
* `block` is the share of the 20 held-out **test** recordings' moving samples that fall in obstacle cells. These
  are false blocks of real walking space.

Sweep: `tuning/sweep.csv` (630 settings) and `tuning/sweep_ends.csv` (finer grid of the end rule).

* Knobs swept:
  * cell size: 0.1 / 0.25 / 0.5 m
  * `k`: 1-10
  * dilation: 0-0.5 m
  * region rule
  * `band`: 0.5-1.5 m
  * `end_k`: 2-50
  * `end_r`: 0.25-1 m
  * speckle removal
* The optimum is flat: the top 15 settings are within 0.01 F1.
* **Selected** (`tuning/selected.json`): cell 0.25 m (the patch resolution), k = 5, no dilation, `band_ends` with
  band 1 m, end_k 5 and end_r 0.5 m, no speckle removal.

| map (157 train recordings) | P@0.3 | R@0.3 | F1@0.3 | IoU (strict) | wall recall@0.3 | obstacle area | test block |
|---|---|---|---|---|---|---|---|
| earlier walkability rule (hull, k 1, dilate 0.3) | 0.28 | 0.20 | 0.24 | 0.08 | – | 7.5 m² | 0.00 % |
| hull (k 5) | 0.33 | 0.48 | 0.39 | 0.16 | 0.54 | 28.8 m² | 0.03 % |
| band 1 m (k 5) | 0.37 | 0.98 | 0.53 | 0.21 | 0.97 | 68 m² | 0.01 % |
| **band minus track-end edges (selected)** | **0.43** | **0.93** | **0.59** | **0.24** | **0.92** | 49.9 m² | **0.01 %** |

The plan has 16.7 m² of obstacle in the scored region.

Breakdown of the 33 m² of extra (non-plan) obstacle cells in the selected map (`figures/a_disagreement_classes`):

| class | area | what it is |
|---|---|---|
| within 0.5 m of a plan wall | 14.8 m² | The body-radius strip people leave along walls. This is expected and arguably correct for a model. |
| outside the walked hull | 10.0 m² | Camera-coverage edges without track ends, e.g. the stair-top box edge (STEPS x 1-4, y 0-2) and the bottom-right corner. These are **false obstacles caused by limited camera view**. |
| inside the walked area | 8.6 m² | Mostly a strip at STEPS x -1.5…1.5, y 7.5-12.5 along the single drawn line at x ≈ 0 (glazing / railing / seating; nobody walks there in 19 h) and a pocket at the elevator recess. These are the "furniture-like" obstacles missing from the plan. |
| on a single drawn line | 3.8 m² | The same x ≈ 0 line. The plan treats it as free; people do not cross it. |

What the map recovers (`figures/a_region_rules_on_plan`, `a_selected_map_and_track_ends`):

* the elevator core (STEPS y ≈ -1);
* the stair-hall walls (x ≈ 0, y 2.5-4.5);
* the east glazing (x ≈ 14-15);
* the south wall (y ≈ 15).

Two qualifications:

* The x = 14 and y = 15 edges are also crop lines of the STEPS data. They happen to lie ≤ 1 m from real walls,
  so marking them as obstacles is right here, but by luck of the crop.
* No table or seating cluster in the atrium interior appears as a static obstacle. Over 19 h, people walk over
  every interior cell that furniture occupies on some days (see §2).

**Amount of data** (`tuning/amount.csv`, `figures/b_quality_vs_minutes`). Random subsets of train recordings,
5 draws each:

| minutes scanned | 8 | 15 | 21 | 48 | 86 | 170 | 342 | 687 | 1135 |
|---|---|---|---|---|---|---|---|---|---|
| F1@0.3 (k = 5) | 0.17 | 0.20 | 0.25 | 0.38 | 0.48 | 0.55 | 0.57 | 0.59 | 0.59 |
| F1@0.3 (best k per amount) | 0.28 | 0.36 | 0.42 | 0.52 | 0.55 | 0.57 | 0.58 | 0.59 | 0.60 |
| test block, k = 5 | 79 % | 66 % | 47 % | 13 % | 3.7 % | 0.6 % | 0.14 % | 0.02 % | 0.01 % |
| test block, k = 1 | 26 % | 14 % | 7.9 % | 1.5 % | 0.46 % | 0.09 % | 0.02 % | 0.00 % | 0.00 % |

* Wall recall saturates after about 1 h.
* The binding constraint is false blocks of real walking space. A usable map, with < 0.1 % of held-out walking in
  "obstacles", needs about **3 h of video at STEPS density with k = 1, or about 6 h with k = 5**. Precision keeps
  improving up to the full 19 h.
* With less data, use k = 1. The threshold should grow with the data.

## 2. Per-timespan maps: does the atrium change over time?

`time/`, `figures/c_time_variation`.

**(a) Change test.** For each of the 19 recording days, find the cells that the *other* days walk often but this day
(almost) never walks:

* expected distinct tracks ≥ 10;
* observed ≤ 20 % of expected.

These are `blocked_cells`. The null shuffles the train recordings across days, keeping day sizes (50 permutations).

* Observed: 3.1 m² blocked per day on average, 58.9 m² in total.
* Null: 0.48 m² per day; the 95th percentile of the null total is 11.5 m².
* 16 of 19 days exceed their null 95th percentile.

The blocked cells cluster in the atrium interior around the table clusters (STEPS x 4-13, y 3-11). **Yes: there are
moving obstacles at the day scale.** The furniture is rearranged between days.

A stricter threshold (expected ≥ 20, observed ≤ 5 %) still gives 5 of 19 days above the null, but only 0.94 m² in
total. Single 10-min recordings have too few tracks per cell to detect anything.

**(b) Do time-local maps match held-out recordings better?** Test: the 17 test recordings that have earlier
recordings on the same day. Maps may use only data strictly before the test recording (`time/heldout.csv`).

| map | test block | P@0.3 | F1@0.3 | obstacle area |
|---|---|---|---|---|
| static (all train, selected) | **0.01 %** | 0.43 | **0.59** | 50 m² |
| same day's train recordings only (k 1) | 4.1 % | 0.31 | 0.46 | 78 m² |
| previous 1 recording (~10 min of video, 45 min earlier; k 1) | 31 % | 0.13 | 0.22 | 118 m² |
| previous 3 recordings (k 1) | 16 % | 0.22 | 0.34 | 102 m² |
| all earlier same-day recordings (k 1) | 11 % | 0.25 | 0.38 | 95 m² |
| static + cells blocked earlier that day | 0.27 % | 0.42 | 0.59 | 51 m² |

* Maps built **only** from a recent window (10-60 min, or one day) are far worse than the static map. They block
  4-31 % of the walking actually observed later: unvisited is not the same as obstacle.
* The useful time-local signal is a small **correction** to the static map. Cells flagged as blocked from the
  earlier same-day data really do stay empty later that day.
  * In the test recording they get **19 %** of the tracks that their long-run rate predicts. Over all cells the
    ratio is 104 % (`time/persistence.csv`).
  * They are few: 0-7.3 m² per test recording, and non-zero for 6 of 17 test recordings.
  * Adding them costs 0.27 % blocked test walking.

The **time-local arm** for step 3 is therefore "static + blocked-earlier-today". The map banks are described in
`obstmap_study.py bank`:

* `static`: each train recording's map uses all *other* train recordings. Val and test windows get the map from
  all train recordings.
* `local`: the static map plus cells blocked on that day before the recording started.
  * Training windows use only earlier train and val recordings.
  * Test windows use every earlier same-day recording, i.e. data strictly before the test window.
  * Area added: on average 1.5 m² for train recordings and 1.2 m² for test recordings; at most 7.9 m².

## 3. Training from the start (STEPS only, 3 seeds)

Recipe: identical to `fp_rft_map` (`runs/floorplan/{pretrain,rft}.sh`): stage A + RFT on STEPS only, with
`--walk-maps <bank> --map-kind patch` from the start. Only the bank changes. Scripts are in `runs/obstacle_maps/`
(queue / worker / keeper, at most 2 gpu nodes, account IRI26025).

Runs: `experiments/stars_ma/runs/om_{pre,rft}_{static,local}_s{1,2,3}`.

Evaluation: `simplenavsim/scripts/obstmap_bench.py`, a wrapper around `floorplan_bench`.

* Data: the same 600 held-out STEPS windows × 5 rollouts, and the same 100-case probe × 2 rollouts.
* Wall violations are counted against the real plan.
* The `fp_nomap` / `fp_map` trajectories are reused from `results/floorplan_2026-12-04`.

RESULTS_PENDING

## 4. Multi-dataset extension

Not started (only if step 3 shows a benefit and budget allows).
