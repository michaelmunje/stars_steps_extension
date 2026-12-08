# Data-derived obstacle maps ("where people do not walk") for STREAM † (2026-12-07)

**Status (2026-12-08): steps 1-3 complete. All 6 runs (2 arms x 3 seeds) and their evaluations finished. Step 4
(multi-dataset) was not run** (see §4).

**Summary:**

* A trajectory-only map works about as well as the real floor plan as a training input on STEPS.
  * It recovers 93 % of the plan obstacles in the camera view (within 0.3 m).
  * Trained from the start, it cuts wall crossings as much as the plan does or more:
    * probe: 45 % → 22 % (plan: 27 %);
    * held-out windows: wall agent-steps about 1/5 of no-map.
  * It leaves ADE unchanged.
* **Cost: it is more conservative.** On the probe, only 7 % of pedestrians reach a goal behind a wall, against
  32 % without a map and 19 % with the plan. The data cannot see doorways outside the camera view.
* There are day-scale moving obstacles (furniture). A "static + blocked earlier today" map captures them, but the
  per-time map arm did not differ from the static arm on any claimable metric except a smaller minimum clearance
  in the probe.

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

### Results

Rows `fp_nomap` and `fp_map` are the existing floor-plan-study checkpoints and trajectories, so the pairs are
matched on the same windows. Claim rule: the paired 95 % CI excludes 0 with the same sign in all 3 training seeds.

Files: `steps/metrics/{levels,paired}.csv`, `probe/{levels,paired,per_case}.csv`, `figures/d_results`.

**Floor-plan obstacle probe** (100 cases, 2 rollouts, 3 seeds). Each case gives a moving pedestrian a goal behind a
plan wall that a short detour can reach. Metrics are means with the case-bootstrap 95 % CI; per-seed values are
s1 / s2 / s3.

| | enters a plan wall | enters plan obstacle (wall / behind) | reaches the goal | min clearance (m) |
|---|---|---|---|---|
| no map (`fp_nomap`) | 45.2 % [36.8, 53.7] | 54.3 % | 32.0 % (30 / 19 / 48) | 0.73 |
| floor plan (`fp_map`) | 27.0 % [20.3, 33.8] | 39.3 % | 18.5 % (28 / 16 / 12) | 0.87 |
| **data map, static (`om_static`)** | **22.3 % [16.2, 28.7]** (21 / 24 / 23) | **27.8 %** | **7.2 %** (7 / 9 / 6) | 0.92 |
| data map, static + today (`om_local`) | 23.7 % [17.0, 31.0] | 30.5 % | 11.8 % (8 / 14 / 14) | 0.83 |

Paired claims:

* `om_static` − no map:
  * enters wall: −23 / −23 / −23 pp, **yes (−)**;
  * enters obstacle: −27 / −28 / −25 pp, **yes (−)**;
  * reached: −23 / −11 / −42 pp, **yes (−)**;
  * min clearance: +0.17-0.22 m, **yes (+)**.
* `om_static` − floor plan:
  * enters wall: −6 / −7 / −2 pp, no claim;
  * enters obstacle: −12 / −15 / −9 pp, **yes (−)**;
  * reached: −21 / −7 / −6 pp, **yes (−)**.
* `om_local` − `om_static`:
  * no claim on enters wall, enters obstacle, reached or detour;
  * min clearance −0.06 / −0.08 / −0.10 m, **yes (−)**: it passes closer to obstacles.
* `om_local` − no map: enters wall and enters obstacle **yes (−)**; reached: no claim.
* Reproduced: `fp_map` − no map, enters wall **yes (−)**.

Why fewer goals are reached:

* The drop is not caused by goals inside data obstacles. 14 % of the probe goals lie in data-map obstacle cells,
  and their reach rate is the same as for the other goals.
* The drop appears for goals behind the south wall (8 % vs 23 % with the plan) and behind the stair-hall walls
  (7 % vs 22 %). In both cases, the passage the plan offers is a door or opening outside the camera view.
* The data map closes those passages: the band rule marks every walked-area edge without track ends as obstacle.
  The model therefore learns that the goal is unreachable and stays out.
* This is a limitation of the camera coverage, not of the map rule as such: with the plan, the same goals are
  also reached less often than without a map.

**600 held-out STEPS windows** (5 rollouts × 3 seeds, no ORCA filter):

| | ADE 4.8 / 8 / 12 s | contact40 at 8 s | agents ever in a wall, 12 s | agent-steps in a wall, 12 s | goal reached | frozen |
|---|---|---|---|---|---|---|
| no map | 0.097 / 0.123 / 0.143 | 0.50 % | 0.11 % | 0.032 % | 66.1 % | 6.6 % |
| floor plan | 0.096 / 0.122 / 0.142 | 0.36 % | 0.03 % | 0.005 % | 62.9 % | 6.7 % |
| **data map, static** | 0.097 / 0.124 / 0.145 | 0.47 % | 0.02 % | 0.003 % | 62.4 % | 6.7 % |
| data map, static + today | 0.095 / 0.121 / 0.141 | 0.32 % | 0.02 % | 0.004 % | 68.2 % | 6.5 % |

Ground truth: agents ever in a wall 0.02 %, contact40 0.38 %.

* `om_static` − no map:
  * agent-steps in a wall: **yes (−) at 4.8, 8, 12 and 20 s**;
  * agents ever in a wall: **yes (−) at 8 and 12 s**;
  * ADE: no claim (−0.001 / −0.002 / +0.006 m at 8 s);
  * contacts and goal reached: no claim.
* `om_static` − floor plan: **no claim on any metric**. Wall rates are equal within the CIs. ADE at 8 s is
  +0.005 / +0.001 / +0.000 m.
* `om_local` − `om_static`:
  * no claim on any metric;
  * ADE at 8 s is −0.001 / −0.005 / −0.004 m (seed 1 CI includes 0);
  * goal reached is −0.5 / +8.5 / +9.3 pp.
* `om_local` − no map: wall rates **yes (−)** at 8 and 12 s, as for the static map.

Sanity checks:

* Training-target current positions inside obstacle cells: static bank 0.0 % (train and val); local bank 1.8 %
  (train) and 0.5 % (val).
* The local bank's 1.8 % are mostly seated or standing people at tables placed that day, i.e. agents inside
  furniture cells. Moving people never walk there by construction, but stationary people may.

## 4. Multi-dataset extension: not run

The plan made step 4 conditional on the data map working on STEPS and on budget. It was not run, for two reasons.

1. **The STEPS result is mixed.**
   * The data map matches the plan on wall avoidance and leaves ADE unchanged.
   * But it reaches fewer goals behind walls in the probe. That failure (unobserved doorways closed) would be
     worse on ETH/UCY, where the camera views are smaller.
   * There is also no ground truth to separate "blocked" from "out of view" for those datasets.
2. **Queue latency.** On 2026-12-07 a gpu node took about 10 h to start. A multi-dataset run needs 4 datasets ×
   stage A + RFT × 3 seeds plus the ETH/UCY evaluation.

If it is run, the leakage-safe sources from `results/walkability_2026-12-04` apply unchanged:

* training maps per recording from other time folds;
* ETH/UCY maps from the same scene outside the evaluated window ± 20 s, with the cohort removed.

Only the map rule changes: `obstmap.build` with the selected spec instead of `walkmap.build_grid`, and a frame
taken from the data (`walkmap.grid_frame`). Two caveats:

* The endpoint rule needs a per-dataset check, because `end_k` and `k` are absolute counts and should scale with
  the amount of data (§1).
* A doorway fix would come first: for example, keep only the edges of the walked area that people walk along,
  measured as track direction parallel to the edge.

## 5. Conclusions

1. A map of "where moving people do not walk" is a usable proxy for a physical floor plan in the camera's view.
   * Restricted to a 1 m band around the walked area, with edges crossed by track starts and ends treated as
     open, it recovers 93 % of the plan's obstacles within 0.3 m (F1 0.59).
   * Most of the remaining disagreement is either the body-radius margin along walls or camera-view edges.
   * It needs hours of data at STEPS density, not minutes: < 0.1 % false blocking needs about 3 h with k = 1.
2. Trained from the start, the data map gives the same held-out-window benefit as the real plan: fewer
   wall-crossing agent-steps, unchanged ADE, and no claimable difference from the plan model.
   * On the obstacle probe it avoids walls at least as well as the plan.
   * It also reaches far fewer goals behind walls (7 % vs 19 % plan vs 32 % no map), because doorways outside the
     camera view are closed in a data-derived map.
3. The atrium does change over time: furniture moves between days (3 m² per day blocked vs 0.5 m² expected by
   chance; flagged cells stay empty later that day).
   * Maps built only from a recent time window are much worse than a static map: unvisited ≠ obstacle at short
     time scales.
   * "Static + blocked earlier today" is the useful form, but adding it to training changed nothing claimable,
     except a smaller probe minimum clearance.
   * Simplicity wins: one static map per scene.

## 6. Follow-up (2026-12-08): unobserved space as free at test time (negative)

**Question.** Does the reach drop come from closed out-of-view doorways? Test-time only, no retraining.

**Map.** The selected static map with every obstacle cell outside the convex hull of the walked cells set free
(`obstmap_study.py bank-free` → `experiments/obstmaps/static_free/bank.pt`; plan scores in
`tuning/free_edge.csv`). Only obstacles enclosed by observed walking remain.

* Against the plan: recall@0.3 drops from 0.93 to 0.46 and F1 from 0.59 to 0.41. Obstacle area drops from
  50 m² to 20 m².
* The camera-edge class goes from 10 to 0.15 m².
* But the south wall (y ≈ 15-16) and the east glazing lie outside the walked hull, so they are freed as well.

**Arm.** `om_staticfree_s{1,2,3}`: the `om_rft_static` checkpoints with this map. One gpu-dev job, `runs/obstacle_maps/free_edge.slurm`.

**Probe:**

| | enters a plan wall | enters plan obstacle | reaches the goal |
|---|---|---|---|
| no map | 45.2 % | 54.3 % | 32.0 % |
| floor plan | 27.0 % | 39.3 % | 18.5 % |
| data map, static | 22.3 % | 27.8 % | 7.2 % |
| data map, static, outside-hull free | **47.8 %** (50 / 46 / 49) | 56.0 % | **25.2 %** (30 / 25 / 21) |

Paired claims:

* vs static: enters wall +22 to +29 pp, **yes (+)**; reached +15 to +23 pp, **yes (+)**.
* vs floor plan: enters wall +16 to +24 pp, **yes (+)**; reached: no claim.
* vs no map: no claim on any metric.

By obstacle:

* Reach recovers for the south wall (8 → 34 %) and the stair-hall walls (7 → 26 %).
* But wall entries there rise to 60 % and 54 %, above no-map.

**600 STEPS windows:**

* Agents ever in a wall at 12 s: 0.18 %. Compare static 0.02 %, floor plan 0.03 % and no map 0.11 %.
* Claims vs both static and the floor plan: wall_ever, wall_steps and wallthin_ever **yes (+)** at 8-20 s, and
  ADE at 12 s **yes (+)** (+0.002 m vs static).

**Verdict: not recommended.** Freeing unobserved space gives back the goal reach only by giving up the whole
wall-avoidance gain; the model behaves like the no-map model near those walls, or worse. Two things contribute:

* The walls that bound the camera view are exactly the walls the probe crosses.
* The checkpoints were trained with the band map, so the test map is out of distribution.

The trade-off is between "edge of the observed area = obstacle" (safe, but closes out-of-view doors) and
"edge = free" (opens doors, but also opens walls). It would need door evidence the data does not contain, e.g. a
doorway marked by tracks that end at the edge. That is what the `end_k` / `end_r` rule already does for doors
inside the view. The selected band-minus-track-ends rule stays the recommendation.
