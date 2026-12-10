# THÖR-MAGNI: does STREAM respond to a moving robot? (D9), 2026-12-09

Branch `thor-magni`, worktree `/scratch/09865/mmunje/stars-thor`. **Status: complete** (zero-shot and fine-tuning
scaling; every queued request finished with exit code 0, and no log contains a Traceback, KeyError or Error).

**Why this study.** PeRoI (D2, `results/peroi_2026-12-07`) could not show a robot-specific response:

- its stationary robots always stood at the same spot, so the fine-tuned effect turned out to be a landmark effect;
- it had only 24 min of moving-robot data.

THÖR-MAGNI has what PeRoI lacked: a robot driven among motion-capture-tracked participants, to varied positions.

## Summary

1. **Zero-shot STREAM † and STREAM † v2 do respond to the robot.** With the robot as a graph node, predicted pedestrians
   keep further from it and overlap it less, compared with the robot left out or replaced by a wrong-place robot.
   - The measures are: minimum distance to the robot is larger, clearance error is lower and overlap rate is lower.
   - This holds in all 3 seeds, on every slice (all 2+ windows, moving robot, near < 3 m, near < 2 m).
   - It also holds for a time-shifted control: the real robot path of the same recording 120 s later, i.e. the right
     room and motion statistics at the wrong time. This control rules out a landmark explanation.
   - The response is small. Pedestrians who pass within 2 m of the robot (moving_all) show:

     | | Real | STREAM † v2 | Robot-blind |
     |---|---|---|---|
     | Min distance to the robot | 1.44 m | 1.47 m | 1.39 m |
     | Overlap rate (centre distance < 0.7 m) | 0.2% | 14% | 22% |

   - ADE does not change in a claimable way (|Δ| ≤ 0.016 m, mixed signs).
2. **Fine-tuning STREAM † v2 on 32 min of THÖR moving-robot data teaches a stronger, position-specific response.**
   - ft 100% vs its own robot-blind control, pedestrians within 2 m: +0.23 m minimum distance and −14 to −16 points
     overlap (7% vs 22%).
   - Against the time-shifted control: +0.21 to +0.24 m minimum distance, and 8 s ADE −0.05 m. Both hold in all 3 seeds.
   - Time-shifted vs blind: no claim on any metric. A robot node at the wrong time and place is worth nothing.
   - So the gain is not a landmark effect, unlike PeRoI.
3. **From scratch (THÖR data only), no robot response is learned at any fraction.** At 100%, seen vs blind, seen vs
   shift: no claim for clearance or overlap, and its near-robot overlap is 25%.
   - Pretrained fine-tuning beats scratch at every fraction (10–100%) on ADE, clearance error and overlap, in all 3 seeds.
   - Scratch needs 50% of the data to match zero-shot STREAM † v2 ADE.
4. **STREAM is far more accurate than SFM / ORCA / CV here**, zero-shot (8 s ADE, 2+ windows, moving_all):

   | STREAM † v2 | SFM † | ORCA † | CV |
   |---|---|---|---|
   | 0.98 | 1.66 | 1.66 | 1.69 |

   SFM/ORCA almost never overlap the robot (0–0.3%), but they overshoot clearance: SFM keeps 1.93 m vs real 1.44 m.
5. **There are no lone-pedestrian windows.** All 7–9 participants are in the room for the whole recording, so every
   window has 2+ pedestrians and the D2 lone-node artefact cannot arise. All claims are on 2+ windows.

## Data

### Source

THÖR-MAGNI (Schreiter et al., IJRR 2024, DOI 10.1177/02783649241274794):

- Zenodo record 10554472 (v1.1, `THOR_MAGNI.zip`, 1.1 GB, md5 `b24a07481db6530afb8ecc4d62f7ee15`), licence **CC BY 4.0**.
- The current v2.0 (record 13865754, 22 GB) adds videos, LiDAR and maps. The motion-capture CSVs used here are the v1.1
  ones.
- Downloaded and unzipped to `/scratch/09865/mmunje/datasets_external/thor_magni/zenodo_10554472_v1.1/`.
- The eye-tracking TSVs were not extracted.
- All reading was done with `python -I`, by scripts outside that directory.

### Recordings

Qualisys motion capture at 100 Hz, positions in mm, in an indoor lab of about 18 × 7 m. Each recording is about 4 min.
Participants wear marker helmets (`Helmet_<n>`, with `BODY_ROLES`). The robot is the DARKO platform (`DARKO_Robot`, 7
markers, extending up to 0.57 m from its centroid).

| Kind | Scenarios | Recordings | Robot | Participants |
|---|---|---|---|---|
| **moving** | 3A (differential drive), 3B (omnidirectional) | 16 (4 days × 4), 64 min | Teleoperated among the participants. Median speed 0.15–0.3 m/s (max about 0.6 m/s); 81% of windows have the robot moving > 1 m in 11.2 s. In sc3b_120522_r2 it does not move. | 7–9 per day. Roles: visitors alone or in groups of 2/3, carriers of a bucket, box or large object (a two-person carry) |
| stationary | 1A, 1B (floor lanes), 2 | 24, 96 min | Parked at the same spot, about (−4.4, −1.2), as an obstacle | Same groups |
| hri | 4A, 4B, 5 | 12, 49 min | Carries the ARMoD (NAO) mock driver, approaches participants and tells them where to go | 4–5 |

### Conversion (`src/datasets_preprocessing/thor_magni/convert.py`)

Output is in `datasets/thor_magni/` (= `/scratch/09865/mmunje/trajectory_forecasting/datasets/thor_magni`).

**Helmet restoration.**
- The centroid is reported only when all of a helmet's markers are visible (about 55% of frames).
- Otherwise it is estimated from the visible markers, each shifted by its offset to the centroid at the nearest fully
  visible frame. This gives 93–99% coverage.
- Ghost markers (> 0.4 m from the visible-marker median) are dropped.

**Cleaning.**
- 0.1 s median bins.
- Outliers are dropped against running medians: > 0.5 m from a ±1.5 s median, then > 0.3 m from a ±0.5 s median.
- A ±0.2 s running mean is applied.
- Positions are interpolated at 0.4 s. Gaps ≤ 1.2 s are bridged.
- Tracks are split at gaps > 3 s and at jumps > 3 m/s. These come from marker-label swaps between helmets.
- Pieces shorter than 2 s are dropped.
- Where two tracks are within 0.15 m of each other (a duplicated helmet), the sample of the shorter track is dropped.
  This affected 402 steps.

The result: 0.4 s speed median about 1.1 m/s, 90th percentile about 1.45 m/s; 26 of 200k steps are above 2.5 m/s.

**Trips (oracle goals).** Participants stay in the room for the whole recording and walk between 7 goal stations
(`goals_positions.csv`).
- Each track is cut once per visit to a station (≥ 2 steps within 1.5 m), at the visit's slowest step.
- Stops elsewhere, for example yielding to the robot, never cut a trip, so the goal never encodes a response to the
  robot.
- Median trip length is 10–13 s. Only 5.7% of moving pedestrians start out heading away from their goal.
- An earlier stop-based cut gave 29% heading away, which broke SFM/ORCA; it was replaced before any STREAM evaluation.

**Robot.** The robot is the same restored centroid, stored as a separate track (`robot/`, `track_id -1`).

**Obstacles.** Scenario 3 has 2 static obstacles and scenarios 1–2 have 3. Only PNG maps are released. **No model sees
walls or obstacles.**

**Splits.** By day (= participant group), fixed before any evaluation:

| Days | Role |
|---|---|
| 120522 + 130522 | train |
| 170522 | val |
| 180522 | test |
| HRI day 300922 | test only |

Zero-shot results use all recordings of a kind (`moving_all` etc.). Fine-tuning is compared on `moving_test`.

### Windows (`src/simplenavsim/realism/thor.py`)

Windows follow D2's protocol:
- 8 observed steps, then 8 s simulated.
- Cohort = participants present at t0; goal = trip end.
- Scored at 4.8 s / 8 s only with a continuous track that continues past the horizon.
- The robot must be valid over the whole window; stride 5 (stationary: 10).

| Set | Windows | Scored agents at 4.8 s / 8 s | Within 2 m of the robot at 8 s |
|---|---|---|---|
| moving_all | 1,727 | 5,146 / 2,940 | 1,115 |
| moving_test | 430 | 1,341 / 824 | 332 |
| stationary_all | 1,314 | 3,803 / 2,086 | 676 |
| hri_all | 1,139 | 2,213 / 1,324 | 803 |

## Protocol (`simplenavsim/scripts/thor_bench.py`, adapted from `peroi_bench.py`)

### Methods

| Method | How it treats the robot |
|---|---|
| **STREAM † v2** (`ep_rft_tsg_v2_s{1,2,3}`) and **STREAM †** (`ep_rft_tsg_s{1,2,3}`) | The robot is node 0, replayed from the recording (D2's `Stars._rollout` hook). 5 rollouts per seed. |
| `_blind` control | Robot left out of the graph |
| `_mirror` control | Robot path point-reflected through the crowd centroid |
| **`_shift`** control (new) | The real robot path of the same recording 120 s later (cyclic, first valid offset in 5 s steps): realistic robot motion in the same room, but not what these people saw. This is the landmark control for a moving robot. |
| SFM †, ORCA † | ETH/UCY-calibrated. Non-responding robot of radius 0.5 m; `_blind` = robot ignored. |
| CV | Ignores the robot |

### Metrics

As D2, at 4.8 s and 8 s:

- ADE / FDE.
- `clr`: minimum centre distance to the real robot. `clr_err` = |predicted − real|.
- Lateral deviation and its error.
- **Overlap**: centre distance < 0.7 m (pedestrian 0.2 m + robot 0.5 m). Real pedestrians: 0.2% near the moving robot.

Slices:

- multi (2+ pedestrians; this is every window);
- moving robot (> 1 m path in the window);
- near3 / near2 (real minimum distance < 3 / 2 m);
- sc3a / sc3b;
- test day.

### Statistics

Paired block bootstrap (blocks of 50 steps within each recording, 2,000 reps). **Claim** = 95% CI excludes 0 with the
same sign in all 3 training seeds.

Full tables: [tables.md](tables.md) (zero-shot, 4 sets) and [scaling.md](scaling.md) (fine-tuning). Raw outputs:
`<set>/stats.csv`, `paired.csv`, `counts.csv`. `per_agent.parquet` and the trajectories (`experiments/thor/`) are not
committed.

![scenes](figures/scenes.png)

## Results: zero-shot (8 s, 2+ pedestrian windows)

### moving_all (64 min, moving robot)

| | ADE all (2,940) | ADE near < 2 m (1,115) | Min distance near < 2 m | Clearance err near < 2 m | Overlap near < 2 m |
|---|---|---|---|---|---|
| Real | 0 | 0 | 1.436 | 0 | 0.2% |
| **STREAM † v2** | **0.978** [0.936, 1.022] | **1.030** | 1.466 | **0.505** | 14.1% |
| STREAM † v2 robot-blind | 0.974 | 1.026 | 1.386 | 0.548 | 21.6% |
| STREAM † v2 mirrored | 0.993 | 1.040 | 1.400 | 0.559 | 21.3% |
| STREAM † v2 time-shifted | 1.002 | 1.058 | 1.411 | 0.552 | 19.8% |
| STREAM † | 0.995 | 1.047 | 1.459 | 0.526 | 16.0% |
| SFM † | 1.656 | 1.872 | 1.932 | 0.649 | 0% |
| SFM † robot-blind | 1.543 | 1.566 | 1.537 | 0.773 | 24.2% |
| ORCA † | 1.663 | 1.670 | 1.620 | 0.727 | 0.3% |
| CV | 1.689 | 1.636 | 1.775 | 0.744 | 13.6% |

Paired differences, STREAM † v2 (per seed, 8 s; all meet the claim rule unless noted):

| Comparison | Slice | Min distance | Clearance err | Overlap | ADE |
|---|---|---|---|---|---|
| seen − blind | near < 2 m | +0.089 / +0.078 / +0.072 | −0.043 / −0.037 / −0.048 | −0.073 / −0.074 / −0.077 | +0.011 / +0.011 / −0.010 (**no claim**) |
| seen − blind | moving & near < 2 m | +0.082 / +0.073 / +0.063 | −0.037 / −0.032 / −0.045 | −0.070 / −0.075 / −0.074 | – |
| seen − time-shifted | near < 2 m | +0.058 / +0.053 / +0.053 | −0.046 / −0.046 / −0.047 | −0.052 / −0.061 / −0.059 | −0.025 / −0.026 / −0.033 (lower) |
| seen − mirrored | near < 2 m | +0.072 / +0.063 / +0.064 | −0.055 / −0.050 / −0.055 | −0.066 / −0.072 / −0.077 | no claim |

- The same holds on all 2+ windows and on near < 3 m, at 4.8 s too, and for STREAM † (seen − blind, near < 2 m:
  +0.053 to +0.075 m, overlap −5.5 to −6.3 points).
- **Time-shifted − blind:** the shifted node pushes pedestrians slightly away (+0.02–0.03 m) and **raises ADE**
  (+0.02 to +0.04 m near the robot, all seeds). A robot node at the wrong place costs accuracy; at the right place it
  does not.
- **v2 vs STREAM †:** v2 overlaps the robot less (near < 2 m: −1.3 to −2.2 points, all seeds). ADE has a claim only at
  4.8 s (−0.003 to −0.017).

**Reading.**
- Zero-shot STREAM's prediction depends on where the moving robot actually is, in the direction of real pedestrians:
  more clearance and fewer overlaps. Clearance error improves.
- The response is weak. Real pedestrians almost never come within 0.7 m of the robot's centre (0.2%), while STREAM † v2
  still does in 14% of near-robot cases.
- STREAM treats the robot like a pedestrian it can pass close to. The robot's 0.5 m footprint is larger than a person's.
- ADE barely moves, because the robot affects few steps of few agents.

### stationary_all (parked robot) and hri_all (robot approaches and talks to participants)

| Set | ADE: v2 vs blind (8 s, 2+) | Near < 2 m: min distance | Near < 2 m: overlap |
|---|---|---|---|
| stationary | no claim at 8 s; 4.8 s −0.005 to −0.007 (lower, all seeds) | +0.11 to +0.16 m | 6.7% vs 16.5%; real 0.7% |
| **hri** | **−0.060 to −0.078** (lower, all seeds); near < 2 m −0.11 to −0.14 | – | – |

- **Stationary:** the same direction of response as for the moving robot.
- **HRI:** seeing the robot clearly helps ADE. In HRI, participants walk up to the robot and wait by it. A node there
  keeps STREAM's pedestrians near it instead of drifting (in the blind run the predicted pedestrians move on).
- In all sets STREAM † v2 is far more accurate than SFM/ORCA/CV (8 s ADE −0.31 to −0.79 m, all seeds) and overlaps the
  robot more than they do.

## Results: fine-tuning scaling (moving_test, held-out day 180522)

### Setup

- **Training data:** `src/datasets_preprocessing/thor_magni/stores.py`, all 20-step windows (stride 1) of the
  scenario-3 recordings of the train days. 4,668 windows, 32 min.
- Nested fractions by 50-step blocks (seed 42): 10 / 25 / 50 / 100% = 3.3 / 8.3 / 16.3 / 32.3 min.
- Validation = val day 170522.
- The robot is a plain node: replayed, never supervised (D2 found that a robot node type adds nothing).

| Arm | Recipe |
|---|---|
| `ft` | STREAM † v2 (`ep_rft_tsg_v2_s*`) + RFT with the **v2 recipe**: D2's RFT (20 × 50 steps, LR 5e-5, closed-loop selection incl. epoch 0) + the overlap hinge (weight 10, r 0.3 m). The hinge is ported from branch model-fixes into `train_stars_ma.py`; it is off by default. |
| `scr` | Random init, teacher-forced stage A (40 × 50 steps, LR 3e-4), then the same RFT |

- 3 seeds × 4 fractions × 2 arms = 24 runs, all complete.
- Every `ft` run selected an epoch > 0 (1–19).
- Controls for the 100% checkpoints: robot-blind, mirrored and time-shifted. Scripts: `runs/thor/ft.sh`,
  `enqueue_ft.sh`.

### 8 s, 2+ pedestrian windows (824 agents; within 2 m: 332)

| | ADE | Min distance near < 2 m (real 1.408) | Clearance err near < 2 m | Overlap near < 2 m (real 0.6%) |
|---|---|---|---|---|
| zero-shot STREAM † v2 | 0.863 [0.791, 0.936] | 1.376 | 0.425 | 14.4% |
| zero-shot v2 robot-blind / time-shifted | 0.859 / 0.882 | 1.302 / 1.309 | 0.468 / 0.469 | 21.1% / 20.3% |
| ft 10% | 0.759 | 1.295 | 0.338 | 11.4% |
| ft 25% | 0.721 | 1.310 | 0.347 | 11.9% |
| ft 50% | 0.701 | 1.336 | 0.337 | 11.0% |
| **ft 100%** | **0.699** [0.631, 0.779] | **1.416** | **0.334** | **7.2%** |
| ft 100% robot-blind | 0.715 | 1.181 | 0.418 | 22.0% |
| ft 100% mirrored | 0.747 | 1.171 | 0.433 | 23.4% |
| ft 100% time-shifted | 0.755 | 1.188 | 0.427 | 22.5% |
| scratch 10 / 25 / 50 / 100% | 1.104 / 0.978 / 0.875 / 0.817 | 1.20 / 1.21 / 1.20 / 1.15 | 0.49 / 0.45 / 0.45 / 0.45 | 26 / 24 / 25 / 25% |
| scratch 100% blind / mirrored / time-shifted | 0.835 / 0.837 / 0.831 | 1.16 / 1.16 / 1.15 | 0.43 / 0.44 / 0.44 | 25 / 25 / 25% |
| SFM † / ORCA † / CV | 1.409 / 1.364 / 1.532 | 1.70 / 1.35 / 1.70 | 0.42 / 0.48 / 0.69 | 0 / 0.6 / 14.5% |

### Claims (per seed, 8 s)

**ft vs zero-shot STREAM † v2:**
- ADE is lower at every fraction: 10% −0.09 / −0.13 / −0.09 m; 100% −0.15 / −0.18 / −0.16 m.
- Clearance error near the robot is lower from 25%.
- Overlap near the robot is lower only at 100% (−7 points).

**ft vs scratch:** lower at every fraction on ADE, near-robot clearance error and overlap.

| Fraction | ft − scratch, ADE (m, per seed) |
|---|---|
| 10% | −0.34 / −0.35 / −0.35 |
| 25% | −0.22 / −0.29 / −0.26 |
| 50% | −0.16 / −0.16 / −0.20 |
| 100% | −0.11 / −0.13 / −0.11 |

Scratch is worse than zero-shot STREAM † v2 at 10–25% (ADE), has no claim against it at 50–100%, and overlaps the
robot more at every fraction (+9 to +14 points).

**Is the fine-tuned response robot-specific?** Pedestrians within 2 m of the robot, ft 100%:

| Comparison | Min distance | Clearance err | Overlap | ADE |
|---|---|---|---|---|
| seen − blind | +0.240 / +0.241 / +0.225 | −0.073 / −0.091 / −0.088 | −0.146 / −0.155 / −0.143 | no claim (−0.015 to −0.027) |
| **seen − time-shifted** | +0.241 / +0.231 / +0.213 | −0.096 / −0.097 / −0.086 | −0.166 / −0.149 / −0.142 | **−0.050 / −0.053 / −0.047** (lower) |
| seen − mirrored | +0.25 / +0.26 / +0.23 | lower | lower | no claim |
| time-shifted − blind | no claim | no claim | no claim | no claim |

The same holds on the moving & near < 2 m slice. A robot node in the wrong place is worth nothing. The gain needs the
robot where it actually is, so it is a robot response, not a scene landmark. This is the PeRoI phantom test's opposite
outcome: there the robot always stood in one place, while here it moves across the room.

**Scratch 100%: no robot response.** Seen − blind and seen − time-shifted have no claim for clearance, clearance error
or overlap. Its overlap near the robot is 25%, the same as with the robot removed. 32 min of data is not enough to
learn to avoid the robot from scratch. Pretraining on human crowds provides the avoidance that fine-tuning then
sharpens.

## Answer

- **Does STREAM respond to a moving robot?** Yes. Zero-shot STREAM † and STREAM † v2 give the robot node more berth
  than a blind or wrongly placed node, in all 3 seeds. This is the first demonstrable robot-specific response in this
  project: PeRoI could not show one, but THÖR's moving robot and dense tracked crowd can.
- **But zero-shot it under-avoids.** Near-robot overlap is 14% vs real 0.2–0.6%, and it does not improve ADE.
- **Fine-tuning on 32 min of moving-robot data teaches a stronger and robot-specific response.**
  - The response is about 3× larger in clearance: +0.23 m vs +0.08 m.
  - Overlap halves to 7%. Minimum distance near the robot matches real (1.42 vs 1.41 m).
  - The time-shifted control shows it is tied to the robot's true position.
  - It also cuts ADE by 0.16 m (19%).
- Pretraining matters. Scratch learns no robot response, and fine-tuning beats scratch at every fraction.

## Caveats

- **One robot, one lab.** The robot is slow (median 0.15–0.3 m/s, teleoperated). Participants knew it was part of the
  experiment.
- **No walls or obstacles for any model.** The room has 2–3 obstacles, and part of every model's error is walking
  around them.
- **Positions are restored helmet centroids** (head, not body centre). Tracking glitches were removed by the filters
  above, and some head sway remains.
- **Oracle goals are trip ends at goal stations.** This differs from ETH/UCY scene exits.
- **Robot radius 0.5 m** for SFM/ORCA and the overlap threshold, taken from its marker extent. Overlap is a
  centre-distance proxy.
- **Fine-tuning test data is a single day** (4 recordings, 332 agents near the robot at 8 s). Zero-shot claims use all
  16 moving recordings.
- **Data version.** The v1.1 CSVs were used; v2.0 adds videos and maps but, per its description, the same motion
  capture.

## Reproduce

```bash
source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate; export PYTHONPATH=src:simplenavsim/scripts
python -I src/datasets_preprocessing/thor_magni/convert.py <unzipped dir> datasets/thor_magni
python -m datasets_preprocessing.thor_magni.stores
bash runs/thor/enqueue_eval.sh; bash runs/thor/enqueue_ft.sh; bash runs/thor/keeper.sh   # gpu queue (USE_DEV option)
python simplenavsim/scripts/thor_bench.py metrics --set moving_all; python simplenavsim/scripts/thor_bench.py stats --set moving_all
python simplenavsim/scripts/thor_tables.py zeroshot > results/thor_magni_2026-12-09/tables.md
```

`runs/` is gitignored. The queue scripts are copies of `runs/peroi`'s with a `USE_DEV` file option (one of the at
most 2 nodes on gpu-dev).

## Follow-up 1: forgetting on human-only crowds (`scorecard/`)

**Setup.**
- Scorecard: `simplenavsim/scripts/scorecard.py`, copied from branch model-fixes along with the `stream_ck_` method in
  `paper_bench`.
- Held-out sets: ETH/UCY (549 windows) and STEPS test (600 windows); 3 seeds × 5 rollouts.
- Comparison: `thor_ft_f100` vs STREAM † v2 (`ep_rft_tsg_v2`).
- Tables: `scorecard/forgetting_levels.md` (levels) and `scorecard/forgetting.md` (paired, claim rule).

**Result: forgetting is severe.** Every row below meets the claim rule (all 3 seeds).

| | ETH/UCY v2 | ETH/UCY ft 100% | STEPS v2 | STEPS ft 100% |
|---|---|---|---|---|
| ADE 4.8 s | 0.414 | 0.725 | 0.097 | 0.386 |
| ADE 8 s | 0.708 | **1.444** | 0.124 | **0.744** |
| ADE 12 s | 1.032 | 2.370 | 0.145 | 1.146 |
| Speed ratio (sim / real) | 0.92 | **1.55** | 0.41 | **2.77** |
| Goal reached % | 83.7 | 97.6 | 73.6 | 97.6 |
| Frozen % | 10.6 | 0.0 | 6.3 | 0.0 |
| Overlap < 0.2 m % | 4.2 | 5.5 (no claim) | 0.0 | 2.7 (higher) |
| Group cohesion − real (pp) | +9.0 | −12.8 | +1.3 | −30.0 |

After fine-tuning on THÖR, everyone walks briskly to the goal. That is the lab's behaviour: every participant walks
goal to goal at about 1.1 m/s. The model has lost slow, standing and group behaviour, so 8 s ADE doubles on ETH/UCY
and grows sixfold on STEPS. **The THÖR-fine-tuned model must not replace STREAM † v2 as a general crowd simulator.**

Remedy queued: mix fine-tuning (`runs/thor/ft.sh mix`, `configs/stars_ma/thor/mix_f100.yaml`). It uses the same
recipe as ft on THÖR windows plus STREAM † v2's own pretraining datasets (STEPS, PTDPES, MADRAS, Grand Central). The
THÖR weight is 37.6, which gives an equal expected share of windows. It is evaluated on moving_test (with controls),
the scorecard and PeRoI.

## Follow-up 2: transfer to PeRoI (`peroi_transfer/robot_test`, D2's bench and windows)

**Setup.**
- Tool: `peroi_bench.py` with `PEROI_OUT`, so D2's outputs are untouched.
- Controls: robot-blind, mirrored, and time-shifted (`peroi.SHIFT_S`).
- The PeRoI robots are stationary at one spot except for 57 moving-robot windows (33 agents in 2+ windows at 8 s), so
  the time-shifted control is identical to the real robot on stationary windows. On PeRoI the mirror is the
  informative control.
- PeRoI definitions are kept: robot radius 0.3 m, overlap < 0.5 m, near = real clearance < 2 m.

**8 s, 2+ pedestrian windows (1,048 agents; near 117; avoid 302):**

| | ADE | Near: clearance | Near: clearance err | Near: overlap | Avoid: lateral err |
|---|---|---|---|---|---|
| Real | 0 | 1.381 | 0 | 5.1% | 0 |
| STREAM † v2 | 0.933 | 1.400 | 0.195 | 5.6% | 0.654 |
| STREAM † v2 blind / mirrored | 0.936 / 0.940 | 1.368 / 1.367 | 0.210 / 0.203 | 10.5% / 10.0% | 0.66 |
| THÖR ft 100% | **0.838** | 1.520 | 0.225 | 1.5% | 0.592 |
| THÖR ft 100% blind / mirrored | 0.825 / 0.846 | 1.370 / 1.376 | 0.198 / 0.201 | 9.7% / 8.9% | 0.555 / 0.569 |
| SFM † / ORCA † | 1.117 / 1.177 | 1.49 / 1.36 | 0.20 / 0.25 | 0.9% / 0% | 0.53 / 0.44 |

**Claims** (all 3 seeds):

- **Zero-shot v2, seen − blind, near the robot:** clearance +0.03 to +0.04 m, overlap −4 to −6 points. The same holds
  against the mirror. A small but real response, consistent with THÖR.
- **THÖR-ft, seen − blind and seen − mirror, near the robot:**
  - Clearance +0.11 to +0.17 m, overlap −6 to −9 points. On "avoid" pedestrians, clearance +0.04 to +0.05 m.
  - **But lateral-deviation error gets worse:** +0.08 to +0.15 near the robot, +0.03 to +0.05 for avoid pedestrians.
  - ADE has no claim.
  - The learned response carries over in direction but overshoots for PeRoI. Its pedestrians pass closer to the robot
    (real overlap 5%) than THÖR's participants did; the ft model's 1.5% is below real.
- **THÖR-ft vs v2:** ADE is lower (−0.09 to −0.10 m, all seeds; avoid −0.07 to −0.13), **and it is equally lower
  robot-blind** (ft blind − v2 blind: −0.10 to −0.12). This gain is not robot-related. It is general adaptation (THÖR
  taught faster, goal-directed walking, which suits PeRoI's 1.45 m/s pedestrians).
- **Moving PeRoI robot** (33 agents): no claim for any control.

## Follow-up 3: mix fine-tuning as the forgetting remedy (`thor_mix_f100_s{1,2,3}`)

**Setup.**
- Recipe: ft's (from STREAM † v2, RFT + overlap hinge, 20 × 50 steps of ≤ 512 nodes).
- Data: THÖR moving-robot windows (100%) + STREAM † v2's pretraining data (STEPS, PTDPES, MADRAS, Grand Central),
  weighted for an equal expected share (`configs/stars_ma/thor/mix_f100.yaml`).
- Validation: both validation sets.
- All 3 runs completed; the selected epochs were 15–17.

**THÖR moving_test, 8 s, 2+ windows** (824 agents; 332 within 2 m):

| | ADE | Near: ADE | Near: min distance (real 1.408) | Near: clearance err | Near: overlap (real 0.6%) |
|---|---|---|---|---|---|
| STREAM † v2 | 0.863 | 0.847 | 1.376 | 0.425 | 14.4% |
| ft 100% | 0.699 | 0.725 | 1.416 | 0.334 | 7.2% |
| **mix 100%** | **0.695** | **0.698** | 1.324 | 0.370 | 12.4% |
| mix 100% robot-blind | 0.704 | 0.718 | 1.224 | 0.430 | 22.5% |
| mix 100% time-shifted | 0.720 | 0.738 | 1.219 | 0.433 | 22.0% |

Claims (all 3 seeds):
- **mix seen − blind, near the robot:** min distance +0.09 to +0.11 m, clearance err −0.06, overlap −9 to −11 points.
  The same holds with the moving robot near.
- **mix seen − time-shifted:** min distance +0.09 to +0.12 m, overlap −7 to −11 points, and ADE −0.02 to −0.03 overall
  (near: −0.04 to −0.05).
- **Time-shifted − blind:** no claim on clearance or overlap. **So the robot-specific response is kept.**
- **mix − v2:** ADE −0.16 to −0.18 overall and −0.14 to −0.15 near the robot; clearance err −0.04 to −0.07.
- **mix − ft:** ADE no claim. The response is about half of ft's: near min distance −0.07 to −0.13 and overlap +4 to
  +7 points vs ft.

**Forgetting** (`scorecard/forgetting*.md`; mix vs v2, claim in all 3 seeds unless noted):

| | v2 | ft 100% | mix 100% |
|---|---|---|---|
| ETH/UCY ADE 4.8 s / 8 s / 12 s | 0.414 / 0.708 / 1.032 | 0.725 / 1.444 / 2.370 | 0.444 / 0.795 / 1.236 (+0.06 to +0.13 at 8 s) |
| ETH/UCY speed ratio / frozen % / goal % | 0.92 / 10.6 / 83.7 | 1.55 / 0.0 / 97.6 | 1.10 / 4.6 / 90.2 |
| ETH/UCY overlap / close % | 4.2 / 15.2 | 5.5 / 16.8 | 4.4 / 15.2 (no claim) |
| ETH/UCY cohesion − real (pp) | +9.0 | −12.8 | +0.7 |
| STEPS ADE 4.8 s / 8 s / 12 s | 0.097 / 0.124 / 0.145 | 0.386 / 0.744 / 1.146 | 0.099 / 0.127 / 0.150 (+0.002 to +0.005) |
| STEPS speed ratio / overlap / close % | 0.41 / 0.0 / 0.2 | 2.77 / 2.7 / 7.5 | 0.44 / 0.1 / 0.2 (no claim) |

Mixing removes almost all of the forgetting:
- **STEPS** is unchanged in practice (+0.002 to +0.005 m ADE).
- **ETH/UCY** keeps a residual cost of 8 s ADE +0.06 to +0.13 m (+9 to 19%). Mix walks faster than real (speed ratio
  1.10) where v2 was slower (0.92); it freezes less and keeps walking groups closer to real.

**PeRoI transfer (mix):**
- Seen − blind and seen − mirror near the robot: min distance +0.05 to +0.07 m, overlap −6 to −8 points (3.6% vs
  11%; real 5.1%) — all 3 seeds.
- Unlike ft, lateral error does not get worse (no claim).
- ADE vs v2: no claim.

**Verdict.** Mix fine-tuning keeps a real, robot-specific response (half of ft's), matches ft's THÖR accuracy, and
avoids almost all of the forgetting. A small ETH/UCY cost remains.

Next (queued): the same mix fine-tune from STREAM-rf (`mf_rf_last`, weights-v4, the recommended simulator), with rf's
recipe terms (speed-distribution 0.3, energy 0.5, 1,024 nodes) → `thor_rfmix_f100`. It gets the same evaluations, plus
zero-shot STREAM-rf on the same sets and D5's long-episode check (`mf_long.py`, recorded STEPS episodes) for v2, mix,
rf and rfmix.

## Follow-up 4: mix fine-tune from STREAM-rf (`thor_rfmix_f100_s{1,2,3}`) — candidate robot-aware simulator

**Setup.**
- Init: STREAM-rf (`mf_rf_last`, weights-v4).
- Data: the mix data and recipe of follow-up 3.
- rf's own training terms are kept: speed-distribution 0.3, energy score 0.5, 1,024 nodes. These two terms were ported
  from model-fixes into `train_stars_ma.py`; both are off by default.
- All 3 runs completed; the selected epochs were 17–20.
- Evaluations: as follow-up 3, plus zero-shot STREAM-rf on every set, plus D5's long-episode check (`mf_long.py`, 35
  recorded STEPS episodes of 4.8 min, 3 rollouts).
- The long-episode check is run with and without D7's delayed preferred-speed adapter `sp10`
  (`realism/speed_adapter.py`, copied from model-fixes).

### THÖR moving_test (8 s, 2+ windows, 824 agents / 332 within 2 m)

| | ADE | Near: min distance (real 1.408) | Near: clearance err | Near: overlap (real 0.6%) |
|---|---|---|---|---|
| STREAM-rf zero-shot | 0.878 | 1.376 | 0.437 | 14.8% |
| rf blind / time-shifted | 0.875 / 0.897 | 1.300 / 1.310 | 0.479 / 0.482 | 21.8% / 21.4% |
| **rfmix** | **0.730** | 1.312 | **0.369** | 13.4% |
| rfmix blind / time-shifted | 0.736 / 0.753 | 1.210 / 1.218 | 0.436 / 0.442 | 22.9% / 22.9% |
| mix (from v2) | 0.695 | 1.324 | 0.370 | 12.4% |

Claims (all 3 seeds):

| Comparison | ADE | Min distance near the robot | Clearance err | Overlap |
|---|---|---|---|---|
| rfmix seen − blind | no claim | +0.09 to +0.11 m (also with the moving robot near) | −0.06 to −0.07 | −8 to −11 points |
| rfmix seen − time-shifted | −0.02 to −0.03 | +0.09 to +0.10 m | −0.07 to −0.08 | −10 points |
| rfmix time-shifted − blind | no claim | no claim | no claim | no claim |
| zero-shot rf seen − blind / time-shifted | – | +0.06 to +0.09 m | lower | −6 to −8 points |
| rfmix − rf | −0.14 to −0.15 | −0.06 to −0.07 m | −0.06 to −0.07 | no claim |
| rfmix − mix | no claim | no claim | no claim | no claim |

- The time-shifted − blind result means the response depends on the robot's real position.
- On rfmix − rf: the response to the robot is stronger relative to its own blind control, but fine-tuning also moved the
  whole crowd closer to the robot paths, so the absolute near-robot overlap is not lower than zero-shot rf.

### Forgetting (`scorecard/forgetting*.md`; rfmix vs rf)

| | STREAM-rf | rfmix |
|---|---|---|
| ETH/UCY ADE 4.8 / 8 / 12 s | 0.433 / 0.741 / 1.085 | 0.458 / 0.822 / 1.273 |
| ETH/UCY speed ratio | 1.03 | 1.17 |
| ETH/UCY goal % / frozen % | 85.6 / 3.0 | 91.4 / 1.5 (frozen: no claim) |
| ETH/UCY overlap < 0.2 m % / close < 0.4 m % | 4.7 / 15.4 | 4.4 / 16.1 (no claim) |
| ETH/UCY cohesion − real (pp) | +8.6 | +3.1 |
| STEPS ADE 4.8 / 8 / 12 s | 0.105 / 0.135 / 0.160 | 0.106 / 0.137 / 0.162 (no claim) |
| STEPS speed ratio / frozen % | 1.04 / 2.6 | 1.19 / 2.1 (no claim) |

Claims on ETH/UCY, rfmix vs rf:

| Metric | rfmix − rf |
|---|---|
| ADE 4.8 s | +0.016 to +0.043 m |
| ADE 8 s | +0.06 to +0.12 m (+8 to 16%) |
| ADE 12 s | +0.15 to +0.26 m |
| Speed ratio | +0.09 to +0.17 |
| Speed W1 | +0.01 to +0.04 |
| Spread / error | +0.04 to +0.07 |
| Cohesion gap | −3 to −8 pp (closer to real) |
| Goal reached | +4 to +7 pp |

**STEPS:** no claim on any metric.

### Long episodes (D5's check, recorded STEPS; `long/long_mix.md`)

| | Stalled % | Mean speed | Frozen % | Stall bout (s) | Dwell median (s) | Pairs < 0.3 m |
|---|---|---|---|---|---|---|
| Real | 23.0 | 0.249 | 8.9 | 14.4 | 8.2 | 1.22 |
| STREAM † v2 | 42.8 | 0.176 | 14.5 | 79.4 | 71.5 | 3.04 |
| mix (v2) | 42.1 | 0.191 | 13.9 | 77.4 | 72.6 | 2.74 |
| STREAM-rf | 35.3 | 0.263 | 10.2 | 21.9 | 61.7 | 2.79 |
| **rfmix** | 34.7 | 0.280 | 9.9 | 16.0 | 57.8 | 2.20 |
| STREAM-rf + sp10 | 25.4 | 0.281 | 7.9 | 14.8 | 47.1 | 2.82 |
| **rfmix + sp10** | 24.0 | 0.301 | 7.4 | 10.7 | 41.5 | 2.19 |

- **rfmix vs rf:** no claim on any long-episode metric. **rfmix vs v2** has claims on stalled −7 to −10 pp, speed
  +0.08 to +0.11 m/s, frozen −3 to −6 pp and stall bout −55 to −70 s, but also NN W1 +0.10 to +0.13 (worse).
- **mix (from v2) vs v2:** no claim on any metric. Mixing does not change long-episode behaviour.
- **rfmix + sp10 vs rfmix:** stalled −6 to −19 pp, frozen −1 to −5 pp, dwell −7 to −30 s, and speed +0.01 to +0.04
  m/s, but NN W1 +0.06 to +0.11 (worse), all claims. This is the same pattern as rf + sp10 in D7.
- **rfmix + sp10 vs rf + sp10:** only NN W1 has a claim (+0.07 to +0.10, worse).

### PeRoI transfer (8 s, 2+ windows; near 117 agents)

- **rfmix seen − blind and seen − mirror, near the robot:** min distance +0.06 to +0.08 m, overlap −7 to −9 points
  (2.1% vs 10%; real 5.1%). Clearance and lateral error: no claim.
- **Zero-shot rf, seen − blind:** min distance +0.03 to +0.04 m, overlap −4 to −6 points.
- **rfmix vs rf:** no claim on ADE or near-robot metrics.

### Verdict

**rfmix is the candidate robot-aware simulator model.**

1. It keeps a robot-specific response. Seen vs blind and seen vs time-shifted both hold in all seeds, and the
   time-shifted robot is worth nothing.
2. It keeps rf-level realism. Long episodes show no claim vs rf with or without sp10, and STEPS shows no claim on any
   scorecard metric.
3. Forgetting is small: STEPS none; ETH/UCY 8 s ADE +0.06 to +0.12 m, with somewhat faster walking (speed ratio 1.17
   vs 1.03).
4. It is much more accurate on THÖR's robot scenes (ADE −0.15 m vs rf) and transfers a correct-direction response to
   PeRoI.

**Caveats.**
- Its near-robot overlap on THÖR (13%) is still far above real (0.6%). The robot response is real but weaker than
  people's.
- Long-episode NN W1 is worse than v2's.
- The ETH/UCY cost should be weighed against the robot response when choosing between rf and rfmix.

For crowd simulation with a robot: use **rfmix + sp10**.

## Follow-up 5: pedestrian–robot overlap hinge in the rfmix fine-tune (vs rfmix)

**Change.** `robot_overlap_hinge` in `train_stars_ma.py` (`--rft-robot-overlap-weight`, radius 0.75 m = pedestrian
0.25 + robot 0.5). It acts on the executed RFT rollout between every supervised pedestrian and its window's replayed
robot. The radius is capped at the pair's closest true approach; the robot is never supervised.

**Arms** (all from `mf_rf_last` with the rfmix recipe; matched control = rfmix):

| Arm | Normalisation | Weight | Seeds |
|---|---|---|---|
| `ro10`, `ro30` | All supervised pedestrian-steps (diluted by the human-only half of the mix) | 10, 30 | 1–2 (seed 3 was cancelled when the normaliser was changed; ro30 seed 3 is now queued) |
| `ro300n`, `ro1000n` | Pedestrian-steps of robot windows only (`--rft-robot-overlap-norm robot`) | 300, 1000 | 1–3 |

The ro300n/ro1000n weights were set from the hinge's measured size. At weight 10 the normalised hinge was only about
4e-5 to 2e-4 per step. Logged per epoch, the weighted term was 0.3–1.3% of the loss for ro300n and 0.6–6% for
ro1000n; it shrinks as the model learns to keep away from the robot. For ro10 it was ≤ 0.2%.

**Run note.** The ro10/ro30 training runs completed (status complete), but `ft.sh` was edited while they ran and its
last line failed, so `DONE` was set by hand.

### THÖR moving_test (8 s, 2+ windows; 332 agents within 2 m)

| | ADE | Near: ADE | Near: min distance (real 1.408) | Near: clearance err | Near: overlap (real 0.6%) | Near: lateral err |
|---|---|---|---|---|---|---|
| rfmix | 0.730 | 0.724 | 1.312 | 0.369 | 13.4% | 0.561 |
| ro10 (2 seeds) | 0.725 | 0.729 | 1.374 | 0.345 | 9.0% | 0.581 |
| **ro30 (2 seeds)** | 0.733 | 0.736 | **1.410** | **0.339** | **5.9%** | 0.573 |
| ro300n | 0.769 | 0.783 | 1.482 | 0.332 | 3.2% | 0.625 |
| ro1000n | 0.784 | 0.815 | 1.531 | 0.347 | 2.4% | 0.664 |

All arms keep the robot-specific response: seen − blind and seen − time-shifted are claims on min distance,
clearance err and overlap. The response grows with the weight; near the robot, seen − blind min distance is +0.25 to
+0.27 m for ro300n.

**vs rfmix:**

| Arm | Overlap | Min distance | ADE | Near: ADE | Lateral err |
|---|---|---|---|---|---|
| ro300n (claims) | −9 to −12 points | +0.16 to +0.18 m | +0.02 to +0.05 m (worse) | +0.05 to +0.07 (worse) | no claim |
| ro1000n (claims) | −10 to −12 points | +0.21 to +0.23 m | +0.04 to +0.07 m (worse) | – | +0.08 to +0.12 (worse) |
| ro30 (seeds 1–2) | −6 to −8 points | +0.09 to +0.11 m | +0.005 / −0.009 (no effect) | – | – |

- **ro300n** overshoots the min distance. Clearance error has no claim.
- **ro30** matches the real min distance with no ADE effect in its 2 seeds.

### Forgetting (`scorecard/robot_hinge*.md`, vs rfmix)

**ro300n / ro1000n:**
- ADE on ETH/UCY and STEPS: no claim.
- **Pedestrian–pedestrian overlap and close passes on ETH/UCY are lower** (claim): overlap 4.4 → 2.4 / 1.8%, close
  passes 16.1 → 10.4 / 9.2%.
- Speed ratio moves toward 1:
  - ro300n: ETH/UCY 1.17 → 1.13 and STEPS 1.19 → 1.05 (claims).
  - ro1000n: ETH/UCY 1.16 and STEPS 1.03 (no claim).

**ro30, seeds 1–2:**
- ETH/UCY ADE at 8 s: +0.013 / +0.036.
- Pedestrian overlaps and close passes lower.
- STEPS ADE: −0.001 / −0.005.

### Long episodes (vs rfmix; with sp10 in brackets)

- **ro300n:** no claim.
- **ro1000n:** no claim; with sp10, mean speed is lower (−0.02 to −0.04 m/s).
- **ro30 (seeds 1–2):** stalled +3 pp in both seeds.

Stalled %:

| | rfmix | ro300n | ro1000n | ro30 | Real |
|---|---|---|---|---|---|
| Without sp10 | 34.7 | 36.1 | 37.0 | 37.4 | 23.0 |
| With sp10 | 24.0 | 25.6 | 28.1 | 27.2 | 23.0 |

### PeRoI transfer (near 117 agents)

| | Near overlap (real 5.1%) | Min distance (real 1.38) | ADE |
|---|---|---|---|
| rfmix | 2.1% | 1.44 | – |
| ro300n | 0.3% | 1.50 | no claim vs rfmix |
| ro1000n | 0.1% | 1.52 | no claim vs rfmix |

The penalty pushes PeRoI further past real: those pedestrians pass closer to the robot.

### Verdict

**Neither ro300n nor ro1000n is adopted.**
- They cut near-robot overlap toward real (13% → 2–3%) and reduce pedestrian overlaps on ETH/UCY.
- But they **break THÖR ADE** (+0.02 to +0.07 m, claim) and overshoot the real min distance on THÖR and PeRoI.

**The diluted ro30 is the best trade-off so far**, on seeds 1–2:
- overlap 13% → 6%;
- min distance equal to real;
- no ADE effect on THÖR;
- lower pedestrian overlaps on ETH/UCY;
- costs: ETH/UCY ADE +0.01–0.04 and long-episode stalls +3 pp.

**Its third seed is queued.** It is adopted only if all 3 seeds agree.

### ro30 seed 3: verdict (3 seeds, vs rfmix)

| | rfmix | **ro30** | Real |
|---|---|---|---|
| THÖR ADE 8 s | 0.730 | 0.729 (no claim) | – |
| THÖR near: min distance | 1.312 | **1.411** (+0.09 to +0.11) | 1.408 |
| THÖR near: clearance err | 0.369 | 0.336 (−0.03 to −0.04) | 0 |
| THÖR near: overlap | 13.4% | **5.7%** (−7 to −8 points) | 0.6% |
| THÖR near: ADE / lateral err | 0.724 / 0.561 | 0.735 / 0.568 (no claim) | – |
| ETH/UCY ADE 4.8 / 8 s | 0.458 / 0.822 | 0.470 (+0.01) / 0.844 (no claim) | – |
| ETH/UCY ped overlap / close % | 4.4 / 16.1 | 3.1 / 12.1 (lower) | – |
| ETH/UCY / STEPS frozen % | 1.5 / 2.1 | 2.4 / 3.6 (+1 to +2 pp) | 0 |
| STEPS ADE 4.8 s | 0.106 | 0.104 (−0.001 to −0.003) | – |
| Long: stalled % (+ sp10) | 34.7 (24.0) | 38.2 (+3 to +4 pp) (sp10: 28.7, no claim) | 23.0 |
| Long: NN W1 (+ sp10) | – | lower (better) in both | – |
| PeRoI near overlap / min distance | 2.1% / 1.44 | 0.7% / 1.47 (no claim vs rfmix) | 5.1% / 1.38 |

Values in brackets are the paired differences ro30 − rfmix. All listed claims hold in all 3 seeds; "no claim" means
the 3 seeds do not agree.

- **Controls:** seen − blind and seen − time-shifted are claims on min distance (+0.18 to +0.20 m), clearance err and
  overlap (−15 to −17 points). Against the time-shifted robot, ADE is also lower (−0.04).

**Verdict: adopt ro30 (`thor_rfmixro30_f100`, diluted normalisation, weight 30) as the robot-aware simulator in
place of rfmix, used with sp10.**
- It halves near-robot overlap on THÖR (13% → 6%; real 0.6%) and matches the real near-robot min distance.
- THÖR ADE and lateral error are unchanged, and ETH/UCY 8 s ADE has no claim.
- Costs: ETH/UCY ADE at 4.8 s +0.01 m (+2%); freezing +1 to +2 pp; long-episode stalls +3 to +4 pp without sp10
  (no claim with sp10).

## Correction: the lone-pedestrian slowdown (D2 and this study) is a decoder artefact

**Cause** (branch model-fixes round 7, commit 3c1cf5b). `TrajectoryDecoder.decode` skipped the social layer and its
LayerNorm when a *whole batch* had no edges. This study ports the switch `decoder.always_social` (off by default) to
`stars_ma_model.py`; `peroi_bench` runs it via the method prefix `fx_`. Outputs are in `peroi_transfer/{robot_test,
norobot_test}`.

### Which evaluations were affected

- An edge check over all batches finds **no edge-less batch in any THÖR set**: every THÖR window has 2+ people and
  they stay within the 10 m graph radius. All THÖR results stand.
- On PeRoI, only batches of lone windows **without a robot node** are edge-less: robot-blind `robot_test`, 4 batches;
  `norobot_test`, 2 batches.
- With `fx`:
  - multi windows are bit-identical (all |Δ| < 0.001);
  - robot-seen lone windows are identical (the robot node supplies an edge).

### Corrected PeRoI lone pedestrians, 8 s ADE (pooled over 3 seeds; claim = all 3 seeds)

| Model | norobot lone (110) | robot_test lone, seen (156) | robot_test lone, blind | Lone, blind − seen with fx |
|---|---|---|---|---|
| SFM † | 1.00 | 1.01 | – | – |
| STREAM † | **1.92 → 0.84** | 0.86 | 2.45 → 0.88 | no claim |
| STREAM † v2 | 1.92 → 0.82 | 0.85 | 2.45 → 0.86 | no claim |
| STREAM-rf | 1.88 → 0.87 | 0.89 | 2.36 → 0.90 | no claim |
| PeRoI ft 100% (D2) | 2.21 → 0.76 | 0.53 | **2.99 → 0.73** | seen better (−0.18 to −0.25) |
| THÖR ft 100% | 2.02 → 0.74 | 0.77 | 2.63 → 0.78 | no claim |
| mix / rfmix | 1.92 → 0.82 / 1.89 → 0.87 | 0.85 / 0.87 | 2.43 → 0.86 / 2.37 → 0.89 | no claim |

In the corrected (fx) runs:
- Every STREAM model beats SFM on lone pedestrians, on norobot and robot_test, in all 3 seeds. The one exception is
  STREAM-rf, which has no claim.
- **D2's lone-pedestrian claims are artefacts:** "STREAM † lone 1.92 vs SFM 1.00", "seen vs blind helps only lone
  pedestrians", "any extra node, even a mirrored one, fixes it", and "fine-tuning makes lone worse (2.45 → 3.0)" all go.
  Their conclusions do not change:
  - with fx, seen − blind on lone pedestrians has no claim for the zero-shot models, the same as on multi;
  - D2's multi-window findings (no zero-shot robot response on PeRoI; the fine-tuned robot node acts as a landmark)
    are unaffected;
  - PeRoI-ft's seen − blind gain on lone pedestrians (−0.18 to −0.25) matches its multi-window landmark gain.

## Follow-up 6: does ro30 over-yield to SimpleNavSim's 0.3 m robot? (`simrobot/`, `thor_simrobot.py`)

**Question.** D3b found that policies trained in ro30 + sp10 transfer worse. A possible confound: ro30's penalty
assumed a 0.5 m robot, while SimpleNavSim's robot is 0.3 m. So ro30 pedestrians may keep too much distance from the sim
robot.

**Setup.** D5's robot scenes (imported unchanged via `mf_long`):
- 70 episodes of 60 s on the recorded STEPS atrium windows;
- SimpleNavSim robot of radius 0.3 m;
- D5's pedestrian-entry rule near the robot (`robot_aware`) on.

Crowd models: STREAM † (`ep_rft_tsg`), STREAM-rf, rfmix and ro30, each with and without sp10, 3 training seeds.
References: replay (non-reacting), SFM and ORCA.

Two robot drivers:
1. **The v4 CMA-ES planner** (`cmaes_stream_s0`).
2. **A blind robot** that ignores pedestrians and drives straight to its goal at 0.8 m/s (and 0.4 m/s, seed 1). Any
   clearance must come from the pedestrians yielding. SimpleNavSim ends an episode at the first contact.

### Results (pooled over seeds)

| Robot / crowd | Min centre distance per encounter (< 2 m) | Contact < 0.55 m | Episodes ending in a pedestrian contact |
|---|---|---|---|
| planner: STREAM † / rf / rfmix / ro30 (± sp10) | 1.46–1.47 | 0% | 0% |
| blind 0.8 m/s: replay (no reaction) | 1.19 | 17% | 39% |
| blind 0.8 m/s: STREAM † | 1.19 | 16% | 37% |
| blind 0.8 m/s: STREAM-rf | 1.18 | 16% | 36% |
| blind 0.8 m/s: rfmix | 1.19 | 16% | 37% |
| blind 0.8 m/s: **ro30** | 1.18 | 16% | 36% |
| blind 0.8 m/s: SFM † / ORCA † | 1.23 / 1.11 | 7% / 2% | 17% / 4% |
| blind 0.4 m/s (seed 1): replay / STREAM † / rfmix / ro30 / SFM | 1.20 / 1.16 / 1.18 / 1.18 / 1.25 | 19 / 17 / 15 / 15 / 2% | 50 / 44 / 40 / 39 / 7% |

- **Warm-up is not the cause.** In the attribution runs (seed 1), no STREAM contact involved a pedestrian still on its
  recorded warm-up; for replay, 8 of 27 did. The median age of a hit pedestrian is 4–7.5 s.
- **Speed near the robot vs elsewhere:**
  - All STREAM variants: 1.1–1.5 for STREAM variants; their pedestrians do not slow down near it.
  - SFM / ORCA: 4–7.
  - ro30 is the lowest STREAM variant (1.24 vs rfmix 1.43), but the CIs overlap.

### Answer

**No over-yielding.** In SimpleNavSim, ro30 pedestrians give the 0.3 m robot the same clearance as rfmix, STREAM-rf
and STREAM †. Per encounter the min distance is identical (1.18–1.19 m), as is the contact rate.
- With a robot that does not avoid them, all STREAM-family crowds yield hardly at all: contact-ended episodes are
  36–37% vs 39% for a non-reacting replay crowd, and 17% for SFM.
- ro30 yields at most slightly more than rfmix: 36 vs 37% at 0.8 m/s; 39 vs 40% at 0.4 m/s with one seed.
- So the 0.5 m penalty radius cannot explain D3b's worse transfer, and **a radius-matched `ro30r03` is not warranted**.
  It was not queued; the arm is defined in `runs/thor/ft.sh` as `rfmixro30r03`.

**In this closed loop with a moving robot, STREAM's robot response is much weaker than on the replay benches.** Other
differences between ro30 and rfmix are more likely causes of D3b's result: long-episode stalls +3 to +4 pp and
freezing +1 to +2 pp.

**Caveats.**
- The blind-robot test measures yielding to a robot that drives *into* people at 0.4–0.8 m/s. On THÖR the robot was
  slower and people approached it.
- 70 episodes per model and seed.
