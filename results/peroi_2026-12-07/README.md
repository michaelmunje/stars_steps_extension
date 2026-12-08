# PeRoI: STREAM and pedestrian responses to a robot (D2, RQ2), 2026-12-07

Branch `peroi`, worktree `/scratch/09865/mmunje/stars-peroi`. **Status: complete (steps 1-4).**

Question: STREAM is trained only on human trajectories. How well does it model how pedestrians respond to a robot, and
how much does fine-tuning on robot-interaction data add?

## Data: PeRoI

PeRoI (Agrawal et al., ICRA 2026, arXiv 2503.16481; Zenodo 10.5281/zenodo.18876411, CC BY 4.0). The Zenodo README
calls the archive a **"Dataset Sample"**. The paper reports 142 h and 18,669 trajectories; this sample has 27 no-robot
recordings (~66 h of wall time), 5 stationary-robot recordings (~5.1 h) and 1 moving-robot recording (Go1, 24.5 min).
It was recorded with a fixed overhead camera at 15 Hz over an outdoor junction of pathways on a university campus.
Per-pedestrian `Robot_Influence` labels (avoid / neutral / attract) were **assigned by hand from observed behaviour**,
so a label also reflects the pedestrian's future. Scenes are sparse: the mean cohort is about 3 pedestrians, and 61.6
pedestrian-hours of tracks in total.

![scene](figures/scene_overview.png)

### Conversion (`src/datasets_preprocessing/peroi/convert.py`, run with `python -I` on the unzipped archive)

Output is in `datasets/peroi/` (= `/scratch/09865/mmunje/trajectory_forecasting/datasets/peroi`):

| File | Content |
|---|---|
| `converted/<rec>.traj.parquet` | Pedestrians, canonical schema, 0.4 s steps |
| `robot/<rec>.robot.parquet` | The robot as a separate track (`track_id -1`, `is_robot`) |
| `tracks/` | Per-track influence label and robot type |
| `obstacles/` | Wall points |
| `splits.json`, `conversion_report.json` | Splits; per-recording counts and sanity statistics |

Recordings are renamed `norobot_<t>`, `stationary_<robot>_<t>` and `dynamic_dog_<t>`.

- **Units and time:** positions are metres. `Frame_Number` is epoch ms; the median gap is 66 ms (15 Hz). Step k is the
  recording's first frame + 0.4 k s.
- **Pedestrians:** positions are linearly interpolated at the grid times. The source tracks are already filtered: the
  0.4 s speed distribution (median 1.45 m/s, 90th percentile 2.1 m/s) matches ETH's (median 1.47 m/s), so no extra
  smoothing is applied. Source gaps up to 1.2 s are bridged; longer gaps are left missing; gaps over 3 s start a new
  track id. Labels never change within a pedestrian.
- **Stationary robots:** HSR, MPO700 ("Steve"), Go2 and Go1 ×2, at a constant position ((1.3, 13.3) to (1.6, 13.9)).
  The position is set at every step of the recording.
- **Moving robot (Go1):** robot positions exist only on frames that contain pedestrians, and the raw track jumps
  (0.4 s speed 99th percentile 11.7 m/s). Cleaning:
  - 120 samples more than 0.5 m from a ±0.5 s running median are dropped.
  - A ±0.4 s running mean is applied, then 0.4 s interpolation with gaps up to 1.2 s bridged.
  - Result: speed median 0.88 m/s, 90th percentile 1.9 m/s. About 4% of steps are still above 2.5 m/s.
  - 1,248 of the 3,572 steps in its span are missing; windows with the robot missing are dropped.

### Splits (fixed before any evaluation)

| Data | train | val | test |
|---|---|---|---|
| Stationary robot (by recording) | hsr_1737455747, go2_1737975940 | go1_1738146369 | steve_1737541545, go1_1738758438 |
| Moving robot (6 equal contiguous time chunks from its first valid sample) | chunks 1, 3, 5 | chunk 4 | chunks 2, 6 |
| No robot (by recording, ~10% / ~5% of duration, chosen by hand) | the other 22 | 1737971338, 1738662282 | 1738578893, 1738746257, 1739357483 |

A window must lie entirely inside one recording or chunk of its split.

## Protocol (`src/simplenavsim/realism/peroi.py`, `simplenavsim/scripts/peroi_bench.py`)

### Windows

Windows follow the ETH/UCY closed-loop rule (`realism.data.windows`), with these settings:

- Cohort: the pedestrians present at the last observed step t0.
- Each pedestrian's goal is its track's last recorded position. Agents are scored at a horizon only with a full 8-step
  history, a continuous track through the horizon, and a track that continues past it.
- 8 s (20 steps) are simulated.
- `robot_test`: stride 5, the robot valid over the whole window. 1,574 windows: 1,517 stationary, **only 57 moving**.
  Scored agents at 4.8 s / 8 s: avoid 807 / 354, neutral 1,636 / 801, attract 80 / 49.
- `norobot_test`: stride 10, a seeded subsample of 1,000 windows.

### Methods

| Method | How it treats the robot |
|---|---|
| **STREAM †** (`ep_rft_tsg_s{1,2,3}`, goals = recorded endpoints) and **STREAM goal-free** (`ep_rft_ts_s{1,2,3}`) | The robot is node 0 in every graph, a plain pedestrian node. Its executed step is overwritten with the recorded position after each 0.4 s re-forecast (`Stars._rollout` hook; replay error < 1e-6 m). Its goal is its replayed position at 8 s. No soft-ORCA filter. |
| **Robot-blind STREAM** | The same checkpoints with the robot left out of the graph. |
| **Mirrored-robot control** (added after the first results, see below) | The robot's whole recorded path is point-reflected through the centroid of the pedestrians' last observed positions. A node with the robot's motion sits at the robot's distance from the crowd but in the wrong place. |
| **SFM †, ORCA †** | ETH/UCY-calibrated parameters (`results/stars_final_2026-11-24/calibration`). The robot is the simulators' non-responding robot, radius 0.3 m: SFM robot repulsion (SimpleNavSim defaults); for ORCA, a robot velocity obstacle with the pedestrian taking full responsibility. The robot is interpolated at the 0.1 s substeps. |
| **CV** | Ignores the robot. |

No method sees walls.

### Metrics

All metrics are per scored agent at 4.8 s and 8 s, as single-sample expectations: the mean over 5 rollout seeds, and
over the 3 training seeds for pooled rows.

| Metric | Definition |
|---|---|
| ADE / FDE | Displacement error |
| `clr` | Minimum distance to the (real) robot over the horizon, predicted; `clr_err` = \|predicted − real\| |
| `lat` | Maximum lateral offset from the line through the last observed position along the last observed velocity; `lat_err` = \|predicted − real\| |
| `overlap` | Rate of predicted centre distance to the robot < 0.5 m |

Slices:

- stationary / moving;
- avoid / neutral / attract;
- near (real minimum clearance < 2 m);
- **lone** (the only pedestrian in its window) vs **multi** (2+ pedestrians).

Statistics: 95% CIs from a block bootstrap (blocks of 50 steps of one recording, resampled within each recording, 2,000
reps). Paired differences use the same draws. A claim requires the CI to exclude 0 with the same sign in all 3 training
seeds. Full tables: [tables.md](tables.md). Raw outputs: `robot_test/` and `norobot_test/` (`stats.csv`, `paired.csv`,
`per_agent.parquet`). Trajectories are in `experiments/peroi/` and are not committed.

## Summary

- Zero-shot STREAM † does not respond measurably to the robot. Seeing vs not seeing the robot only matters for
  pedestrians who are alone in their window, and there a mirrored "robot" in the wrong place helps exactly as much. It
  is a lone-node failure: alone in its graph, STREAM slows down.
- On this site STREAM † is still the most accurate model zero-shot (8 s ADE 0.94 vs SFM 1.10, ORCA 1.16), but it
  deviates around the robot less than real "avoid" pedestrians do.
- Fine-tuning on PeRoI robot data cuts 8 s ADE by about a third (0.94 → 0.61 with 2.4 h of data). Pretraining saves
  data at small fractions; a robot node type adds nothing.
- After fine-tuning, about half the gain depends on the robot's real position. A phantom robot at the usual spot
  gives the same gain on recordings where no robot was present (8 s ADE 0.74 → 0.55), and a misplaced phantom does
  not. So this is the node acting as a site landmark, not a learned robot response. No robot-position effect is
  resolvable for the moving robot (33 agents).

## Results: zero-shot (steps 2-3)

### 1. "Seeing the robot" helps STREAM only through a lone-pedestrian failure, not through a robot response

STREAM † ADE at 8 s on `robot_test`, with 95% CI (pooled over 3 seeds × 5 rollouts):

| | all (1,204 agents) | lone pedestrian (156) | 2+ pedestrians (1,048) |
|---|---|---|---|
| STREAM † sees robot | 0.940 [0.888, 0.996] | 0.864 [0.770, 0.977] | 0.952 [0.895, 1.013] |
| STREAM † robot-blind | 1.148 [1.074, 1.225] | **2.449** [2.250, 2.649] | 0.955 [0.898, 1.017] |
| STREAM † mirrored robot | 0.948 [0.895, 1.004] | 0.884 [0.790, 0.996] | 0.958 [0.899, 1.020] |
| SFM † | 1.102 [1.036, 1.176] | 1.005 [0.880, 1.166] | 1.117 [1.044, 1.200] |
| ORCA † | 1.156 [1.087, 1.234] | 1.013 [0.904, 1.140] | 1.177 [1.100, 1.267] |
| CV | 1.343 [1.269, 1.415] | 1.180 [1.044, 1.341] | 1.367 [1.284, 1.451] |

**Seen vs blind, all agents:** STREAM † seeing the robot is lower in all 3 seeds on ADE, clearance error and
lateral-deviation error, at 4.8 s and 8 s. For example, ADE at 8 s: −0.18 [−0.23, −0.13], −0.31 [−0.40, −0.23],
−0.14 [−0.18, −0.10]. The goal-free model behaves the same way.

**The difference comes entirely from lone pedestrians:**

- **Lone pedestrians:** seen − blind ADE at 8 s is −1.40 / −2.37 / −0.99 m.
- **2+ pedestrians:** there is no claim in any slice (stationary, moving, avoid, neutral, attract, near, near-avoid) for
  ADE, clearance error or lateral error. All differences are ≤ 0.03 m in absolute value, with mixed signs across seeds.
- **The mirrored-robot node gives the same benefit as the real robot.** Mirror − blind on lone pedestrians is
  −1.37 / −2.38 / −0.94 m. Seen − mirror has no claim on any slice or metric.
- A spot check confirms the cause. A static extra node 3 m or 8 m away gives the same improvement (lone-pedestrian
  ADE about 0.94 vs 3.07 m, seed 1, mode rollout, 40 windows). A node 30 m away (outside the 10 m graph radius) gives
  none.

**Explanation:** STREAM † has a **lone-agent failure**. When a pedestrian is the only node in its graph, the model
starts slower than the observed speed (1.27 vs 1.55 m/s at the first step) and keeps decelerating (to 0.6 m/s by 8 s).
Any neighbouring node within the graph radius prevents this, whether it is the robot, a mirrored robot or a dummy. The
failure is also present without any robot: on the no-robot test split, lone pedestrians have STREAM † ADE 1.92 at 8 s
vs SFM 1.00.

![speed](figures/speed_lone_vs_multi.png)

**Conclusion (RQ2, zero-shot):** within the resolution of this data, zero-shot STREAM's predictions do not depend on
where the robot is. When other pedestrians are present, replacing the robot node by nothing or by a mirrored copy
changes nothing measurable, for avoid, neutral or attract pedestrians, for stationary or moving robots, and for
pedestrians that come within 2 m of the robot. The apparent seen-vs-blind gain is a graph-size artefact.

### 2. Robot-response metrics vs real (8 s, 2+ pedestrian windows)

| | avoid: clearance | avoid: lateral | avoid: lateral err | neutral: clearance | neutral: lateral | attract: clearance |
|---|---|---|---|---|---|---|
| Real | 3.54 | 1.77 | 0 | 8.53 | 1.86 | 3.04 |
| STREAM † sees robot | 3.40 | 1.25 | 0.66 | 8.62 | 1.56 | 3.13 |
| STREAM † robot-blind | 3.40 | 1.24 | 0.67 | 8.62 | 1.56 | 3.12 |
| SFM † | 3.40 | 1.47 | 0.53 | 8.93 | 2.27 | 3.39 |
| ORCA † | 3.31 | 1.52 | 0.44 | 9.00 | 2.30 | 3.44 |
| CV | 3.57 | 0 | 1.77 | 8.14 | 0 | 3.31 |

(Point values in m; CIs in tables.md.)

- For "avoid" pedestrians, every model passes the robot slightly closer than the real pedestrians did (3.3–3.4 vs
  3.54 m).
- STREAM deviates laterally less than real avoiders (1.25 vs 1.77 m). The classical models deviate more (1.47–1.52).
  On avoid pedestrians, STREAM † lateral error is **higher** than SFM's (+0.13 to +0.15) and ORCA's (+0.21 to +0.23)
  in all 3 seeds.
- STREAM † has lower ADE than SFM, ORCA and CV overall and on 2+ pedestrian windows (all 3 seeds). On avoid
  pedestrians the ADE difference to SFM/ORCA does not meet the claim rule.
- Overlap with the robot is rare for every method: real 0.8%, STREAM 1.0–1.4%, SFM 0.1%, ORCA 0%.

### 3. Site transfer alone (no-robot test recordings, 586 agents scored at 8 s)

| ADE (m) | 4.8 s all | 8 s all | 8 s lone (110) | 8 s 2+ (476) |
|---|---|---|---|---|
| STREAM † | 0.659 | 1.123 | 1.921 | 0.938 |
| STREAM goal-free | 0.761 | 1.396 | 2.106 | 1.232 |
| SFM † | 0.606 | 1.054 | 0.996 | 1.068 |
| ORCA † | 0.692 | 1.119 | 1.070 | 1.131 |
| CV | 0.713 | 1.335 | 1.285 | 1.346 |

- On 2+ pedestrian windows STREAM † is better than SFM (−0.12 to −0.14), ORCA and CV in all 3 seeds.
- On lone pedestrians it is worse than all three in all 3 seeds.
- Pooled over both, STREAM † vs SFM has no claim.

The new site alone therefore costs STREAM † roughly as much as the robot recordings do: 2+ pedestrian ADE at 8 s is
0.94 on no-robot vs 0.95 on robot-present windows. Robot presence adds no measurable error beyond the site change.

## Step 4: fine-tuning scaling (complete: 54 runs + 18 control evaluations)

### Setup

- **Training data:** stores of 20-step windows (stride 1) from the robot-present train splits, built by
  `src/datasets_preprocessing/peroi/stores.py`. Nested fractions are formed from 50-step blocks (seed 42):

| Fraction | 1% | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|---|
| Windows | 162 | 741 | 1,451 | 3,769 | 7,509 | 14,831 |
| Minutes covered | 1.7 | 7.3 | 14.7 | 36 | 72 | 144 |

- **Robot node:** a per-node robot flag. The robot's future is never supervised, and it is replayed inside the RFT
  closed-loop rollouts.
- **Arms** (`runs/peroi/ft.sh`):
  - `ft`: RFT fine-tune of `ep_rft_tsg_s*` with the robot as a pedestrian node.
  - `ftnt`: the same with a robot node type. This uses the encoder's unused node-type slot 0 (STARS's robot slot),
    initialised as a copy of the human embedding.
  - `scr`: from scratch. Random init; teacher-forced stage A, 40×50 steps, LR 3e-4; then the same RFT. Robot node type.
- **RFT recipe:** `runs/paper_runs/rft.sh` with 20 epochs × 50 steps of ≤ 512 nodes, LR 5e-5. The checkpoint is chosen
  on 12-step closed-loop val ADE on the robot val split, with the initial model included as epoch 0.
- At **1%**, every `ft`/`ftnt` seed kept epoch 0, so those rows are exactly zero-shot STREAM †.
- Each arm runs 6 fractions × 3 seeds, evaluated on `robot_test` as in step 2.
- **Controls** for the 100% runs: the same checkpoints evaluated robot-blind and with the mirrored robot.
- Full tables: [scaling.md](scaling.md). Figure: below.

![scaling](figures/scaling.png)

### ADE at 8 s vs fraction (pooled over 3 seeds; zero-shot STREAM † 0.940, SFM † 1.102, ORCA † 1.156)

| Fraction | ft | ftnt | scr |
|---|---|---|---|
| 1% | 0.940 | 0.940 | 1.809 |
| 5% | 0.853 | 0.865 | 1.119 |
| 10% | 0.821 | 0.780 | 0.905 |
| 25% | 0.733 | 0.724 | 0.802 |
| 50% | 0.652 | 0.648 | 0.683 |
| 100% | 0.608 [0.566, 0.657] | 0.610 [0.568, 0.660] | 0.653 [0.608, 0.704] |

**Fine-tuned vs zero-shot STREAM †** (same seed; claim = lower in all 3 seeds):

| Slice | Claim from | Difference at 100% (m, per seed) |
|---|---|---|
| ADE, all | 25% (ftnt: 10%) | −0.32 / −0.33 / −0.35 |
| ADE, 2+ pedestrians | 25% (ftnt: 10%) | −0.32 / −0.33 / −0.35 |
| ADE, avoid pedestrians | 5% | −0.36 to −0.40 |
| Lateral-deviation error, avoid | 5% (ft) / 10% (ftnt) | −0.31 to −0.35 |

- After fine-tuning, the lateral-deviation error on avoid pedestrians (0.33 m) is below SFM's (0.53) and ORCA's (0.44).
  Zero-shot STREAM was worse than both.
- Clearance error near the robot (pedestrians within 2 m, 2+ windows) never meets the claim rule at any fraction or
  for any arm. It stays about 0.19–0.25 m, the same as zero-shot STREAM and SFM.

**Robot node type (ftnt − ft):** no consistent difference. The claim rule is met only at 10% (ADE all, −0.03 /
−0.07 / −0.02) and nowhere else. Following the STARS design rule, the plain pedestrian node is the default.

**Pretraining vs from scratch (ftnt − scr):** pretrained fine-tuning is lower in all 3 seeds at 1–25% and at 100%. The
gap shrinks with data:

| Fraction | ftnt − scr, ADE at 8 s (m) |
|---|---|
| 1% | −0.8 to −1.0 |
| 5% | −0.2 to −0.3 |
| 25% | −0.06 to −0.11 |
| 100% | −0.03 to −0.05 |

There is no claim at 50%, and no claim on avoid pedestrians at 25% or more. From scratch needs about 10% of the data
(15 min) to match zero-shot STREAM †, and about 5% to match SFM/ORCA.

### Does fine-tuning teach a robot response, or only repair the lone-pedestrian slowdown?

ADE at 8 s for the 100% checkpoints and their controls (pooled over 3 seeds):

| | all | lone | 2+ pedestrians | 2+ avoid | 2+ stationary | 2+ moving (33 agents) |
|---|---|---|---|---|---|---|
| zero-shot STREAM † | 0.940 | 0.864 | 0.952 | 1.025 | 0.959 | 0.710 |
| zero-shot, robot-blind | 1.148 | 2.449 | 0.955 | 1.030 | 0.962 | 0.724 |
| ft 100% | **0.608** | 0.525 | **0.621** | 0.645 | 0.620 | 0.653 |
| ft 100%, robot-blind | 1.091 | 2.992 | 0.808 | 0.922 | 0.814 | 0.624 |
| ft 100%, mirrored robot | 0.783 | 0.724 | 0.792 | 0.930 | 0.797 | 0.645 |
| scr 100% | 0.653 | 0.578 | 0.664 | 0.658 | 0.654 | 0.967 |
| scr 100%, robot-blind | 1.218 | 3.727 | 0.844 | 0.981 | 0.843 | 0.867 |
| scr 100%, mirrored robot | 0.854 | 0.746 | 0.870 | 0.932 | 0.872 | 0.814 |

**1. The lone-pedestrian slowdown is not repaired.** The fine-tuned models without a robot node are even worse on lone
pedestrians (3.0 m; scratch 3.7 m) than zero-shot (2.45 m). The robot node is present in every training window, so
fine-tuning never sees a lone node. The lone-pedestrian gain with the robot present (0.86 → 0.53) is ordinary
adaptation, as for 2+ windows.

**2. After fine-tuning, the robot's actual position matters.** Unlike zero-shot, the 100% checkpoints (ft, ftnt and
scr) with the real robot are lower than their mirrored-robot and robot-blind controls in all 3 seeds:

- On 2+ pedestrian windows: ADE −0.16 to −0.21.
- On avoid pedestrians: ADE −0.26 to −0.33, lateral-deviation error −0.16 to −0.28.
- On 2+ stationary windows (ft): clearance error −0.05 to −0.12.

Splitting the 2+ windows' 0.33 m gain (0.952 → 0.621, ft):

- About 0.15 m does not need the robot at its real place: robot-blind gives 0.808, mirrored 0.792. This is adaptation
  to the site and its speeds.
- About 0.17–0.19 m disappears when the robot node is removed or moved.

A per-agent breakdown (stationary-robot windows, ft 100% vs its mirror control) puts the robot-dependent part in
pedestrians who pass within 8 m of the robot (ADE 0.52–0.80 vs 0.76–1.09). For pedestrians who stay more than 8 m away
it is small (0.62 vs 0.67).

**3. Caveats: this is not shown to be a general robot response.**

- **Moving robot:** for the moving robot (2+ windows, 33 agents at 8 s), real vs mirror and real vs blind meet the
  claim rule nowhere. CIs span about ±0.2 m.
- **Fixed robot position:** every stationary robot in train, val and test stands at almost the same spot: (1.3–1.6,
  12.9–13.9), next to the corner where the south path joins the main corridor. A fine-tuned model can therefore use
  the robot node as a landmark for the site's geometry (paths bending around the corner and the robot), as well as
  an agent to avoid. These data cannot separate the two.
- **Clearance near the robot:** the clearance-to-robot error of pedestrians within 2 m does not improve with
  fine-tuning (no claim at any fraction).

### Landmark test: a phantom robot on recordings with no robot (follow-up)

**Question.** Does the fine-tuned model's dependence on the robot's position come from a learned robot response, or
from using the robot node as a landmark for the site?

**Setup.**
- Data: the no-robot test recordings, windows with 2+ pedestrians (`norobot_testmulti`: 714 windows; 1,178 agents
  scored at 4.8 s, 476 at 8 s).
- Models: zero-shot STREAM † and the ft 100% checkpoints, 3 seeds × 5 rollouts each.
- Three conditions:
  - (a) no extra node;
  - (b) a phantom stationary "robot" node at the usual stationary-robot spot. This is the median of the training
    stationary-robot positions, (1.344, 13.078).
  - (c) the same phantom point-reflected through the pedestrians' centroid.

No robot was present in these recordings, so a model that responds to robots has nothing to respond to here. Code:
`peroi.PHANTOM` and methods `*_phantom` / `*_phantommirror` in `peroi_bench.py`. Outputs:
`norobot_testmulti/landmark_{ade,paired}.csv`.

ADE at 8 s (pooled):

| Slice | zs (a) none | zs (b) phantom | zs (c) mirrored | ft 100% (a) none | ft 100% (b) phantom | ft 100% (c) mirrored |
|---|---|---|---|---|---|---|
| All 2+ (476) | 0.934 | 0.941 | 0.939 | 0.740 | **0.545** | 0.719 |
| Real path within 8 m of the spot (322) | 0.911 | 0.922 | 0.917 | 0.814 | **0.527** | 0.762 |
| Real path > 8 m from the spot (154) | 0.981 | 0.981 | 0.986 | 0.584 | 0.582 | 0.628 |

**Fine-tuned model: (b) is lower than (a) and (c) in all 3 seeds**, at 4.8 s and 8 s.

| 8 s ADE difference | (b) − (a) | (b) − (c) |
|---|---|---|
| All 2+ pedestrians | −0.17 / −0.22 / −0.19 | −0.16 / −0.20 / −0.17 |
| Within 8 m of the spot | −0.25 / −0.32 / −0.29 | −0.20 / −0.27 / −0.23 |

- Agents that stay more than 8 m away: no claim at 8 s.
- **Zero-shot STREAM †:** no claim for any pair or slice (all |Δ| ≤ 0.02 m).

**Conclusion.** The fine-tuned model uses the robot node as a site landmark. On recordings with no robot at all, a
phantom node at the usual robot spot improves 8 s ADE by about 0.2 m, as much as the real robot does on robot
recordings. A misplaced phantom does not. So the robot-position dependence found after fine-tuning cannot be read as
a learned robot response. Most or all of it is the robot standing in for the missing map of this site. This is
consistent with the moving robot showing no such effect. Zero-shot STREAM † shows neither a robot response nor a
landmark effect.

**Answer to RQ2:**

- Zero-shot STREAM † does not respond measurably to the robot. Its "seen vs blind" gain is the lone-node artefact.
- On this site it is still the most accurate model zero-shot (8 s ADE 0.94 vs SFM 1.10, ORCA 1.16), but it deviates
  less around the robot than real "avoid" pedestrians do.
- Fine-tuning on PeRoI robot data cuts 8 s ADE by about a third (0.94 → 0.61 with 2.4 h of data). Pretraining on human
  data is worth roughly a 2–3× data saving (ft at 50% ≈ scr at 100%; ft at 10% ≈ scr at 25%).
- About half the gain depends on where the robot is. The phantom-robot test on no-robot recordings shows this is a
  site-landmark effect, not a learned robot response.
- A dedicated robot node type adds nothing measurable.

## NeuRoSFM

The paper links no code, repository or weights for NeuRoSFM (only a data sample, github.com/peroi-dataset/peroi-sample;
the full dataset is promised "after acceptance"). It reports ADE 0.744 on PeRoI (SFM 1.118) with no horizon stated.
NeuRoSFM is therefore cited, not run.

## Caveats

- Only a data sample is released.
- Labels are hand-assigned from observed (future) behaviour.
- Moving-robot test data is small: 57 windows; 81 scored agents at 4.8 s and 42 at 8 s. Its CIs are wide.
- The moving-robot track was cleaned and still has some jitter.
- No method sees walls.
- Robot radius 0.3 m for SFM/ORCA regardless of robot type.
- The robot's goal in STREAM is its replayed 8 s position. Goals enter only the decoder, and the mirror control shows
  robot placement has no measurable effect anyway.
