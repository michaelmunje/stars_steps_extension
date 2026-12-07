# Long atrium episodes: floor-plan STREAM in SimpleNavSim, entry/exit spawning, stationary crowds (D5, 2026-12-07)

Branch `long-episodes` (worktree `/scratch/09865/mmunje/stars-longsim`), from `policy-transfer` 774d8b5.
These are the prerequisites for RQ3: training and deploying policies in a realistic simulation of the GDC atrium.
All runs are complete: 35 episodes × 13 crowd configurations × 3 rollout seeds × 2 spawning modes.
Each conclusion below states the seed rule it meets.

## TL;DR

* **Wiring done.** The floor-plan STREAM (`fp_rft_map_s{1,2,3}`) now runs inside SimpleNavSim.
  * There is a new `atrium` scene kind in STEPS coordinates.
  * The floor-plan walls are SimpleNavSim segments. Pedestrians (slide guard, SFM/ORCA obstacle terms) and the robot (collision, planner) both see them.
  * Episodes can run for minutes, with entry/exit spawning. The spawning is either replayed from a recording or synthetic from STEPS training statistics.
* **What STREAM† gets right over 4.8-minute episodes, compared with SFM and ORCA:**
  * Crowd density: 13.9–15.3 pedestrians present, against 15.1 in the recordings. SFM/ORCA hold only 7.6–8.2.
  * Inter-person spacing: nearest-neighbour W1 0.29–0.35 m, against 0.89–0.92 m for SFM/ORCA.
  * Standing crowds: stationary share 84–85 % (real 80 %) and standing in a group 54–55 % (real 53 %). SFM/ORCA reach 67–70 % and 32–33 %.
  * Recorded standing people: STREAM keeps 76–80 % of their standing time, against 45–46 % for SFM/ORCA.
  * All of these hold in all 3 training seeds × both spawning modes.
* **What STREAM† gets wrong — "freezing" over long horizons:**
  * Walkers stall far from their goal 44–46 % of the time, against 23 % in the recordings.
  * Stationary bouts last median 55–73 s, against 8 s in the recordings.
  * 15–18 % of walkers freeze for ≥ 30 s (real 8 %), and 30–51 % of walkers leave by the 10-s time-out instead of arriving.
  * Mean speed is 0.15–0.18 m/s (real 0.25). Close pairs (< 0.3 m) are 2.7× the real rate.
  * Its spatial occupancy drifts away from the recording over the episode. Jensen–Shannon distance rises from 0.34 to 0.55–0.58; SFM/ORCA are already at 0.46–0.60 in minute 1.
  * STREAM's correct density partly comes from the time-out exit (density is bounded by recorded track ends + 10 s). It does not come from correct exits.
* **Walls.** STREAM agents are inside plan wall cells on 0.2–0.7 % of agent-steps (real 0.02 %; SFM/ORCA ~0). The map model is lower than its no-map control in 2 of 3 seeds and indistinguishable in the third. **Not a claim.**
* **SFM/ORCA fail differently.** They rush to the exit at their preferred speed, never pause, and leave about 15 % early (lifetime ratio 0.84–0.86). So they hold half the real crowd and almost none of its standing groups.
* **Implication for RQ3.** For an atrium simulator, STREAM's crowd composition (density, spacing, standing groups) is far closer to the real one than SFM/ORCA's. Its long-horizon weakness is *when to start walking again* (resuming after standing). The model needs a fix there (e.g. route-level waypoints / dwell timers, see "Next") before policies trained in 5-min episodes can be trusted to see realistic pedestrian flow.

## 1. What was built

| Piece | Where | Notes |
|---|---|---|
| Floor-plan code | `src/baselines/{floorplan,walkmap}.py`, `stars_ma_{batch,model}.py`, `train_stars_ma.py`, `realism/sim.py` | Copied verbatim from `stars-final` 992eb29 with `git checkout stars-final -- <file>` (commit 7d00472). `policy-transfer` had not touched these files since the merge base. This brings commits ac8e5d1, 3ccb354 and 2058753 (map decoder `map_kind=patch`, `MapBank`, `WallConstraint`). All of it is off by default. |
| Map STREAM in the simulator | `pedestrians/stream_crowd.py` | For a checkpoint with `decoder_recipe["map"]`, the plan bank (`experiments/floorplan/plan_bank.pt`) is attached to the model. Every graph node, robot included, gets `map_ref = (batch.map_id, 0, 0, 0)`, exactly as `sim.Stars._rollout` passes `x["map_id"]` (positions are already in the STEPS frame). `ScenarioBatch.map_id` (new, from `meta["map_id"]`, −1 = none) keeps non-atrium scenes map-free (all-free patch). New options: `slots` (noise-bank size for hundreds of pedestrians) and `stationary_overrun`. Defaults are unchanged, so existing results are unaffected. |
| Atrium scene | `longsim/atrium.py`; `make_scenario("atrium", …)` | See the walls and spawning details below the table. |
| Common lifecycle | `longsim/crowds.py` | See the lifecycle details below the table. |
| ORCA with large maps | `pedestrians/orca.py` (per-pedestrian segment sets), `LongOrca` | Each pedestrian considers its 24 nearest segments within 4 m. This gives identical results to the full set (test) and is 40× faster with 1,103 segments. |
| Statistics | `longsim/stats.py` | Per-minute and per-episode statistics; see §2. |
| Runner | `simplenavsim/scripts/long_episodes.py` (`sim`, `stats`, `report`, `figures`, `robot`), `long_episodes_figs.py` | Queue: `runs/long_episodes/` (`enqueue.sh`, `keeper.sh`, `node.slurm`, `final.sh`). |
| Tests | `tests/test_longsim.py` (11 tests) | Covers walls blocking the elevator core, chain/RDP, recorded scene + `map_id`, Poisson rate, warm-up and exits for SFM/ORCA, time-out when blocked, ORCA nearest-segment equivalence, the map model reading the plan (patch has wall cells ahead, rollouts differ with/without map), and the statistics. The rest of the suite is unchanged: 502 passed. The 11 failures and 5 collection errors are identical on `policy-transfer` (git-provenance and moflow tests). |

**Walls.** Plan `line` segments (`steps_frame_geometry.npz`) whose points lie ≥ 50 % on *wall* cells are chained and simplified (RDP, 3 cm). This gives 1,103 segments in STEPS x ∈ [−6, 20], y ∈ [−9, 20]. The single thin line at x ≈ 0, door symbols and stair treads are not walls, as in the floor-plan study. `pedestrian_walls=True`.

**Spawning modes:**

* **`recorded`** (val/test default). Every track in a held-out window enters at its first recorded position. It follows its recorded first 3.2 s, then walks to its *route-level goal*, the track's end (observed exit or last-seen place).
* **`synthetic`** (train default, deployment).
  * Arrivals are a Poisson process. Each arrival re-times a whole training track: entry position, first 3.2 s, dwell, and exit = track end.
  * Tracks come from the 10 training recordings whose arrival rate is closest to the requested rate. Busy and quiet sessions have different walker/stander mixes.
  * The bank holds 20,517 tracks from 157 training recordings. Rates range from 0.017 to 0.48 tracks/s.
  * A burn-in of up to 600 s puts the crowd in steady state at t = 0.
  * `rate=None` uses a random training recording's rate.
* **Robot start/goal**: inside the camera coverage, ≥ 0.8 m from plan obstacles, ≥ 1 m from pedestrians, 8–14 m apart.

**Lifecycle.** The same entry, warm-up and exits apply for every model:

* SFM/ORCA now also follow the recorded first 3.2 s, then take over (as STREAM does).
* A walker leaves within 0.3 m of its goal, or 10 s after its reference ends (time-out).
* A standing pedestrian (goal within 0.3 m of its start) leaves when its reference ends.

### Setup of the evaluation

* **Episodes.** Every non-overlapping 288 s (4.8 min) window of the 20 STEPS test recordings: 35 windows from 19 recordings. `atrium_20260907_141501` is only 222 s long and is dropped. The robot is absent (crowd-only).
* **Ground truth.** The whole recording window. Presence runs from a track's first to its last sample.
* **Models:**
  * STREAM† all data, `ep_rft_tsg_s{1,2,3}` (walls via the slide guard only).
  * STREAM† floor plan, STEPS-only `fp_rft_map_s{1,2,3}` (plan patch + slide guard).
  * Its no-map control `fp_rft_nomap_s{1,2,3}`.
  * SFM and ORCA (goal mode, policy-matrix parameters).
  * Re-timed `replay` (references replayed; equals the recording in recorded mode).
* **Seeds.** 3 training seeds × 3 rollout seeds (per-scene latent noise, `SceneNoise` with 512 slots). SFM/ORCA are deterministic, so recorded mode has one run. In synthetic mode the spawn draw = rollout seed (3 draws), and its arrival rate = the test window's own arrival rate.
* **Runtime.** On one GB200, a 35-episode × 2,881-step batch takes 26–52 s for STREAM, 10 s for SFM and 80 s for ORCA. P is up to 289 pedestrians.
* **Statistics.** Per window, values are averaged over seeds. CIs are 95 % bootstrap over recordings (2,000 resamples). Paired differences use the same windows. A claim needs the same sign in all 3 training seeds.

## 2. Metrics (0.4 s steps)

**Per minute** (bins of 60 s; the last bin is 48 s):

* `density`: pedestrians present.
* Speed W1 and nearest-neighbour W1 (capped at 10 m) against the recording's minute.
* Occupancy JS distance: 1 m histograms over x ∈ [−4, 16], y ∈ [−5, 17].
* Overlaps: pairs < 0.5 m / < 0.3 m per agent-step.
* `wall`: agent-steps inside plan wall cells. `offfloor`: wall or non-floor.
* `stationary`: centred 2.4 s displacement < 0.36 m, i.e. < 0.15 m/s.
* `standing_group`: stationary within 1.5 m of another stationary person.
* `stalled`: a walker, past its warm-up, ≥ 1 m from its goal, that moved < 0.2 m in 4 s. Recorded people do this too, when they pause.

**Per episode:**

* Stationary-bout (dwell) durations.
* Stall bouts, and `frozen` walkers (stalled ≥ 30 s).
* Exits (arrived vs. time-out) and lifetime / recorded lifetime.
* Recorded standing people: present ≥ 20 s and ≥ 80 % stationary.
  * `standing_kept`: share of their recorded standing steps on which the simulated person is stationary within 1 m of the recorded spot.
  * `standing_drift_{30,60,120}`: distance to the recorded spot after take-over.

## 3. Results — recorded entries (35 windows; CI over recordings)

Whole-episode means. W1 / JS are against the recording. Percentages are of agent-steps unless stated.

| metric | recording | STREAM† (all data) | STREAM† floor plan | STREAM† no map (STEPS) | SFM | ORCA |
|---|---|---|---|---|---|---|
| pedestrians present | 15.1 [11.2, 18.6] | 13.9 [10.2, 17.2] | **15.3** [11.4, 18.8] | 15.0 [11.1, 18.5] | 8.18 [5.94, 10.2] | 7.64 [5.51, 9.63] |
| density drift min 1→5 vs. recording | 0 | −2.08 [−2.55, −1.61] | **−0.60** [−0.96, −0.25] | −0.76 [−1.18, −0.32] | −2.37 [−3.52, −1.21] | −1.54 [−2.53, −0.56] |
| mean speed (m/s) | 0.249 | 0.175 | 0.149 | 0.156 | 0.309 | 0.302 |
| speed W1 (m/s) | – | 0.100 [0.078, 0.132] | 0.103 | 0.103 | 0.117 [0.077, 0.175] | 0.127 |
| nearest-neighbour W1 (m) | – | 0.353 [0.228, 0.522] | **0.287** [0.207, 0.390] | 0.302 | 0.885 [0.606, 1.25] | 0.920 |
| occupancy JS | – | **0.462** [0.429, 0.491] | 0.480 | 0.480 | 0.530 [0.477, 0.576] | 0.530 |
| stationary % | 79.5 | 84.0 | 85.2 | 84.9 | 67.1 | 69.9 |
| standing in a group % | 53.3 | 53.8 | 55.4 | 55.3 | 31.6 | 32.8 |
| walkers stalled % | 23.0 | 43.9 | 46.0 | 44.8 | 1.05 | 1.61 |
| pairs < 0.5 m (% of agent-steps) | 5.7 | 7.7 | 7.4 | 7.2 | 0.23 | 0.38 |
| pairs < 0.3 m (%) | 1.2 | 3.3 | 3.2 | 3.2 | 0.04 | 0.04 |
| in plan walls (%) | 0.018 | 0.25 [0.11, 0.43] | 0.22 [0.13, 0.31] | 0.67 [0.31, 1.14] | 0.0003 | 0.0003 |
| off floor (%) | 0.019 | 0.31 | 0.33 | 0.82 | 0.001 | 0.0006 |
| dwell median (s) | 8.2 [5.4, 11.2] | 73.1 [47.3, 103] | 54.8 [31.7, 84.6] | 57.8 | 10.6 [4.0, 20.1] | 16.1 [4.3, 33] |
| dwell mean (s) | 32.6 | 100 | 84.6 | 87.7 | 52.0 | 62.4 |
| stall bout mean (s) | 14.4 | 81.6 | 70.3 | 75.0 | 5.3 | 5.7 |
| frozen walkers (% of walkers) | 8.3 [5.9, 11.4] | 14.7 [11.3, 18.6] | 17.7 [14.3, 21.8] | 16.8 | 0.14 | 0.14 |
| walkers leaving by time-out (%) | 0 (by def.) | 29.8 [24.8, 34.9] | 50.9 [47.6, 54.8] | 46.3 | 2.6 | 0.5 |
| lifetime / recorded (median) | 1 | 0.99 | 1.12 | 1.09 | 0.86 | 0.84 |
| standing kept (%) | 96.9 (replay) | 76.3 [72.5, 79.9] | **79.7** [76.5, 83.3] | 79.3 | 45.2 | 46.0 |
| standing drift at 30 / 60 / 120 s (m) | 0 | 0.37 / 0.54 / 0.74 | 0.44 / 0.62 / 0.79 | 0.42 / 0.61 / 0.76 | 0.66 / 0.43 / 0.42 | 0.26 / 0.22 / 0.21 |

Notes on the table:

* "Stalled" falls over the episode in the recordings (34 % → 7 %) because windows truncate tracks. A track's goal becomes its position at the window end. The simulations use the same goals, so the comparison is like for like.
* Bootstrap CIs are in `tables/minute_levels.csv` and `tables/episode_levels.csv`. Per-seed values are in `tables/per_seed_levels.csv`, and paired differences in `tables/paired.csv`.

**Paired differences, claim rule = same sign in all 3 training seeds** (recorded and synthetic modes alike):

* Every STREAM family against both SFM and ORCA:
  * higher density, stationary share and standing-group share;
  * lower nearest-neighbour W1;
  * more stalled walkers, more close pairs, more wall steps, lower speed.
* Occupancy JS (recorded): lower than SFM/ORCA in all 3 seeds for STREAM† all data only; mixed for the STEPS-only models.
* Speed W1: no difference against SFM/ORCA (CIs include 0 in all seeds).
* **Floor plan vs. no map** (same STEPS-only recipe):
  * wall steps −0.72 / −0.82 / +0.17 pp (seeds 1/2/3; the third CI includes 0);
  * nearest-neighbour W1 −0.023 / −0.034 / +0.013;
  * all other metrics mixed.
  * **No claim**: the map does not consistently change long-horizon behaviour in the simulator. This matches the floor-plan study, where the map also did not change ADE.
* **Floor plan vs. STREAM† all data**: density higher by 0.8 / 1.9 / 1.6 (closer to the recording), speed lower (all 3 seeds). Walls −0.12 pp in seed 1 only.

### Over time (`figures/a_per_minute_recorded.png`)

![per minute](figures/a_per_minute_recorded.png)

* **Density.**
  * STREAM floor-plan / no-map track the recording within ~1 person in every minute.
  * STREAM† all data loses ~2 people by minute 4.
  * SFM/ORCA drop to half within the first minute: seated and standing people whose track end is elsewhere walk off at once.
* **Spacing and occupancy drift.**
  * STREAM's nearest-neighbour W1 grows from 0.20 m (minute 1) to 0.35–0.47 m (minute 5).
  * Its occupancy JS grows from 0.34 to 0.55–0.58.
  * SFM/ORCA are already worse in minute 2 (W1 ~0.96 m, JS ~0.59) and then flat.
  * So all models drift away from the recording's spatial layout. STREAM starts much closer, and is roughly as far as the baselines by minute 5.
* **Stationarity.** STREAM is too stationary early (90 % vs. 82 % in minute 1) and converges to the recording by minute 5. SFM/ORCA stay 10–15 pp below.
* **Walls.** STREAM's wall share is flat over time (no accumulation). The no-map control is the highest, at ~1 % in minute 1.

### Stationary-crowd fidelity

* STREAM preserves standing groups: 53.8–55.4 % of agent-steps standing in a group, against 53.3 % in the recording, in every minute.
* It keeps 76–80 % of recorded standing time in place (within 1 m). SFM/ORCA keep 45 %, because they send every standing person with a distinct exit straight to it.
* STREAM's standing people creep: median 0.4 m off their spot after 30 s and 0.74–0.79 m after 120 s. ORCA's few remaining standers stay within 0.2 m.
* The main failure is *resuming*: STREAM's stationary bouts are ~7–9× longer than real (median 55–73 s vs. 8 s). The dwell CCDF (`figures/b_dwell_cdf.png`) shows STREAM above the recording at every duration > 5 s.
* STREAM sees 3.2 s of history and a far goal. Once a pedestrian stands, the model keeps it standing. Pedestrians that stop mid-route rarely restart, which shows as the 30–51 % time-out exits and 15–18 % frozen walkers.

![dwell](figures/b_dwell_cdf.png)

## 4. Results — synthetic entries (training-track spawning)

Rate matched to each test window; 3 spawn draws. Full table: `tables/minute_levels.csv`, `mode = synthetic`.

* The spawning model reproduces the crowd level. Re-timed replay gives 13.8 [10.4, 17.2] pedestrians, against 15.1 recorded. It reproduces the stationary share (82.6 % vs. 79.5 %), standing-in-group share (42.8 % vs. 53.3 %), close pairs and dwell median (5.8 s vs. 8.2 s).
* Standing groups are under-represented, because independently re-timed standers rarely stand together.
* Model ranking is the same as with recorded entries:
  * STREAM density: 13.2 / 14.3 / 14.1 (all data / map / no map). SFM 8.5, ORCA 8.2.
  * STREAM stationary share 85–86 %; standing in a group 44–45 % (≈ replay); frozen walkers 15–17 %.
  * SFM/ORCA: stationary 72–77 %, standing in a group 23–29 %, frozen 0.1 %.
* The occupancy JS (~0.88 for every model, replay included) and nearest-neighbour W1 are not informative in this mode. The synthetic crowd is not the recording's crowd, so they are reported but not compared.
* `figures/a_per_minute_synthetic.png`.

## 5. Atrium with walls over 4.8 minutes

* `figures/c_atrium_strip.png`: the window with the most walking (`atrium_20260831_154501`, window 20). Snapshots every minute, with 4 s tails, for the recording, STREAM† (all data), STREAM† floor plan, SFM and ORCA (seed 1 / rollout seed 0).
* `figures/d_atrium_long.gif`: the same window animated, 2 s per frame, 10× real time, 1.2 MB.
* North is up (STEPS +y points south). Dark lines are plan walls, and the dotted box is the camera coverage.

![strip](figures/c_atrium_strip.png)

![gif](figures/d_atrium_long.gif)

## 6. Robot smoke test (not a policy evaluation)

* Setup: the v4 planner with CMA-ES `cmaes_stream_s0` weights in 60-s recorded atrium episodes (2 per window, 70 episodes), 1,103 wall segments. Run on CPU (`tables/robot_smoke.csv`).

| crowd | success | pedestrian collision | wall collision | path efficiency |
|---|---|---|---|---|
| replay / SFM / ORCA | 95.7 % | 4.3 % (3/70) | 0 | 0.89–0.90 |
| STREAM† s1 / floor-plan s1 | 97.1 % | 2.9 % (2/70) | 0 | 0.91 |

* The robot, the walls, the spawning and the map model run together. The robot never hits a wall.
* **Every collision involves a pedestrian in its first 0–1.5 s**: either spawning onto the robot (age 0) or during the recorded warm-up, which ignores the robot. This was checked for the 3 SFM collisions, and it is why the rates are identical across crowds.
* For policy training in atrium scenes, spawning therefore needs a robot-aware rule:
  * no entry within ~1 m of the robot;
  * an early hand-over to the model when the robot is close.

## 7. Limitations

* **Route-level goals are the track end.** STEPS tracks fragment (tracker ID switches), so some "exits" are mid-room. All models get the same goals, and the recording has the same fragmentation.
* **The time-out exit bounds every agent's lifetime** at recorded end + 10 s. This hides how long STREAM's frozen walkers would stay. Their share and the stall durations are reported instead.
* **Wall segments vs. raster.** "In walls" uses the plan raster (0.1 m), while the guard uses segments. Thick walls and columns, where an agent can slide into raster cells between segment outlines, make up most of STREAM's residual 0.2 %.
* **No furniture** in the plan, as in the floor-plan study. The long table and seating areas are open floor.
* **No robot in the crowd statistics.** The robot's effect on long-horizon crowd behaviour is not measured here.
* **Entries ignore the robot** during their 3.2 s recorded warm-up (§6).

## 8. Next

* **Fix "when to resume".** Candidates:
  * intermediate route waypoints (goal = the next recorded way-point every ~10 s, instead of the final exit);
  * a dwell-time model sampled from STEPS (the synthetic spawner already holds recorded dwell distributions);
  * goal-distance / time-since-stop as an extra decoder input.
* Then re-run this benchmark (`long_episodes.py sim/stats/report/figures`).
* Make spawning robot-aware (§6) before RL training in atrium scenes.
* Train/evaluate policies in `atrium` scenes (`scenario_set(split, ["atrium"], n, duration=…)`): synthetic for train, recorded windows for test.

## Reproduce

```
cd /scratch/09865/mmunje/stars-longsim; source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate; export PYTHONPATH=src
bash runs/long_episodes/enqueue.sh && nohup bash runs/long_episodes/keeper.sh >> runs/long_episodes/logs/keeper.log 2>&1 &
# or directly:
python simplenavsim/scripts/long_episodes.py sim --mode recorded --models replay,sfm,orca,stream_s1,stream_map_s1 --seeds 0,1,2
python simplenavsim/scripts/long_episodes.py stats && python simplenavsim/scripts/long_episodes.py report && python simplenavsim/scripts/long_episodes.py figures
```

Trajectories (git-ignored, 162 MB) are in `runs/long_episodes/out/`. Untracked inputs are symlinks into `stars-final` / `stars-forecasting`: checkpoints, `experiments/floorplan/*` and `datasets`.
