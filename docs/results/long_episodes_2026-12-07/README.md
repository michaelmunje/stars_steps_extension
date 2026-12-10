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
* **Robot in the atrium (follow-up, §6).**
  * A robot-aware entry rule (delayed entry / early hand-over within 1 m of the robot) removes all warm-up collisions. Robot smoke test: 100 % success in every reactive crowd, up from 96–97 %.
  * It leaves the crowd statistics unchanged: |Δ| ≤ 0.03 pedestrians with the robot present, and identical without a robot.
  * A CMA-ES pilot on atrium scenes (synthetic train, recorded test; STREAM† and ORCA crowds) runs end to end at ~70–85 s per generation (16 × 16 episodes of 60 s, one GB200).
* **Hard atrium mix (§6.7, D5c).**
  * Setup: dense windows, routes through standing groups, 90 s, 72-window validation, 4 training crowds × 3 seeds.
  * Hard-mix training improves STREAM-trained policies on the hard test (ΔJ +0.03 to +0.06; same sign in all seeds for STREAM v2, rf + sp10 and rfmix + sp10). It does not improve the Replay-trained one.
  * After it, STREAM-family policies have higher success than Replay-trained ones in all seeds, with tied J.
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

## 6. Robot in atrium scenes: robot-aware entry and smoke test

### 6.1 First run: warm-up collisions

* Setup: the v4 planner with CMA-ES `cmaes_stream_s0` weights in 60-s recorded atrium episodes (2 per window, 70 episodes), 1,103 wall segments.
* Every pedestrian collision involved a pedestrian in its first 0–1.5 s: either spawning onto the robot (age 0) or on its recorded warm-up, which ignores the robot.
* So the rates were identical across crowds: 3/70 collisions for replay / SFM / ORCA and 2/70 for both STREAM checkpoints. 0 wall collisions.

### 6.2 Robot-aware entry (`longsim.crowds.RobotAwareEntry`, on by default)

* **Delayed entry.** A pedestrian due to enter whose next 3.2 s of reference pass within 1.0 m of the robot's current position enters one step later. This is re-checked every step. The pedestrian then enters where its recorded track is at that time, or is skipped if delayed past the end of its track.
* **Early hand-over.** A pedestrian still on its recorded warm-up whose reference position is within 1.0 m of the robot is handed to the crowd model at once.
  * SFM / ORCA take over from that step.
  * STREAM follows its last forecast until the next re-forecast (≤ 0.4 s), where it becomes model-driven. With fewer than 3.2 s of history it is a node with a partial history, which the graph supports.
* **Without a robot the rule never triggers.**
  * Robot-free runs are identical with the rule off or on: unit test for SFM, ORCA and STREAM (CPU), and the re-simulation in §6.4.
  * So §3–§5 stand as they are.
* This is the simplest of the options considered. Re-timing the whole reference, or placing the robot away from all warm-up tracks, would change entries far from the robot. Here only pedestrians within ~1 m of the robot are affected: 7 delayed entries and 10–11 early hand-overs in 70 one-minute episodes, out of 1,994 pedestrians.

### 6.3 Robot smoke test (entry rule off → on)

Run on CPU; tables `robot_smoke.csv`, `robot_collisions.csv`, `robot_crowd_stats.csv`.

| crowd | success off → on | pedestrian collisions off → on | warm-up collisions off → on | path efficiency off → on |
|---|---|---|---|---|
| SFM | 95.7 → **100 %** | 3 → 0 | 3 → 0 | 0.894 → 0.928 |
| ORCA | 95.7 → **100 %** | 3 → 0 | 3 → 0 | 0.896 → 0.929 |
| STREAM† s1 | 97.1 → **100 %** | 2 → 0 | 2 → 0 | 0.909 → 0.931 |
| STREAM† floor plan s1 | 97.1 → **100 %** | 2 → 0 | 2 → 0 | 0.909 → 0.931 |
| replay (ignores the robot by design) | 95.7 | 3 | 3 | 0.895 |

* No wall collisions in any run.
* All remaining collisions would now come from the policy / crowd model. With this policy there are none in 70 one-minute episodes.

**Crowd statistics with the robot present are unchanged by the rule.** Paired differences on − off are over 70 episodes, with 95 % CI over recordings (`robot_crowd_stats.csv`):

* Density changes by −0.03 to 0.00 pedestrians, out of 10.7–14.9 present.
* Speed W1, nearest-neighbour W1, stationary share, standing-group share, stalled share and pairs < 0.5 m all change by ≤ 0.001. This is 2–3 orders of magnitude below the model-vs-recording gaps in §3.
* The rule removes a handful of agent-steps near the robot and nothing else.

### 6.4 Robot-free identity check (GPU)

The §3 benchmark runs (recorded mode, rollout seed 0) were re-simulated on GPU with the current code (`runs/long_episodes/identity.txt`).

* **SFM and ORCA**: bit-identical to the benchmark.
* **STREAM**: not bit-identical, because STREAM on GPU is not run-to-run deterministic.
  * A plain repeat on the same node differs from the first run as much as rule off vs. on does: median 1 cm position difference, 99.95 % presence agreement. Trajectories diverge over minutes from float-level differences.
* The crowd statistics of the re-run match the benchmark well within the spread between rollout seeds:

| | density | speed W1 | NN W1 | occupancy JS | stationary | standing group | stalled |
|---|---|---|---|---|---|---|---|
| STREAM† s1: re-run − benchmark | +0.009 | +0.0004 | −0.004 | −0.0001 | −0.0005 | +0.007 | −0.002 |
| floor plan s1: re-run − benchmark | +0.059 | +0.0005 | +0.006 | +0.0006 | +0.0009 | −0.003 | −0.0006 |
| spread over rollout seeds 0–2 (STREAM† s1) | 0.10 | 0.002 | 0.019 | 0.003 | 0.005 | 0.007 | 0.015 |

### 6.5 CMA-ES pilot on atrium scenes

`simplenavsim/scripts/atrium_cmaes.py`: the policy-matrix CMA-ES (v4 arc planner, 11 weights, matrix objective including disruption against the robot-absent counterfactual), on `atrium` scenes. Tables: `atrium_cmaes_generations.csv`, `atrium_cmaes_test.csv`.

**Setup.**

* Train: synthetic spawning (re-timed STEPS training tracks), 16 scenes per generation, redrawn every 5 generations.
* Validation: 16 recorded windows of the STEPS val recordings, every 5 generations.
* Test: 24 recorded windows of the test recordings.
* 60-s episodes, robot-aware entry on.
* Population 16, 10 generations, 1 seed, starting from random weights seed 0 (the matrix convention).
* Crowds: STREAM† `ep_rft_tsg_s1` and ORCA. Both run on one gpu-dev node, one GPU each.

**Timing per generation** (one GB200; 16 candidates × 16 scenes = 256 robot episodes + 16 counterfactuals):

* STREAM† crowd: 65–108 s, median ~71 s.
* ORCA crowd: 70–119 s, median ~85 s.
* A validation pass (2 candidates × 16 scenes) adds ~15 s.
* 10 generations took ~15 min per crowd. Scene generation is ~1 s per draw.
* At policy-matrix scale (population 32, 72 scenes, 200 generations), this extrapolates to ~9× the episodes per generation, i.e. roughly 10 min per generation and ~1.5 GPU-days per run on one GPU. Shorter episodes or more GPUs per run would cut that.

**Pipeline result.** Train, validation and test ran end to end for both crowds, with no errors and no wall collisions. The training objective rose: best-candidate J went from 0.55 → 0.71 (STREAM) and 0.59 → 0.66 (ORCA); mean J from 0.30 → 0.48 / 0.58.

Test, 24 held-out recorded windows (J = matrix objective):

| policy (trained in) | in STREAM† crowd: J / success / collision | in ORCA crowd: J / success / collision |
|---|---|---|
| hand-tuned v4 defaults | 0.54 / 91.7 % / 0 | 0.67 / 95.8 % / 0 |
| matrix `cmaes_stream_s0` (200 gens, standard scenes) | **0.67** / 95.8 % / 0 | **0.73** / 95.8 % / 0 |
| pilot, atrium STREAM† (10 gens) | 0.25 / 70.8 % / 0 | −0.04 / 62.5 % / 12.5 % |
| pilot, atrium ORCA (10 gens) | 0.33 / 75.0 % / 0 | 0.38 / 75.0 % / 0 |

* As expected for 10 generations from random weights, both pilots remain far below the hand-tuned defaults and the matrix policy. They time out often.
* For STREAM† no validated candidate beat the random starting point, so the saved "best" policy is the initial random-seed-0 weights.
* The pilot is a pipeline and timing check, not a result.
* The matrix STREAM policy, trained on the standard scenes, transfers to the atrium: 96 % success in both crowds, the highest J, and the lowest intimate-zone violations (2 % vs. 13–21 %).
* A real atrium training run needs the matrix budget, or a warm start from the matrix weights.

### 6.6 Atrium robot policies (D5b): CMA-ES warm-started from the policy matrix, 4 training crowds × 3 seeds

Code: `simplenavsim/scripts/atrium_policies.py`, queue `runs/long_episodes/enqueue3.sh`. Tables are in `tables/atrium_policies_*.csv`:

* `levels`: every policy in every crowd;
* `heldout`: held-out-crowd averages and Replay-recorded;
* `paired`: paired CIs;
* `extra_crowds`: the rf columns;
* `training`: per-generation curves and timing.

**Setup.**

* **Training crowds:**
  * STREAM† v2 `ep_rft_tsg_v2_s1` (overlap hinge; crowd model seed 1);
  * ORCA;
  * SFM;
  * Replay.
* **Scenes.** All runs use atrium scenes with the robot-aware entry rule (§6.2):
  * training: synthetic spawning (re-timed STEPS training tracks), 16 scenes per generation, redrawn every 5 generations;
  * validation: 24 recorded windows from the STEPS val recordings, every 10 generations;
  * test: the same 60 recorded windows from the test recordings in every crowd, 60-s episodes.
* **Optimiser.** Matrix CMA-ES (v4 arc planner, 11 weights, matrix objective J) with a reduced budget: population 24 × 60 generations, σ0 = 0.1.
* **Warm start.** The matrix `cmaes_<sim>_s<seed>` weights of the same seed.
  * There is no matrix policy trained in STREAM v2, so its warm start is the STREAM† v1 matrix policy. Those rows are labelled `matrix_stream_v2` below.
* **Seeds.** 0, 1 and 2 for every crowd.
* **Three policy rows per training crowd:**
  * `atrium`: the best *validated* candidate. The warm start (generation 0) is a candidate, so this can be the warm start itself.
  * `atriumfinal`: the final CMA-ES mean, with no validation selection.
  * `matrix`: the warm start, never trained in the atrium.
  * The v4 defaults are a reference.
* **Held-out-crowd average.** As in the policy matrix: for a policy trained in crowd X, the per-scene mean over the eval crowds other than X.
* **Replay-recorded.** The Replay crowd on recorded windows, i.e. the recorded humans.
* **Statistics.** 95 % bootstrap CIs over recordings. Paired differences use the same scenes and the same eval crowds.
* **Claim rule.** The same sign in all 3 seeds.
* **Cost.** Median 45–70 s per generation: Replay and SFM ~45 s, STREAM v2 and ORCA ~65 s. One 60-generation run takes 45–75 min on one GB200. All 12 runs fitted on 2 nodes in ~4.5 h wall-clock, including queue waits.

**J per eval crowd** (means over 3 seeds × 60 scenes; per-seed CIs in `levels`):

| policy (trained in) | STREAM v2 | ORCA | SFM | Replay-rec. | rf | rf + sp10 |
|---|---|---|---|---|---|---|
| matrix STREAM† (v1) | 0.694 | 0.758 | 0.759 | 0.714 | 0.672 | 0.657 |
| matrix ORCA | 0.681 | 0.780 | 0.757 | 0.722 | 0.682 | 0.658 |
| matrix SFM | 0.675 | 0.750 | 0.739 | 0.669 | 0.654 | 0.643 |
| matrix Replay | **0.736** | **0.790** | **0.761** | **0.766** | **0.725** | **0.691** |
| atrium STREAM v2 (validated) | 0.677 | 0.735 | 0.748 | 0.701 | 0.655 | 0.644 |
| atrium ORCA | 0.677 | 0.759 | 0.734 | 0.722 | 0.666 | 0.650 |
| atrium SFM | 0.689 | 0.768 | 0.745 | 0.673 | 0.673 | 0.651 |
| atrium Replay | 0.707 | 0.781 | 0.757 | 0.733 | 0.692 | 0.643 |
| atriumfinal STREAM v2 | 0.691 | 0.734 | 0.743 | 0.684 | 0.669 | 0.655 |
| atriumfinal Replay | 0.720 | 0.781 | 0.751 | 0.751 | 0.697 | 0.661 |
| v4 defaults | 0.576 | 0.681 | 0.674 | 0.527 | 0.500 | 0.512 |

* Success is 92–100 % everywhere.
* Collisions are 0–3 %, almost all in Replay-recorded (non-reactive humans). They are 0 in the rf crowds.

**Held-out-crowd averages, 3 seeds pooled** (J / success / collision; `heldout`):

| training crowd | matrix (warm start) | atrium (validated) | atriumfinal |
|---|---|---|---|
| STREAM v2 | 0.744 / 97.8 % / 0.6 % | 0.728 / 96.3 % / 0.7 % | 0.721 / 96.3 % / 0.9 % |
| ORCA | 0.720 / 94.8 % / 0.4 % | 0.711 / 95.6 % / 0.2 % | 0.698 / 94.6 % / 0.4 % |
| SFM | 0.698 / 95.9 % / 0.6 % | 0.710 / 96.7 % / 0.7 % | 0.691 / 95.0 % / 1.3 % |
| Replay | **0.762** / 99.4 % / 0 % | **0.748** / 98.7 % / 0 % | **0.750** / 99.4 % / 0 % |
| v4 defaults (all crowds) | 0.615 / 95.0 % / 1.3 % | | |

**Claims** (same sign in all 3 seeds; per-seed CIs in `paired`):

1. **Atrium training at this budget does not improve on the matrix warm starts.**
   * Pooled held-out ΔJ against the warm start:
     * validated rows: STREAM v2 −0.016 [−0.046, +0.013], ORCA −0.009, Replay −0.014, SFM +0.012;
     * atriumfinal rows: STREAM v2 −0.023, ORCA −0.022, Replay −0.012, SFM −0.007.
   * No J difference has the same sign in all 3 seeds.
   * For several seeds (STREAM v2 s0 and s2, ORCA s0, SFM s0), no validated candidate beat the warm start, so `atrium` equals `matrix` exactly.
   * The only all-seed effect: the SFM-trained atriumfinal policy has higher path efficiency on held-out crowds, +0.024 to +0.033 (CIs exclude 0 in all 3 seeds).
2. **Crowd ranking.**
   * Replay-trained policies have the highest held-out J and the highest J on Replay-recorded in every crowd.
   * The STREAM-trained policies are second.
   * STREAM v2-trained vs Replay-trained on ORCA + SFM is lower in pooled J (atrium −0.028 [−0.051, −0.004]), but not in all 3 seeds.
   * STREAM v2-trained vs ORCA- or SFM-trained shows no J difference in all seeds.
   * Matrix rows:
     * STREAM-trained is faster than ORCA-trained on SFM + Replay (normalized time −0.032 / −0.015 / −0.032; same sign in all 3 seeds).
     * STREAM-trained has higher path efficiency than SFM-trained on ORCA + Replay (+0.050 / +0.056 / +0.040; all CIs exclude 0).
3. **In D7's realism-first crowd rf (with or without the preferred-speed adapter)**, the matrix Replay policy beats the matrix STREAM policy:
   * rf: ΔJ −0.058 / −0.052 / −0.049 (all CIs exclude 0);
   * rf + sp5: −0.095 / −0.084 / −0.106;
   * rf + sp10: −0.030 / −0.043 / −0.027 (one CI excludes 0).
   * No other training crowd is separated from STREAM v2 in all seeds there.
   * All policies score 0.04–0.10 lower in rf than in STREAM v2, through time and intimate-zone terms; collisions are 0.

**Interpretation.**

* The matrix weights already generalise to the atrium: 96–99 % success with no atrium training. 60 generations × 16 scenes cannot find a better point than the warm start against 24-scene validation noise (~±0.03 J).
* The atrium does not reverse the matrix result. Policies trained against recorded people (Replay) transfer best, and STREAM-trained policies are a close second, ahead of ORCA- and SFM-trained ones on most comparisons but not by a seed-consistent margin.
* A decisive atrium training study would need some combination of:
  * a larger budget or harder atrium scenes (denser windows, longer episodes, robot routes through standing groups);
  * a larger validation set;
  * the stall fix in the training crowd (D7's rf + adapter).
* **One extra training row: rf + sp10** (D7's recommended simulator: `mf_rf_last_s1` with the delayed preferred-speed adapter, patience 10; seed 0 only, same budget and warm start `cmaes_stream_s0`).
  * The validated policy is the generation-30 CMA-ES mean (val J 0.777 vs 0.680 for the warm start).
  * On the 4 training crowds, all of them held out for this row: J 0.761 [0.695, 0.827], 100 % success, 0 collisions. On Replay-recorded: J 0.772, 100 % success.
  * Against its warm start: ΔJ +0.022 [−0.006, +0.055], success +2.1 pp [0, +4.5], path efficiency +0.022 [+0.002, +0.040].
  * It is the only atrium-trained row whose validated policy improved on the warm start in every crowd it was tested in. It is on par with the best (Replay-trained) policies.
  * This is one seed: not a claim.
  * The final CMA-ES mean (no selection) is not better than the warm start (ΔJ −0.011 [−0.048, +0.026]).

### 6.7 D5c: harder atrium mix, larger validation, robot-aware crowds

Code: `simplenavsim/scripts/atrium_hard.py`, `longsim/atrium.py` (`hard_route`, `dense_windows`, kind `atrium_hard`), queue `runs/long_episodes/enqueue4.sh`. Tables: `tables/atrium_hard_{levels,heldout,paired,training}.csv`. The `paired` table has a `same_sign` column (the claim rule) and `n_ci_excl_0`.

**What changed from §6.6**

* **Hard scenes** (`atrium_hard`):
  * Dense windows, in the top quarter of mean people present. The 241 qualifying test windows come from 9 of the 19 test recordings.
  * Synthetic training uses arrival rates from the top quarter of training recordings.
  * The robot drives a straight route of 7–14 m through a standing group (≥ 2 people standing within 1.5 m) or through the busiest junction, the 2 m cell with the most walking from several directions.
  * Episodes are 90 s. In a 12-scene sample, 11 of 12 test routes pass through a group, with 34–90 people per window against 3–82 for standard windows.
* **Training:** 8 standard + 8 hard synthetic scenes per generation (all 90 s).
* **Validation:** 36 standard + 36 hard recorded val windows (72).
* **Hard test:** 72 dense test windows, 90 s. The standard test (60 windows, 60 s) is unchanged.
* **Budget and warm start** as before: population 24 × 60 generations, from the matrix weights (`cmaes_stream_s*` for every STREAM row).
* **Training crowds:** Replay, STREAM† v2, rf + sp10, rfmix + sp10. rfmix is D9's STREAM-rf fine-tuned on THÖR-MAGNI with the robot; sp10 is D7's delayed speed adapter. All have seeds 0–2.
* **rf + sp10 standard rows** were completed for seeds 1–2.
* **Evaluation:**
  * every policy (matrix, `atrium` / `atriumfinal` from §6.6, `atriumhard` / `atriumhardfinal`, v4) on both tests;
  * 8 crowds: STREAM v2, ORCA, SFM, Replay, rf, rf + sp10, rfmix + sp10, and rfmix-ro30 + sp10 (D9's recommended robot-aware model, weights-v6; eval only);
  * D7's `decoder.always_social` fix is on (ported from model-fixes 114faea / 3c1cf5b; `STREAM_ALWAYS_SOCIAL=1`).
* **Held-out average:** over {STREAM v2, ORCA, SFM, Replay, rf + sp10, rfmix + sp10} minus the training crowd.

**The hard test separates policies.** J falls from ~0.70 to ~0.50. v4 drops to J 0.03 (83 % success, 24 % collisions on Replay-recorded), and Replay-recorded collisions reach 3–11 % for every policy.

**Held-out J / success / collision, hard test, 3 seeds pooled:**

| training crowd | matrix (warm start) | standard-trained (§6.6, validated) | hard-mix trained (validated) |
|---|---|---|---|
| Replay | **0.581** / 98.4 % / 0 % | 0.578 / 97.3 % / 0 % | 0.571 / 96.3 % / 0 % |
| STREAM v2 (warm = STREAM† v1 weights) | 0.508 / 96.9 % / 2.1 % | 0.497 / 96.2 % / 2.6 % | 0.556 / 98.1 % / 0.7 % |
| rf + sp10 | (0.508) | 0.522 / 96.9 % / 1.9 % | 0.555 / 98.1 % / 1.3 % |
| rfmix + sp10 | (0.508) | — | **0.574** / 97.9 % / 0.7 % |
| ORCA / SFM | 0.446 / 0.470 | 0.486 / 0.482 | — |
| v4 | 0.025 / 83.3 % / 5.3 % | | |

On Replay-recorded (hard), J is 0.471 (Replay hard), 0.525 (STREAM v2 hard), 0.446 (rf + sp10 hard) and 0.513 (rfmix hard). The warm starts score 0.472 (Replay) and 0.333 (STREAM).

**Claims** (same sign in all 3 seeds; per-seed CIs in `atrium_hard_paired.csv`):

1. **Training on the hard mix improves the STREAM-trained policies on the hard test; it does not improve the Replay-trained one.** Held-out ΔJ per seed (pooled):
   * STREAM v2: +0.038 / +0.034 / +0.070 (+0.047 [−0.006, +0.100]); collisions −0.014 pooled.
   * rf + sp10: +0.043 / +0.010 / +0.040 (+0.031).
   * rfmix + sp10: +0.056 / +0.018 / +0.083 (+0.052 [+0.003, +0.097]; 2 of 3 seed CIs exclude 0).
   * Against the standard-trained rows of §6.6:
     * STREAM v2: +0.034 / +0.072 / +0.069 (+0.058 [+0.006, +0.116]); collisions −0.019, success +0.019.
     * rf + sp10: +0.023 / +0.073 / +0.004 (+0.034 [+0.005, +0.073]).
   * Replay against its warm start: −0.009 / −0.022 / +0.001. Not a claim; on the standard test it is slightly worse in all seeds (−0.016 pooled).
2. **After hard-mix training, the STREAM-family policies reach a higher success rate than the Replay-trained policy on the hard test (held-out crowds), in all 3 seeds:**
   * STREAM v2 +1.6 pp; rf + sp10 +2.5 pp; rfmix + sp10 +2.0 pp. One seed's CI excludes 0 in each case.
   * STREAM v2-trained has fewer Replay-recorded collisions than Replay-trained: −2.8 pp pooled (+1.4 / +5.6 / +1.4 for Replay minus STREAM).
   * J is tied: Replay-hard − STREAM-hard held-out ΔJ +0.005 [−0.017, +0.029].
3. **Standard test:** hard-mix training raises held-out success for every STREAM row in all 3 seeds, by +1.8 to +3.3 pp. J differences are not seed-consistent.
4. **rf + sp10 standard rows (now 3 seeds):** higher held-out success in all seeds than the ORCA-trained row (standard test +3.2 pp) and the SFM-trained row (standard +2.1 pp, hard +3.2 pp). J against the warm start is not seed-consistent (+0.016 [−0.003, +0.035], standard).
5. **No claim among the STREAM variants** (v2 vs rf + sp10 vs rfmix + sp10). rfmix + sp10 has the highest pooled hard held-out J (0.574), but not consistently across seeds.
6. **`atriumhardfinal` (final mean, no selection) is unstable** for STREAM v2 and rfmix seed 2 (J −0.21 / −0.26 on the hard test). The 72-window validation selection matters.

**Eval-crowd column rfmix-ro30 + sp10.** It ranks policies like the other STREAM crowds. Hard test J: matrix Replay 0.566; hard-trained rfmix 0.552 and STREAM v2 0.551; matrix STREAM 0.525; ORCA / SFM-trained 0.47–0.49; v4 −0.08 with 4 % collisions.

**`always_social` check.** The decoder skips its social layer only when a whole batch has no edge (no two nodes within 10 m in any scene of the batch).
* Every simulation here batches 35–1,700 scenes, and the robot is a node.
* In the §3 long-episode runs (35 windows per batch), 0 of 721 steps had an edge-less batch. Individual windows are edge-less at times, but never the whole batch.
* So the earlier results (§3–§6.6, fix off) are unaffected in practice, as D7 expected. D5c evaluations use the fix.
* The §6.6 tables were computed in a separate run. D5c re-evaluated every policy, so §6.7 numbers for old policies differ slightly from §6.6 because of GPU nondeterminism and the fix.

**Interpretation.**
* The standard atrium was too easy to separate training crowds.
* On dense scenes with routes through standing groups, training in a STREAM crowd (any variant) on hard scenes gives policies that:
  * succeed more often than Replay-trained policies in all seeds, with fewer collisions with recorded people;
  * match them in J.
* A plain, non-reactive replay of recorded people does not benefit from the hard mix.
* Recorded people (Replay) remain the strongest single training signal at matrix scale. The gap between STREAM-trained and Replay-trained closes once STREAM policies are trained on the hard atrium mix.

## 7. Limitations

* **Route-level goals are the track end.** STEPS tracks fragment (tracker ID switches), so some "exits" are mid-room. All models get the same goals, and the recording has the same fragmentation.
* **The time-out exit bounds every agent's lifetime** at recorded end + 10 s. This hides how long STREAM's frozen walkers would stay. Their share and the stall durations are reported instead.
* **Wall segments vs. raster.** "In walls" uses the plan raster (0.1 m), while the guard uses segments. Thick walls and columns, where an agent can slide into raster cells between segment outlines, make up most of STREAM's residual 0.2 %.
* **No furniture** in the plan, as in the floor-plan study. The long table and seating areas are open floor.
* **No robot in the crowd statistics.** The robot's effect on long-horizon crowd behaviour is not measured here.
* **Robot-aware entry** (§6.2) delays or hands over only pedestrians within ~1 m of the robot. A delayed pedestrian enters further along its recorded track.

## 8. Next

* **Fix "when to resume".** Candidates:
  * intermediate route waypoints (goal = the next recorded way-point every ~10 s, instead of the final exit);
  * a dwell-time model sampled from STEPS (the synthetic spawner already holds recorded dwell distributions);
  * goal-distance / time-since-stop as an extra decoder input.
* Then re-run this benchmark (`long_episodes.py sim/stats/report/figures`).
* Full CMA-ES / PPO training in `atrium` scenes (`atrium_cmaes.py`, §6.5): synthetic for train, recorded windows for val/test. It needs the matrix budget or a warm start from the matrix weights.

## Reproduce

```
cd /scratch/09865/mmunje/stars-longsim; source /scratch/09865/mmunje/stars-forecasting/.venv/bin/activate; export PYTHONPATH=src
bash runs/long_episodes/enqueue.sh && nohup bash runs/long_episodes/keeper.sh >> runs/long_episodes/logs/keeper.log 2>&1 &
# or directly:
python simplenavsim/scripts/long_episodes.py sim --mode recorded --models replay,sfm,orca,stream_s1,stream_map_s1 --seeds 0,1,2
python simplenavsim/scripts/long_episodes.py stats && python simplenavsim/scripts/long_episodes.py report && python simplenavsim/scripts/long_episodes.py figures
```

Trajectories (git-ignored, 162 MB) are in `runs/long_episodes/out/`. Untracked inputs are symlinks into `stars-final` / `stars-forecasting`: checkpoints, `experiments/floorplan/*` and `datasets`.
