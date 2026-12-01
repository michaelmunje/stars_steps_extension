# Robot policies: training simulator × evaluation simulator (SimpleNavSim)

Status: **complete** (all 30 training runs × 3 seeds' worth of cells, 13 rows × 7 columns = 91 of 91 cells with every
seed; 2026-11-30, ~39 GPU-h on GB200). Also: [`paired.md`](paired.md) (paired differences of J on the same scenes). Tables: [`tables.md`](tables.md) (5×5 per learner and metric),
[`per_encounter.md`](per_encounter.md) (per scene kind), [`summary.json`](summary.json) (every number),
[`provenance.json`](provenance.json) (per-cell files, checkpoints, commit, training status).

## Design (agreed 2026-11-30)

Train a robot policy in one pedestrian simulator (row), evaluate it in every simulator (column).

| | Simulator | Pedestrians | Reacts to robot | Code |
| --- | --- | --- | --- | --- |
| 1 | **Replay** | follow the recorded (or scripted) paths exactly | no (non-reactive by definition) | `pedestrians/replay.py` |
| 2 | **Social Force** | Helbing social forces toward their destination (`pedestrians.yaml` parameters) | yes (repulsion) | `pedestrians/social_force.py` |
| 3 | **ORCA** | RVO2 port, goal mode, default `OrcaParams` (neighbour distance 5 m, 10 neighbours, 2 s horizon, robot horizon 2 s, wall lines) | yes (robot = non-reciprocal moving disc) | `pedestrians/orca.py` |
| 4 | **SocialVAE** | official SocialVAE (pinned upstream code), STEPS checkpoint `experiments/pretrained/socialvae_transfer_v1_steps_0` (the one used for the STEPS closed loop in `stars-final` `paper_bench.py`); predict 12 × 0.4 s, execute 4, re-predict | yes (robot = one more neighbour) | `pedestrians/socialvae_crowd.py` |
| 5 | **STREAM†** | goal-conditioned, rollout-fine-tuned STARS (`ep_rft_tsg_s1`), **no soft ORCA filter**; re-forecast every 0.4 s, execute the first step | yes (robot = a plain pedestrian node, zero-shot) | `pedestrians/stream_crowd.py` |

* **Destinations.** Social Force, ORCA and STREAM† walk to the same destination: the end of each
  pedestrian's reference trajectory (scripted end point, or the last recorded position in recorded
  STEPS scenes). STREAM† reads it as its goal input `(x, y, valid = 1)`. Replay and SocialVAE have no goal.
* **The robot in STREAM†** enters the graph as an ordinary pedestrian node with its true (simulated)
  positions and, as its goal input, its navigation goal (every pedestrian node has its destination as goal;
  the robot is treated the same way). There is no robot node type.
* **STREAM† model seed.** Training uses model seed 1 (`ep_rft_tsg_s1`) only. The 5×5 matrix evaluates in the
  same model (s1); two supplementary columns evaluate every policy in model seeds 2 and 3 (`ep_rft_tsg_s2`,
  `ep_rft_tsg_s3`) to show whether STREAM-trained policies depend on the particular model instance.
* **All pedestrians react to the robot** in simulators 2-5. There is no "ignores the robot" condition.
* **Learned crowds (4, 5)**: as in the existing STARS crowd, every pedestrian follows its reference for its
  first 3.2 s (the 8-step history the models need) and is handed over to the model at the first re-forecast
  after that; moves that would cross a wall slide along it; nobody overlaps the robot
  (`resolve_robot_contact`, as for every reactive model). Latent noise is drawn per scene (`scene_noise.py`),
  so the robot-absent counterfactual run uses the same draws as the run with the robot. SocialVAE pedestrians
  leave when their reference ends; STREAM† pedestrians leave on arrival (within 0.3 m of a destination that is
  not their start, as Social Force and ORCA) or 10 s after their reference ends.

**Learners** (3 seeds each, per training simulator):

* **PPO subgoals** (`policies/ppo.py`, the existing PPO-subgoal network, training loop adapted from
  `train_ppo.py` with the per-step reward below): every 1 s a network picks a subgoal (offset ≤ 3 m from the
  goal); the v4 trajectory-rollout controller (its 11 v4 weights, STARS predictor, hard safety filter) drives to
  it. 200 iterations × 216 fresh training scenes (24 per kind); seeds 0, 1, 2.
* **CMA-ES** over the controller's 11 cost weights (`train_cmaes.py` machinery, the seed-study setup
  `cmaes_crowd_principles.yaml`): population 32, 200 generations, σ0 = 0.1, 72 training scenes per generation
  redrawn every 10 generations, validation on 216 scenes every 5 generations. Seed s starts from random
  weight set s (`--random-init s`, the seed-study convention); seeds 0, 1, 2.
* **References, no training**: default weights; random weights (the three CMA-ES starting points,
  seeds 0-2); the old v4 (CMA-ES in the old STEPS-only STARS crowd with the old objective). Evaluated in every column.

Every learner and reference uses the same robot (Jackal-like differential drive, 0.3 m radius, 1 m/s), the
same planner and predictor (STARS `cvae_kl01_finetune`, prior mean, every 0.2 s), the same scenes and the same reward.

**Scenes**: the existing generator and splits: 9 kinds (crossing, head-on, overtaking, following, oncoming
group, narrow passage, standing group, two-way corridor, recorded STEPS crowd); train / validation / test
seeds disjoint, recorded scenes split by recording. Train on train scenes, select on validation
(CMA-ES: best validation J of the distribution mean or generation best, every 5 generations; PPO: best
validation J every 5 iterations, greedy policy), report on the 270 test scenes (9 kinds × 30). Success =
within 1.0 m of the goal; time limit 30 s.

## Reward (identical in every training simulator; `src/simplenavsim/policy_matrix/reward.py`)

Distances to people are surface to surface (robot disc to pedestrian disc), evaluated every 0.1 s over the
robot's live steps; `T_max` = 30 s.

**Episode-level objective** (CMA-ES fitness, and validation selection for both learners):

    J = SPL − 2·C − 1.0·I − 0.2·Pz − 0.3·T − 1.0·D

| Term | Definition |
| --- | --- |
| SPL | success × ℓ / max(ℓ, path driven), ℓ = straight-line distance from start to the 1 m goal circle |
| C | 1 if the episode ended in a collision (pedestrian or static obstacle) |
| I | intimate-zone rate: share of live steps with a pedestrian closer than 0.45 m |
| Pz | personal-zone rate: share of live steps with a pedestrian closer than 1.2 m |
| T | episode time / 30 s (1 on failure) |
| D | counterfactual disruption `disruption_local` (`core/metrics.py`): for each pedestrian that came within 3 m of the robot, the mean distance between its position with the robot and without it (same scene, simulator and noise) over the steps it was within 3 m; averaged over those pedestrians (m) |

**Per-step reward** (PPO; summed over each 1 s decision, γ = 0.99, λ = 0.95):

    r_k = progress_k − (1.0·i_k + 0.2·p_k + 0.3 + 1.0·d_k)·Δt / T_max + [success at k]·SPL − 2·[collision at k]

| Term | Definition |
| --- | --- |
| progress_k | (distance to goal at k−1 − distance at k) / max(1 m, ℓ) |
| i_k, p_k | 1 if the nearest pedestrian is closer than 0.45 m / 1.2 m at step k |
| d_k | mean, over pedestrians within 3 m of the robot at step k (present in both runs), of the with-vs-without-robot displacement (m): the per-step form of D |
| Δt / T_max | 0.1 s / 30 s: an episode's penalties sum to (time in the condition) / 30 s, i.e. the episode rates of J weighted by the share of the time limit used |

The weights (1, 2, 1, 0.2, 0.3, 1) are the same in both forms and in every row. **In Replay, D and d_k are 0 by
construction**: pedestrians never react, so their positions with and without the robot are identical. Human
reference-path deviation is a reported metric only, never a reward term.

## Metrics (test, 95% CI over scenes × seeds)

Bootstrap percentile intervals (2,000 resamples of policy seeds and scenes), overall and per scene kind.

* Task: SPL, success, time to goal (successes only), collisions (any), the objective J.
* SEAN 2.0 set (implementation of the concurrent policy-transfer study, `stars-forecasting/docs/results/
  policy_transfer_2026-11-30/sean_eval.py::sean_metrics`, reused unchanged; its SHA-256 is in `provenance.json`):
  Completed (final pose within 1.2 m of the goal), path length (1 Hz poses), minimum and final distance to goal,
  time not moving, path irregularity, path efficiency; robot-on-person and person-on-robot personal-zone (1.2 m)
  and intimate-zone (0.45 m) entries; robot-on-person and person-on-robot collisions; static-obstacle collisions.
  Path length, irregularity and efficiency are averaged over completed episodes.
* Reward terms: intimate-zone and personal-zone rates, counterfactual disruption D.
* **Human-path deviation** (metric only): over pedestrians that came within 3 m of the robot, the mean distance
  between a pedestrian's simulated position and its reference (recorded or scripted) position at the same time;
  reported with the robot and as with-minus-without the robot.

## Results (test, 270 scenes; all 3 seeds)

Objective J (mean [95% CI over scenes × seeds]); columns = evaluation simulator. Full metric set: [`tables.md`](tables.md).

| Trained in ↓ / evaluated in → | Replay | Social Force | ORCA | SocialVAE | STREAM† |
| --- | --- | --- | --- | --- | --- |
| Default weights | 0.482 [0.392, 0.567] | 0.325 [0.268, 0.381] | 0.537 [0.473, 0.593] | -0.100 [-0.285, 0.085] | 0.332 [0.237, 0.420] |
| Random weights | -0.308 [-0.576, -0.027] | -0.070 [-0.338, 0.125] | 0.191 [-0.285, 0.473] | -0.420 [-0.745, -0.150] | -0.278 [-0.644, 0.061] |
| Old v4 | 0.701 [0.666, 0.728] | 0.434 [0.378, 0.482] | 0.681 [0.651, 0.708] | 0.336 [0.223, 0.445] | 0.581 [0.541, 0.619] |
| PPO, Replay | 0.679 [0.632, 0.716] | 0.422 [0.373, 0.469] | 0.665 [0.627, 0.697] | 0.360 [0.251, 0.460] | 0.567 [0.524, 0.608] |
| PPO, Social Force | 0.682 [0.641, 0.717] | 0.445 [0.396, 0.486] | 0.656 [0.617, 0.689] | 0.330 [0.216, 0.437] | 0.560 [0.514, 0.603] |
| PPO, ORCA | 0.696 [0.657, 0.727] | 0.434 [0.386, 0.477] | 0.666 [0.628, 0.700] | 0.345 [0.236, 0.444] | 0.576 [0.532, 0.615] |
| PPO, SocialVAE | 0.694 [0.652, 0.726] | 0.444 [0.395, 0.487] | 0.671 [0.630, 0.704] | 0.333 [0.214, 0.444] | 0.566 [0.512, 0.611] |
| PPO, STREAM† | 0.687 [0.641, 0.724] | 0.431 [0.378, 0.479] | 0.665 [0.618, 0.701] | 0.348 [0.237, 0.451] | 0.572 [0.526, 0.615] |
| CMA-ES, Replay | 0.699 [0.659, 0.731] | 0.496 [0.464, 0.528] | 0.703 [0.674, 0.730] | 0.341 [0.222, 0.447] | 0.590 [0.551, 0.628] |
| CMA-ES, Social Force | 0.675 [0.630, 0.710] | **0.563** [0.529, 0.591] | 0.688 [0.652, 0.716] | 0.520 [0.438, 0.594] | 0.582 [0.533, 0.624] |
| CMA-ES, ORCA | 0.698 [0.654, 0.732] | 0.510 [0.480, 0.540] | **0.724** [0.701, 0.745] | 0.390 [0.287, 0.485] | 0.593 [0.550, 0.632] |
| CMA-ES, SocialVAE | 0.611 [0.554, 0.666] | 0.475 [0.427, 0.516] | 0.643 [0.599, 0.684] | **0.536** [0.480, 0.587] | 0.506 [0.440, 0.567] |
| CMA-ES, STREAM† | 0.701 [0.653, 0.741] | 0.531 [0.504, 0.559] | **0.724** [0.689, 0.751] | 0.447 [0.346, 0.533] | **0.629** [0.592, 0.662] |

The scene-level intervals above overlap a lot because scenes differ much more than policies; differences between
rows on the same scenes are tighter (paired bootstrap, [`paired.md`](paired.md)). Findings, each holding for the mean
of 3 seeds with the paired 95% CI excluding 0 unless stated:

1. **CMA-ES trained in the evaluation simulator is best or tied-best in every column.** Diagonal minus every other
   CMA-ES row: Social Force +0.032 to +0.088; STREAM† +0.036 to +0.123; SocialVAE +0.089 to +0.196 except
   CMA-ES-Social Force (+0.016 [-0.053, +0.096], a tie); ORCA ties CMA-ES-STREAM† (-0.000 [-0.027, +0.031]) and
   CMA-ES-Replay (+0.021 [-0.004, +0.050]); Replay ties every row except CMA-ES-SocialVAE (worse by 0.087).
2. **CMA-ES-STREAM† transfers best off its diagonal**: in Replay and ORCA it ties the best row; in the held-out
   STREAM† model seeds 2 and 3 it stays ahead of CMA-ES trained in Social Force (+0.058, +0.062) and SocialVAE
   (+0.096, +0.124), ahead of v4 in model s2 (+0.040) but not significantly in s3 (+0.027 [-0.003, +0.051]); against
   CMA-ES-ORCA it ties in both (+0.027, +0.016), against CMA-ES-Replay it is ahead in s2 (+0.031) and ties in s3. So the STREAM†-trained policy does not depend on the one model instance it was
   trained in.
3. **CMA-ES trained in SocialVAE or Social Force learns a distance-keeping policy**: personal-zone rate 0.10-0.13
   (SocialVAE) and 0.12-0.16 (Social Force) vs 0.30-0.35 for v4, and the lowest disruption D in the reactive columns.
   The SocialVAE-trained one pays for it: time to goal 12.9-13.2 s vs 10.3-10.7 s for v4, SPL 0.80-0.82 vs
   0.89-0.91, success 94-96%; it is the worst CMA-ES row in Replay, ORCA and STREAM†. The Social Force-trained one
   loses less (SPL 0.84-0.87, success ≥ 98%).
4. **PPO subgoals do not change the v4 controller measurably.** In all 35 PPO cells (5 rows × 7 columns), PPO minus
   v4 lies within [-0.027, +0.024]; 6 are slightly negative with CIs excluding 0 (4 of them PPO-Social Force), none
   positive. Validation J rose by +0.01-0.05 over the untrained network (iteration 0 = v4), which did not
   reproduce on test (selection over 40 validations). The training simulator makes no measurable difference for PPO.
5. **The old v4 remains a strong reference** (it was tuned in a STARS crowd that reacts to the robot): it is beaten
   by the diagonal CMA-ES rows in Social Force (+0.129), ORCA (+0.043), SocialVAE (+0.200) and STREAM† (+0.048),
   and tied in Replay.
6. Success is 97-100% for every trained row in every column except CMA-ES-SocialVAE (94-96%); collisions ≤ 2.6%
   everywhere for trained rows (random weights: up to 20%). SocialVAE is the hardest column for every policy
   (lowest J, most collisions).

Notes: D is 0 in Replay by construction. STREAM† pedestrians in recorded STEPS scenes move slower than the
recordings (mean 0.05 vs 0.19 m/s; mostly people standing in the recording, whom STREAM keeps still; moving ones
0.33 vs 0.64 m/s); the paper's own STEPS closed loop shows the same (`stream_goal_nofilter` 0.014 vs 0.070 m/s),
so this is the model's behaviour, not the integration (goal flags set to 0 make it slower, not faster).

## Provenance

`provenance.json`: per cell the evaluation file, policy spec (checkpoint path), git commit and runtime; per training
run its best generation / iteration and validation J; the SHA-256 of the SEAN 2.0 metric source. Training runs:
`checkpoints/policy_matrix/train/{cmaes,ppo}_<sim>_s<seed>/` (CMA-ES: `generations.jsonl`, `best_policy.yaml`;
PPO: `progress.jsonl`, `best.pt`, `best_policy.yaml`). Evaluations: `checkpoints/policy_matrix/eval/<sim>/<policy>.pkl`
(per-scene metrics and trajectories) and `_scenes.pkl` (scenes and the robot-absent run). Queue logs:
`runs/policy_matrix/queue/*.log`. One bug fixed during the runs: PPO resume on GPU restored the RNG state on the GPU
(commit "restore RNG state on CPU"); the five seed-0 PPO runs resumed from their own `state.pt`, nothing was rerun.

## Reproduce

```bash
cd /scratch/09865/mmunje/stars-policy-transfer        # branch policy-transfer
P=simplenavsim/scripts/policy_matrix.py
python $P cmaes --sim orca --seed 0                   # checkpoints/policy_matrix/train/cmaes_orca_s0
python $P ppo   --sim orca --seed 0                   # checkpoints/policy_matrix/train/ppo_orca_s0
python $P eval  --sim stream --policies v4 cmaes_orca_s0 ppo_orca_s0   # checkpoints/policy_matrix/eval/stream/
python $P report                                      # this folder's tables
python simplenavsim/scripts/policy_matrix_paired.py   # paired.md
# queue on Horizon: runs/policy_matrix/make_queue.sh; runs/policy_matrix/keeper.sh (30-min resumable chunks)
```

Simulator names: `replay`, `social_force`, `orca`, `socialvae`, `stream` (evaluation also `stream_s2`, `stream_s3`).
