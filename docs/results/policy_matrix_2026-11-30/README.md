# Robot policies: training simulator × evaluation simulator (SimpleNavSim)

Status: **pipeline built, smoke-tested (CPU) in all five simulators, queued breadth-first over seeds (every
seed-0 training run and evaluation before any seed-1 job, then seed 2); no results yet.** Conclusions will be
written only when every cell has all 3 seeds. Tables: [`tables.md`](tables.md) (5×5 per learner and metric),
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

## Reproduce

```bash
cd /scratch/09865/mmunje/stars-policy-transfer        # branch policy-transfer
P=simplenavsim/scripts/policy_matrix.py
python $P cmaes --sim orca --seed 0                   # checkpoints/policy_matrix/train/cmaes_orca_s0
python $P ppo   --sim orca --seed 0                   # checkpoints/policy_matrix/train/ppo_orca_s0
python $P eval  --sim stream --policies v4 cmaes_orca_s0 ppo_orca_s0   # checkpoints/policy_matrix/eval/stream/
python $P report                                      # this folder's tables
# queue on Horizon: runs/policy_matrix/make_queue.sh; runs/policy_matrix/keeper.sh (30-min resumable chunks)
```

Simulator names: `replay`, `social_force`, `orca`, `socialvae`, `stream` (evaluation also `stream_s2`, `stream_s3`).
