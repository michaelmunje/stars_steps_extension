# SimpleNavSim and how STREAM drives its pedestrians

SimpleNavSim is a batched 2-D robot-navigation simulator in PyTorch, used for the policy-transfer matrix (train a robot policy in one crowd model, evaluate it in the others). Code is on branch [`policy-transfer`](https://github.com/michaelmunje/stars_steps_extension/tree/policy-transfer). Weights: [weights-v2](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v2) (STREAM, policies) and [weights-v1](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v1) (the planner's predictor `cvae_kl01_finetune`). Model usage outside the simulator: [stream_models.md](https://github.com/michaelmunje/stars_steps_extension/blob/stars-final/docs/stream_models.md).

`B` = environments in a batch (one row each, CPU or GPU), `P` = pedestrian slots.

## Quick start

```python
import torch
from simplenavsim.policy_matrix import common as C
from simplenavsim.core.scenarios import scenario_set, collate
from simplenavsim.core.rollout import rollout
from simplenavsim.core.metrics import all_metrics

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = C.base_config()                                  # robot, scenes, planner (simplenavsim/configs/cmaes_crowd_principles.yaml)
env = C.make_env_for("stream", config, device)            # stream | stream_nogoal | orca | social_force | replay | socialvae
policy = C.controller_for(env, config, device)            # v4 arc planner + STARS predictor
_, values = C.build_policy("cmaes_stream_s0", policy, [], device)   # or "v4"
batch = collate(scenario_set("test", ["crossing", "dense_flow"], 2), device)
run = rollout(env, batch, policy, policy.parameter_tensor([values] * batch.size, batch.size, device))
m = all_metrics(run, None, batch, env.robot.radius, env.robot.max_speed, env.sim.goal_tolerance)
```

Run from the repo root with `PYTHONPATH=src`. Full matrix CLI: [`simplenavsim/scripts/policy_matrix.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/simplenavsim/scripts/policy_matrix.py) (`cmaes`, `ppo`, `eval`, `report`). The design and results are in [`docs/results/policy_matrix_2026-11-30/`](https://github.com/michaelmunje/stars_steps_extension/tree/policy-transfer/docs/results/policy_matrix_2026-11-30), including `audit_2026-12-04.md`.

## Pieces

| Piece | Code | Notes |
|---|---|---|
| Scenes | [`core/scenarios.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/core/scenarios.py) | 10 kinds. 9 are used: `crossing`, `head_on`, `overtaking`, `following`, `group_toward`, `narrow_passage`, `stationary_group`, `dense_flow`, `recorded` (held-out STEPS recordings). Each pedestrian has a *reference trajectory* (scripted, or recorded). `collate` produces a `ScenarioBatch`: references, walls as segments/circles, robot start/goal, dt = 0.1 s, 30 s. |
| Environment | [`environments/lightweight/env.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/environments/lightweight/env.py) | `LightweightEnv.step`: robot is a unicycle disc (r = 0.3 m, −0.3…1.0 m/s, acceleration limits), then the pedestrian model steps. Collision = robot/pedestrian discs overlap (0.3 + 0.25 m) or robot hits a wall, which ends the episode. Success = within 1.0 m of goal. |
| Rollout | [`core/rollout.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/core/rollout.py) | `rollout(env, batch, policy, params, robot_present=True)`. `robot_present=False` gives the robot-free counterfactual used for disruption. |
| Crowd models | [`pedestrians/`](https://github.com/michaelmunje/stars_steps_extension/tree/policy-transfer/src/simplenavsim/pedestrians), registry `make_pedestrian_model` in [`core/config.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/core/config.py) | `replay`, `social_force`, `orca` (goal mode), `socialvae_crowd`, `stream_crowd`. Matrix configs: `pedestrians()` in [`policy_matrix/common.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/policy_matrix/common.py). |
| Robot policy | `controller_for` / `build_policy` in `policy_matrix/common.py`; [`policies/`](https://github.com/michaelmunje/stars_steps_extension/tree/policy-transfer/src/simplenavsim/policies) | 77-arc trajectory-rollout planner with a hard safety filter and 11 tunable parameters (CMA-ES), or a PPO subgoal network on top of it. It predicts pedestrians with the old STEPS-only STARS model. |
| Metrics / reward | [`core/metrics.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/core/metrics.py), [`policy_matrix/reward.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/policy_matrix/reward.py) | Success, collision, time, path efficiency, SEAN-style intimate/personal violations, disruption (vs. the counterfactual). J = SPL − 2C − 1·intimate − 0.2·personal − 0.3·time − 1·disruption. |

## STREAM inside the simulator

[`pedestrians/stream_crowd.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/pedestrians/stream_crowd.py) (`StreamCrowdModel`) extends [`pedestrians/stars_crowd.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/pedestrians/stars_crowd.py) (`StarsCrowdModel`). It runs the same closed loop as the paper rollout (`simplenavsim.realism.sim.Stars`, no ORCA filter):

1. **Warm-up.** A newly spawned pedestrian follows its reference trajectory for 3.2 s, which builds its 8-step history at 0.4 s.
2. **Re-forecast every 0.4 s** (`replan_every=4` sim steps, in `step`). `_forecast_goal` gathers every active pedestrian's last 8 positions (every 4th sim step from `self.buffer`) plus the **robot as one more node**, with its executed positions from `robot_buffer`. It builds the STARS graph (`graph_batch_from_padded`, 24-NN within 10 m), encodes it, samples `z = mu + sigma * eps` from the CVAE prior, and decodes 12 steps for all nodes jointly. Only the pedestrians' predictions are used.
3. **Goals.** For the goal-conditioned checkpoint `ep_rft_tsg_s*` (`decoder_recipe["goal"]`), each pedestrian's goal is the end of its reference trajectory, and the robot's goal input is its navigation goal. The goal-free `ep_rft_ts_s*` gets no goal input for any node.
4. **Execute.** Each pedestrian walks to the forecast's first-step position over the next four 0.1 s steps, in equal increments (`self.plan`). Pedestrians hand over from reference to model only at a re-forecast.
5. **Physical guards** (`StarsCrowdModel._move`):
   - a model step that would cross a wall segment slides along it (`core/geometry.block_wall_crossings`);
   - pedestrians are pushed out of overlap with the robot (`pedestrians/social_force.resolve_robot_contact`).
6. **Latent noise.** `eps` follows AR(1) with ρ = 0.8 per re-forecast. Its innovations come from a per-scene bank ([`pedestrians/scene_noise.py`](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/src/simplenavsim/pedestrians/scene_noise.py)), so the robot-present run and the robot-absent counterfactual use identical draws, and any difference is the robot's effect.
7. **Leaving.** A pedestrian is removed within 0.3 m of its goal, or 10 s after its reference ends.

**Reaction timing.** `env.step` moves the robot first, but pedestrians react to the robot's state *at the start of the step*, with no look-ahead. Because STREAM re-forecasts every 0.4 s, a robot action shows up in pedestrian motion within at most 0.4 s, through the robot node's history.

**Not modelled here.** The robot is a plain pedestrian node with no robot node type, so it is zero-shot. The STREAM crowd in this simulator does not use the floor-plan map: walls only act through the slide-along guard. The map model `fp_rft_map_s*` and its `WallConstraint` live on `stars-final` (`src/baselines/floorplan.py`) and are not wired into SimpleNavSim yet.

## Use a different checkpoint

```python
from simplenavsim.core.config import make_env
env = make_env(config["simulator"], {"model": "stream_crowd",
               "stream_crowd": {"checkpoint": "experiments/stars_ma/runs/ep_rft_ts_s2/checkpoints/best.pt",
                                "device": "cuda", "intent_correlation": 0.8, "include_robot": True}})
```

`include_robot=False` makes the crowd blind to the robot (an ablation). Relative checkpoint paths resolve from the repo root.
