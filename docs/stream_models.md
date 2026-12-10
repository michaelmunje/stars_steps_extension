# STREAM models (weights-v2)

Download `stream_weights_v2.tar.gz` from the [weights-v2 release](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v2) and unpack it at the repository root (`tar xzf stream_weights_v2.tar.gz`). Code: branch [`stars-final`](https://github.com/michaelmunje/stars_steps_extension/tree/stars-final) (models, benchmarks, floor plan) and [`policy-transfer`](https://github.com/michaelmunje/stars_steps_extension/tree/policy-transfer) (robot simulator, see [simulator.md](https://github.com/michaelmunje/stars_steps_extension/blob/policy-transfer/docs/simulator.md)).

| Path (`experiments/stars_ma/runs/…/checkpoints/best.pt`) | Model |
|---|---|
| `ep_rft_tsg_s{1,2,3}` | **STREAM† (goal-conditioned)**, main model. Trained on PTDPES, STEPS (train), Grand Central, MADRAS. ETH/UCY never seen. No ORCA filter. |
| `ep_rft_ts_s{1,2,3}` | **STREAM goal-free**, same recipe without the goal input. |
| `fp_rft_map_s{1,2,3}` | STREAM† trained on STEPS only, with the aligned GDC floor plan (8 × 8 m egocentric occupancy patch). Needs `experiments/floorplan/plan_bank.pt`. |
| `fp_rft_nomap_s{1,2,3}` | Its control: identical STEPS-only training without the map. |

Seed 1 is the default; seeds 2–3 are the other training seeds used for the error bars. Each run also has its `config.json`.
The bundle also includes the 30 policy-matrix robot policies (`checkpoints/policy_matrix/train/{cmaes,ppo}_<sim>_s{0,1,2}`).
The robot planner's own pedestrian predictor (`cvae_kl01_finetune`) is in [weights-v1](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v1).

All models run at 0.4 s steps, read 8-step (3.2 s) histories, and predict 12 steps (4.8 s). In closed loop they re-predict every step and execute the first predicted step.

## STREAM† v2 (weights-v3)

`ep_rft_tsg_v2_s{1,2,3}` in [weights-v3](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v3): STREAM† plus 6 RFT epochs with a pairwise overlap hinge (weight 10). Held-out ETH/UCY: overlaps < 0.2 m 8.0 → 4.2 %, close passes < 0.4 m 20.2 → 15.2 % (recorded 15.6 %), stronger reactions to a controlled agent, ADE unchanged. Load exactly like STREAM† (same code, same inputs). Details: `results/model_fixes_2026-12-07/README.md` on branch `model-fixes`.

## STREAM-rf: realism-first simulator (weights-v4)

`mf_rf_last_s{1,2,3}` in [weights-v4](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v4): STREAM† + overlap hinge (10) + speed-distribution term (0.3) + energy score (0.5), 6 RFT epochs. Recommended **for crowd simulation and policy training**, run with the delayed preferred-speed adapter (`PreferredSpeedExecutor(patience=10)`, `src/simplenavsim/realism/speed_adapter.py` on branch `model-fixes`). Versus STREAM†: realistic walking speed (1.05×/1.10× vs 0.92×/0.42×), freezing 2% vs 6–10%, 2.6× rollout diversity, long-episode stalls 26% vs 44% (real 23%), stall bouts 14.5 s vs 82 s (real 14.4 s); cost +5% ETH/UCY / +15% STEPS 8 s ADE. For forecasting benchmarks use v2.

## STREAM-rfmix: robot-aware simulator (weights-v5)

`thor_rfmix_f100_s{1,2,3}` in [weights-v5](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v5): STREAM-rf fine-tuned on THÖR-MAGNI moving-robot windows mixed 1:1 with its human pretraining data (keeps rf's losses). Use **with the sp10 adapter for crowd simulation with a robot**. Its response to a moving robot depends on the robot's true position (vs blind and time-shifted controls) but is still weaker than people's (near-robot overlap 13% vs real 0.6%). Little forgetting on STEPS; +11% ETH/UCY 8 s ADE. Code and results: branch `thor-magni`.

> **Important (bug fix, 2026-12-10):** the decoder skips its social layer when a whole batch has no neighbour edges (e.g. a single pedestrian simulated alone), a path never seen in training, which makes lone agents slow down (~0.55× speed). For simulation set `model.model.decoder.always_social = True` on `sim.Stars` (or `forecaster.decoder.always_social = True`); the switch is on branch `model-fixes` (`src/baselines/stars_ma_model.py`). It changes nothing when any edge exists (ETH/UCY/STEPS benchmarks identical to 3 decimals) and makes lone agents realistic (0.88–0.91× speed, lowest lone ADE vs CV/SFM/ORCA).

## STREAM-rfmix-ro30: recommended robot-aware simulator (weights-v6)

`thor_rfmixro30_f100_s{1,2,3}` in [weights-v6](https://github.com/michaelmunje/stars_steps_extension/releases/tag/weights-v6) supersedes rfmix (v5): same THÖR mix fine-tune from STREAM-rf plus a pedestrian–robot overlap penalty (weight 30). Near a moving robot (THÖR): min distance 1.41 m = real, overlap 5.7% (rfmix 13.4%, real 0.6%), response tied to the true robot position; small forgetting cost. Use with sp10 and `always_social`.

## Run (closed loop)

Environment: `uv sync` (or `pip install -e .`), then run from the repo root with `PYTHONPATH=src`.

```python
import numpy as np
from simplenavsim.realism.sim import Stars

B, N = 1, 3                                       # batch of scenes, pedestrians per scene
t = np.arange(8)[:, None] * 0.4
obs = np.zeros((B, N, 8, 2))                      # world-frame positions (m), last 8 steps, oldest first
obs[0, 0] = np.hstack([-4 + 1.2 * t, 0 * t])
obs[0, 1] = np.hstack([4 - 1.2 * t, 0.3 + 0 * t])
obs[0, 2] = np.hstack([0 * t, -3 + 1.0 * t])
x = {"obs": obs, "obs_valid": np.ones((B, N, 8), bool), "agents": np.ones((B, N), bool),
     "goal": np.array([[[6, 0], [-6, 0.3], [0, 4]]], float)}   # world-frame goals; ignored by goal-free

model = Stars("experiments/stars_ma/runs/ep_rft_tsg_s1/checkpoints/best.pt", device="cpu")   # or ep_rft_ts_s1
traj = model(x, 20, seed=0)                       # [B, N, 20, 2]: positions every 0.4 s (8 s)
```

- `Stars` is in [`src/simplenavsim/realism/sim.py`](https://github.com/michaelmunje/stars_steps_extension/blob/stars-final/src/simplenavsim/realism/sim.py). Per step it builds the graph from all agents' histories, predicts 12 steps, and executes step 1.
- The CVAE latent noise follows AR(1) with ρ = 0.8 (`intent_correlation`). `seed` sets the draw, and `with_mode()` gives a deterministic rollout.
- Optional test-time ORCA filter: `model.with_executor(hybrid.executor(...))`. See `make_sim` in [`simplenavsim/scripts/paper_bench.py`](https://github.com/michaelmunje/stars_steps_extension/blob/stars-final/simplenavsim/scripts/paper_bench.py).
- Open-loop forecasting: use `baselines.train_stars_ma.load_forecaster` with `encode` / `decode`, as in `Stars._rollout`.
- Paper benchmark (held-out ETH/UCY, 549 windows): `python simplenavsim/scripts/paper_bench.py sim --set ethucy --methods stream_goal_nofilter_s1,stream_nogoal_nofilter_s1`, then the `metrics` and `stats` commands.

## Floor-plan model (STEPS atrium only)

```python
import torch
from baselines import floorplan as FP
from baselines.walkmap import MapBank

model = Stars("experiments/stars_ma/runs/fp_rft_map_s1/checkpoints/best.pt")
model.model.map_bank = MapBank.from_state(torch.load(FP.PLAN_BANK, weights_only=False)["bank"], "cpu")
model = model.with_executor(FP.WallConstraint())   # optional: steps never enter a wall (slide along it)
x["map_id"] = np.array([0])                         # per scene; map 0 = aligned GDC plan; positions in the STEPS frame
traj = model(x, 20, seed=0)
```

Code: [`src/baselines/floorplan.py`](https://github.com/michaelmunje/stars_steps_extension/blob/stars-final/src/baselines/floorplan.py) (plan, patch, `WallConstraint`); benchmark [`simplenavsim/scripts/floorplan_bench.py`](https://github.com/michaelmunje/stars_steps_extension/blob/stars-final/simplenavsim/scripts/floorplan_bench.py); results `results/floorplan_2026-12-04/README.md`. The plan-to-STEPS alignment is `results/floorplan_2026-12-04/transform.json`.
