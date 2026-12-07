# D7 model fixes: STREAM † weaknesses, diagnoses, one-change fixes (ledger, started 2026-12-07)

Plan: `docs/model_weaknesses_2026-12-07.md`. Default model: STREAM † = `ep_rft_tsg_s{1,2,3}`.
Rule: a change is adopted only if the paired block-bootstrap 95 % CI excludes 0 with the same sign in all 3 training
seeds (on the metric it targets) **and** ADE is not worse; one change at a time against a matched control.
Branch `model-fixes`, worktree `/scratch/09865/mmunje/stars-fixes`.

## 0. Tools

* `simplenavsim/scripts/scorecard.py` — the scorecard for any checkpoint (`--runs <run stem>` →
  `experiments/stars_ma/runs/<stem>_s{1,2,3}`; closed loop without filter through `paper_bench`, method
  `stream_ck_<stem>_s<k>`). Held-out ETH/UCY (549 windows) + STEPS test (600), 3 seeds × 5 rollouts. Metrics: ADE
  4.8/8/12 s, FDE 8 s, overlap < 0.2 m and close pass < 0.4 m (% scored agents, 8 s, groups excluded), speed ratio
  (sim / recorded speed over the same agent-steps, 8 s), mean speed, speed W1, NN-distance W1, goal reached,
  freezing, spread across rollouts at 4.8 / 8 s and spread / error (1 = as spread as a calibrated sampler, < 1
  under-dispersed), energy score at 8 s (proper; lower better), walking-group cohesion (observed group pairs that
  stay < 1.5 m for 8 s). `compare --pairs a:b` gives paired per-seed CIs and the claim.
  Trajectories in `experiments/model_fixes/scorecard` (git-ignored); tables in `scorecard/`.
* `simplenavsim/scripts/mf_diagnose.py` — W1 overlap classes, W2 speed per horizon / observed-speed bucket,
  open-loop speed and spread per forecast step, W3 freezing classes (`diag/`).
* Code changes (all off by default, existing checkpoints / runs unchanged): `train_stars_ma.py`
  `--rft-overlap-weight/--rft-overlap-radius` (W1), `--rft-speed-dist-weight` (W2b), `--rft-energy` (W5/W2);
  `sim.Stars.with_goal_fn` + `floorplan.WaypointGoals` (W4); `paper_bench` method `stream_ck_*`;
  `floorplan_bench` methods `fp_*_wp_s<k>`.
* Jobs: `runs/model_fixes/` (queue + keeper, IRI26025, ≤ 2 nodes). Fine-tunes: `runs/model_fixes/ft.sh` = the
  walkability control recipe (6 more RFT epochs of `ep_rft_tsg_s<k>`, 12-step rollouts, LR 5e-5, closed-loop val
  selection) + one change → `mf_<name>_s<k>`. Matched control = `wm_ft_nomap_s<k>` (that exact recipe, no change).

## 1. Baseline scorecard of STREAM † (`scorecard/baseline.md`)

Reproduces the published no-filter numbers exactly (ADE 0.414 / 0.708 / 1.031, overlap 8.0 %, goal 85.1 %,
freezing 10.1 %). Pooled over 3 training seeds × 5 rollouts, 95 % block-bootstrap CI.

| ETH/UCY | ADE 4.8 / 8 / 12 s | overlap < 0.2 m | close < 0.4 m | speed ratio | speed W1 | NN W1 | goal | frozen | spread 8 s | spread / err 8 s | cohesion (real 87.2 %) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| STREAM † (`ep_rft_tsg`) | 0.414 / 0.708 / 1.031 | 8.0 [5.5, 10.7] | 20.2 | 0.918 [0.893, 0.945] | 0.040 | 0.035 | 85.1 | 10.1 | 0.152 m | 0.111 | 96.3 |
| same, before RFT (`ep_tsg_pre4`) | 0.518 / 0.983 / 1.547 | 11.3 | 27.0 | 1.128 | 0.072 | 0.079 | 80.5 | 13.6 | 1.230 m | 0.596 | 84.2 |
| goal-free STREAM (`ep_rft_ts`) | 0.486 / 0.861 / 1.305 | 6.1 | 16.5 | 0.883 | 0.055 | 0.030 | 45.5 | 17.1 | 0.172 m | 0.092 | 98.6 |

| STEPS test | ADE 4.8 / 8 / 12 s | overlap | close | speed ratio | speed W1 | goal | frozen | spread / err 8 s | cohesion (real 98.7 %) |
|---|---|---|---|---|---|---|---|---|---|
| STREAM † | 0.097 / 0.123 / 0.143 | 0.1 | 0.3 | 0.421 [0.390, 0.452] | 0.053 | 73.7 | 6.3 | 0.103 | 100.0 |
| before RFT | 0.106 / 0.136 / 0.161 | 0.2 | 0.6 | 0.324 | 0.061 | 70.1 | 6.9 | 0.475 | 99.9 |

Scorecard items not covered here: wall crossings / obstacle probe (floor-plan models only, section W4); D1
controlled-agent responsiveness (not yet available from D1).

## 2. W6 — open loop of the final model (no new compute)

The open-loop ETH/UCY LOSO evaluation of the final checkpoint already exists: `ep_zs_rft_tsg_s{1,2,3}` in
`results/goal_conditioned_2026-12-03/openloop*` **is** `ep_rft_tsg_s{1,2,3}` (`forecast_bench.predict.protocol_checkpoint`).
Leak-free subset (goal beyond 4.8 s, 32,942 agents), K = 20:

| Row | 1-sample ADE | 1-sample FDE | ADE_ML | minADE20 | contact < 0.2 m |
|---|---|---|---|---|---|
| **STREAM † final (`ep_rft_tsg`)** | **0.423** [0.380, 0.484] | **0.772** | **0.364** [0.329, 0.410] | 0.212 [0.191, 0.239] | 4.5 % |
| STREAM † before RFT (`ep_tsg_pre4`) | 0.427 | 0.782 | 0.360 | 0.209 | 4.2 % |
| A (no SSL, no RFT, goal-free; old paper row) | 0.571 | 1.179 | 0.458 | 0.251 | 3.8 % |
| B (A + LOSO fine-tune) | 0.567 | 1.206 | 0.448 | 0.239 | 4.0 % |
| SocialVAE / MoFlow / AgentFormer (official) | 0.641 / 0.970 / 1.019 | | 0.467 / 0.558 / 0.514 | 0.245 / 0.210 / 0.223 | 5.4 / 4.7 / 5.1 % |

Paired, per seed (claim in all 3): final − A: ss ADE −0.14 to −0.16, ADE_ML −0.09 to −0.10, minADE20 −0.03 to −0.04
(all claim); final − before-RFT: ADE_ML +0.002 to +0.008 and minADE20 +0.003 to +0.004 (claim, negligibly worse),
ss ADE n.s. **Verdict: the final model holds up in open loop; report STREAM † everywhere** (it is better than the
old paper checkpoint on every open-loop metric). Caveat: the † rows read the oracle goal.

## 3. Diagnoses (baseline trajectories; `diag/`, `mf_diagnose.py`)

### W1 overlaps (`diag/w1_overlap_classes.csv`)
ETH/UCY, STREAM †: 112 overlap pair-events per rollout vs 16 in the replay. Of the simulated overlaps:
* 59 % involve an agent **standing** at t0 (< 0.2 m/s), 16 % crossing, 13 % same direction, 12 % head-on; symmetric
  head-on (lateral offset < 0.5 m) only 7.6 %. So the "incompatible passing side" story is a minor part.
* 98 % in dense windows (16+), 68 % with ≥ 4 neighbours within 2 m; 17 % of the pairs started < 1 m apart but
  were not an observed group (near-groups).
* In 48 % the real pair also came < 0.6 m (24 % < 0.4 m): the model makes already-close passes slightly too close.
* Median duration 1 step (a graze), only 4 % with both agents standing at the overlap.
STEPS has almost no overlaps (0.1 %; mostly same-direction near-group pairs). Conclusion: overlaps are brief
grazes in dense crowds, largely around standing people — a geometric (distance) failure that a pairwise hinge on
executed positions targets directly; groups must be excluded (done: observed-group rule + cap at the true closest
approach).

### W2 under-speed (`figures/w2_w5_speed_spread_vs_time.png`, `diag/w2_*.csv`)
* **RFT causes it.** Speed ratio vs horizon on ETH/UCY: before RFT 0.99 → 1.04 → 1.00 at 0.4 / 4.8 / 8 s;
  after RFT 0.96 → 0.87 → 0.73. In open loop RFT changes nothing (pred / true speed 0.97–1.00 for steps 1–8 both),
  so it is a closed-loop effect of the RFT objective, not of the decoder or the KL.
* **Walkers are fine; starters are not.** By observed speed at t0 (ETH/UCY, 8 s): 0.6–1.0 m/s ratio 0.97, 1.0–1.4
  m/s 1.01, ≥ 1.4 m/s 1.06; but agents standing at t0 (< 0.2 m/s; 950 of 2,460 agents) move at 0.47 × the real
  speed and slow walkers (0.2–0.6) at 0.93. STEPS (89 % of agents standing at t0): standing 0.24, slow 0.33.
  The deficit is "fails to start walking", i.e. hedging over the uncertain start time.
* **Latent use collapses in closed loop.** Spread across rollouts at 8 s: 1.23 m before RFT → 0.15 m after (8×);
  spread / error 0.60 → 0.11 (ETH/UCY), 0.48 → 0.10 (STEPS). In open loop the first forecast step's sample spread
  halves after RFT (0.017 → 0.008 m; spread / error 0.44 → 0.16), later steps unchanged — the closed loop executes
  only the first step, so RFT's L2 has taught the model to make the *executed* step ignore z (regression to the
  mean exactly where it matters). Prediction: a lower KL alone will not fix this (the prior is not the problem; the
  executed step's z-sensitivity is); a proper scoring rule on the rollouts (energy score) should.

### W3 freezing (`diag/w3_freeze_classes.csv`)
Frozen agents (ETH/UCY, STREAM †, 7,041 agent-rollout events): 77 % were **standing at t0** (the real person
starts walking later; the sim agent does not), 79 % have a neighbour < 1 m during the freeze (standing clusters),
77 % in dense windows, 31 % within 3 m of the goal, only 2.6 % start in the first 0.8 s. Same picture on STEPS
(74 % standing at t0). Before RFT freezing is *higher* (13.6 %), so it is a model-wide start-up failure, and
the same mechanism as the W2 standing-agent deficit. Not dense walker deadlocks or symmetric standoffs.
→ Covered by the W2/W5 fixes; no separate ρ sweep / stall penalty unless those fail.

### W5 diversity
Confirmed, strongly, in closed loop (above: spread / error 0.11, an 8× collapse from 0.60 before RFT). Open-loop
minADE20 barely moves (0.209 → 0.212), so the open-loop metric hides it. Simulators need the closed-loop spread →
energy-score RFT (two rollouts per batch; proper scoring rule, so hedging is no longer optimal) vs the matched
two-rollout L2 control.

(experiments below)
