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

### Lone agents (D2 finding; new test sets `ethucy_lone` / `steps_lone`)
Every walking agent (scored at 8 s, recorded mean speed ≥ 0.5 m/s) simulated alone (rest of the cohort removed);
600 ETH/UCY / 198 STEPS agents. (The natural "no neighbour within 10 m" slice has only 4 / 20 agents — too few.)

| ETH/UCY lone | ADE 8 s | speed ratio | frozen % |
|---|---|---|---|
| STREAM † | 1.78 | 0.54 | 31 |
| before RFT (`ep_tsg_pre4`) | 1.84 | 0.61 | 12.5 |
| goal-free STREAM | 1.97 | 0.50 | 23 |
| CV / SFM † / ORCA † | 1.32 / 1.14 / 1.25 | 0.98 / 0.92 / 0.90 | 2 / 2 / 2 |

STEPS lone: STREAM † 1.93 (speed ratio 0.50) vs SFM 1.81 (0.78). Confirms D2: alone, STREAM † slows to ~half speed and
is worse than every physics baseline. **Present before RFT** (0.61); RFT mainly adds freezing (12.5 → 31 %).

## 4. One-change experiments (all 3 seeds complete)

Each `mf_<x>` = 6 more RFT epochs of `ep_rft_tsg_s<k>` + one change; control `wm_ft_nomap` = the same without
change (`es` / `es0` both use 2 rollouts at 1,024 nodes; `es0` is its control).

**Selection caveat (important).** `train_stars_ma` keeps the epoch with the lowest closed-loop val ADE, epoch 0 = the
initial checkpoint included. For `es` and `spd1` it kept epoch 0 in all seeds (val ADE 0.416 → 0.427), i.e. the
"selected" checkpoints are byte-identical to STREAM † and every metric is unchanged (also `ovl10` s1, `kl02` s1, `st4` s1,
`es0` s1 kept epoch 0). The selection rule itself vetoes any change that trades a little ADE for realism. **Primary
protocol:** every run, candidates and control alike, at its last epoch (`mf_last.py` → `mf_<x>_last`, `mf_ctl_last`).
Tables: `scorecard/last.{csv,md}` (paired), `scorecard/last_levels.*`, `long/long_last.*`, `controlled/probe_last.*`;
selected-checkpoint results in `scorecard/candidates.*`, `long/long_selected.*`, `controlled/probe_selected.*`.

Claim = 95 % CI excludes 0 with the same sign in all 3 seeds (Y−/Y+); a/b values pooled.

| change (vs control) | ETH/UCY ADE 8 s | overlap < 0.2 m | close < 0.4 m | speed ratio ETH / STEPS | frozen ETH / STEPS | goal ETH | spread/err 8 s | D1 reaction stop / veer / fast | long: stalled / frozen / speed | lone speed ratio ETH | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ovl1` hinge w 1 | 0.703 / 0.705 n.s. | 7.6 / 8.7 Y− | 20.2 / 21.4 n.s. | n.s. | n.s. | n.s. | n.s. | +3.9/+1.7/+1.3 n.s. | n.s. | 0.53 / 0.51 Y+ | passes (small) |
| **`ovl10` hinge w 10** | 0.708 / 0.705 n.s. | **4.2 / 8.7 Y−** | **15.2 / 21.4 Y−** | n.s. | n.s. | 83.7 / 87.5 **Y−** | n.s. | **+10 / +10 / +4.5 pp Y+**, clearance gain Y+ | n.s. | n.s. | **adopted** |
| `spd1` speed-dist. W1 | **0.759 / 0.705 Y+ (worse)** | 9.4 / 8.7 n.s. | 23.4 / 21.4 Y+ | **1.07 / 0.93 Y+; 1.02 / 0.41 Y+** | **3.7 / 9.6 Y−; 2.2 / 6.2 Y−** | 91.0 / 87.5 Y+ | n.s. ETH, Y+ STEPS | veer +5 Y+ | **speed +0.065 Y+, frozen −1.7 Y−**, stalled n.s. | **0.62 / 0.51 Y+**, lone frozen 6 / 39 % | not adopted: ADE +7.7 % |
| `kl02` KL 0.02 | n.s. | n.s. | n.s. | n.s. | n.s. | 86.7 / 87.5 Y− | n.s. | n.s. | n.s. | 0.56 / 0.51 Y+ | not adopted |
| `st4` starter ×5 | n.s. | n.s. | 20.0 / 21.4 Y− | 0.91 / 0.93 Y− (worse) | n.s. | n.s. | n.s. | n.s. | frozen −0.7 Y− | n.s. | not adopted |
| `es` energy score (vs `es0`) | **0.717 / 0.700 Y+ (worse)** | n.s. | n.s. | n.s.; STEPS 0.46 / 0.40 Y+ | n.s. | n.s. | **0.25 / 0.11 Y+ (both sets)**, energy score better Y− | n.s. | n.s. | n.s. | not adopted: ADE +2.4 % |

Readings:
* **W1 overlaps: fixed by the hinge.** w 10 halves overlaps and cuts close passes by 6 pp with unchanged ADE, and it
  also makes the crowd react to an abrupt controlled agent (D1 probe: reaction +10 pp for stop / veer, +4.5 pp fast,
  claim; contact rate n.s.). Cost: goal reached −3.8 pp on ETH/UCY (claim; STEPS n.s.). w 1 is too weak.
* **W2 / W3 (speed, freezing): only the speed-distribution term moves them** — and by a lot (STEPS speed ratio
  0.41 → 1.02, freezing −6 / −4 pp, long-episode speed +0.065 m/s and frozen walkers −1.7 pp, lone agents' freezing
  39 → 6 %) — but ADE rises 7.7 % (claim), so it fails the rule. It overshoots on ETH/UCY (ratio 1.07). A weaker weight
  (0.3) is queued. None of the changes moves the long-episode stall share (43–44 % vs 23 % real).
* **W5 diversity: the energy score works as intended** (closed-loop spread / error 0.11 → 0.25 on both sets, the
  proper energy score improves in all seeds) but single-sample ADE rises 2.4 % (claim), as expected of a proper
  score vs the L2-optimal mean. It fails the ADE part of the rule; I flag it as a trade-off the user may prefer for a
  simulator (diversity is what W5 asks for).
* KL 0.02 does nothing for speed (as predicted by the diagnosis). Oversampling starter windows alone does nothing.

## 5. W4 — geodesic waypoint goals (no retraining; floor-plan models, obstacle probe, 100 cases × 3 seeds × 2)

| arm | enters wall | enters any obstacle | reached goal |
|---|---|---|---|
| no map, direct / waypoint / far-waypoint | 45 / **22** / 35 % | 54 / 30 / 44 % | **32** / 12 / 18 % |
| map, direct / waypoint / far-waypoint | 27 / 14 / 23 % | 39 / 22 / 32 % | 18.5 / 10 / 15 % |
| no map + wall constraint, direct / waypoint | 0 / 0 | 12 / 9.5 | 10.5 / 9.8 |
| map + wall constraint, direct / waypoint | 0 / 0 | 14 / 8.7 | 10.5 / 7.7 |

Waypoint − direct (claims): no map: wall entries −20 to −30 pp, obstacle entries −19 to −33 pp, **reached −12 to −26 pp**;
map: obstacle entries −16 to −20 pp, reached −6 to −11 pp; with the wall constraint, wall-sliding time −0.3 to −0.6 s.
Far waypoint (`_wpf`, the waypoint direction at the remaining path distance, to remove an "almost arrived" cue): weaker
on walls, reached still lower than direct (no map, claim).
**Why reaching does not improve:** the probe agents stop. Mean speed 0.85 m/s in the first 2 s, 0.2–0.4 at 4–6 s,
0.02–0.05 m/s at 10–12 s — with the direct goal too (median closest approach to the goal 1.2 m direct vs 3.1 m
waypoint). Routing is not the bottleneck; the stop / start-walking weakness (W2/W3, lone agents) is.
**Verdict:** keep `WaypointGoals` as an optional test-time adapter for wall realism (fewer wall / off-floor entries); not
a default (it lowers goal reaching).

## 6. v2 = STREAM † + overlap hinge (w 10)

Only `ovl10` passes the rule, so `ep_rft_tsg_v2_s{1,2,3}` = `mf_ovl10_last_s{k}` (weights copied, `SOURCE.json`;
recipe: `runs/model_fixes/ft.sh ovl10 <k> --rft-overlap-weight 10`, last of 6 epochs). Its full scorecard is the
`mf_ovl10_last` rows (identical weights). v2 vs STREAM † (`scorecard/v2_vs_stream.md`, `long/long_v2.md`,
`controlled/probe_v2.md`):
* ETH/UCY overlap 8.0 → 4.2 %, close passes 20.2 → 15.2 %, NN-distance W1 0.035 → 0.023, spread / error 0.11 → 0.13
  (all claim); ADE 4.8 / 8 / 12 s unchanged (0.414 / 0.708 / 1.032, n.s.); goal reached 85.1 → 83.7 (n.s. vs STREAM †;
  −3.8 claim vs the matched control); STEPS unchanged (ADE n.s.).
* D1 probe: reaction +8 to +12 pp (stop, veer), +4 to +6 pp (fast), claim in all; contact n.s.
* Long episodes: n.s. (stall still 43 % vs 23 % real). Lone agents: slightly slower (speed ratio −0.03, claim).

## 7. Next single change (queued 2026-12-08)

Dominant remaining weakness: agents that stop / fail to start (long episodes, freezing, lone agents) — present before
RFT. Queued (`runs/model_fixes/ss.sh`, `enqueue.d/90_sparse.sh`): from `ep_rft_tsg_s<k>`, 3 epochs teacher-forced
(`--rft-steps 0`) + 3 epochs RFT, last epoch kept, with sparse (≤ 2 nodes or a node with nobody within 10 m) and
starter windows drawn 5× as often (`--sparse-start-oversample 4`, arm `ss`) vs the identical schedule without
oversampling (arm `cs`); 3 seeds; scorecard + lone sets + long episodes + D1 probe. Also queued: `spd03`
(speed-distribution term at weight 0.3).

## 8. Round 3 (2026-12-08)

**`spd03`** (speed-distribution term, weight 0.3, last epoch, vs `mf_ctl_last`; `scorecard/round3.*`, `long/long_spd.*`,
`controlled/probe_spd03.*`): ADE 4.8 / 8 / 12 s 0.422 / 0.728 / 1.081 vs 0.413 / 0.705 / 1.032 (**+3.3 % at 8 s, claim
worse**); speed ratio ETH/UCY 1.05 vs 0.93, STEPS 0.90 vs 0.41 (claim); STEPS speed W1 0.026 vs 0.055 (claim); freezing
5.4 vs 9.6 % (ETH/UCY) and 3.8 vs 6.2 % (STEPS) (claim); goal reached 89.8 vs 87.5 % (claim); lone agents speed ratio
0.57 vs 0.51 (ETH/UCY) and 0.52 vs 0.47 (STEPS) (claim); long episodes: mean speed +0.03 to +0.09 m/s (claim), stalled
−4.6 / −3.0 / −1.2 pp and frozen −1.5 / −1.3 / −0.2 pp (2 of 3 seeds); D1 probe n.s. **Not adopted** (ADE rule): half the
weight keeps most of the speed / freezing gain at less than half the ADE cost (+0.023 vs +0.054 m).

**`ss` vs `cs`** (sparse / single-agent + starter windows drawn 5x in 3 teacher-forced + 3 RFT epochs, vs the same
schedule without oversampling; last epoch; evaluated as `mf_ssb_last` / `mf_csb_last`, lower-case aliases of
`mf_ssB_last` / `mf_csB_last` because `paper_bench` rejects upper-case method names; `scorecard/ss_vs_cs.*`,
`long/long_ss.*`, `controlled/probe_ss.*`):
* Lone agents: speed ratio 0.547 vs 0.545 (ETH/UCY), 0.504 vs 0.501 (STEPS), n.s.; frozen 22 vs 29 % / 25 vs 29 % (n.s.).
* Scorecard: STEPS freezing 6.0 vs 6.3 % (claim), STEPS goal reached 75.5 vs 73.7 % (claim); ETH/UCY ADE 4.8 s +0.003
  and STEPS ADE 8 s +0.002 (claim, worse); speed, overlaps, spread n.s.
* Long episodes: mean speed +0.006 to +0.009 m/s (claim, small); stalled −3.6 / −2.5 / −0.9 pp and frozen walkers
  −1.5 / −1.0 / −0.4 pp (2 of 3 seeds); NN W1 worse (claim). D1 probe n.s.
* **Not adopted:** it does not fix the lone-agent slowdown (the target), effects are small and ADE is slightly worse.
  The two-stage schedule itself (`cs` vs `mf_ctl_last`) lowers lone freezing descriptively (39 → 29 % ETH/UCY), not
  tested as a change. Conclusion: data re-weighting is not enough; the lone / start-up slowdown needs an objective
  change (the speed-distribution term is the only one that moved it) or an input change.

### Realism-first variant (recommendation; not trained — user decision)
The rule (no ADE loss) rejects every change that fixes W2 / W3 / W5, because single-sample ADE rewards the hedged,
slow, low-spread mean. The trade-offs, each vs the matched control (ETH/UCY ADE 8 s 0.705):
* `ovl10`: overlaps −4.5 pp, reactions +4 to +14 pp, ADE ±0; goal −3.8 pp.
* `spd03`: speed and freezing largely fixed (STEPS speed ratio 0.41 → 0.90, freezing −4 pp, lone and long-episode
  speed up); ADE +0.023 m (+3.3 %). `spd1`: stronger (STEPS 1.02, overshoots on ETH/UCY at 1.07), ADE +0.054 m.
* `es`: closed-loop spread / error 0.11 → 0.25, proper energy score better; ADE +0.017 m (+2.4 %).
These act on different failure modes (geometry, speed / start-up, diversity) and should combine roughly additively;
`ovl10` also offsets the extra close passes that `spd1` causes. **Recommendation:** worth training one combined
"realism-first" simulator model, `ovl10 + spd03 + es` (not `spd1`: it overshoots speed), with the same
6-epoch last-epoch recipe and the same control, 3 seeds, and reporting it next to v2 rather than replacing it. Expected
cost on ADE about +5 % (sum of +3.3 % and +2.4 %, ovl10 ±0), in exchange for realistic speed, much less freezing, 2x
the closed-loop diversity and half the overlaps. Judge it on the realism metrics (speed / NN W1, freezing, long-
episode stall, lone agents, spread / error, D1 reactions) and the energy score, and accept the ADE loss explicitly. It
does not address the long-episode stall share by much (best single change: −3 to −5 pp of 21 pp excess).

## 9. Round 4 (2026-12-09): realism-first model `rf` and a test-time preferred-speed adapter

All requests re-checked: every log exit 0, no Traceback / KeyError. Tables: `scorecard/round4.*`, `long/long_round4.*`,
`controlled/probe_round4.*`. (`ep_rft_tsg_v2` re-simulated with the current code reproduces `mf_ovl10_last` exactly.)

### A. `rf` = overlap hinge 10 + speed-distribution 0.3 + energy score 0.5 (one 6-epoch fine-tune, last epoch)
Matched control `mf_es0_last` (same two-rollout, 1,024-node recipe without the three terms); also vs v2.

| metric | `rf` | control `es0` | v2 | claim vs control |
|---|---|---|---|---|
| **ETH/UCY ADE 4.8 / 8 / 12 s** | 0.433 / 0.741 / 1.085 | 0.411 / 0.700 / 1.019 | 0.414 / 0.708 / 1.032 | **+5.9 % at 8 s (Y+, cost)** |
| STEPS ADE 8 / 12 s | 0.135 / 0.160 | 0.124 / 0.145 | 0.124 / 0.145 | +9 % (Y+, cost) |
| overlap < 0.2 m / close < 0.4 m (ETH/UCY) | 4.7 / 15.4 % | 8.2 / 20.5 % | 4.2 / 15.2 % | Y− / Y− |
| speed ratio ETH/UCY / STEPS (real 1) | 1.03 / 1.04 | 0.91 / 0.40 | 0.92 / 0.41 | Y+ / Y+ |
| STEPS speed W1 | 0.025 | 0.055 | 0.055 | Y− |
| freezing ETH/UCY / STEPS | 3.0 / 2.6 % | 9.4 / 6.3 % | 10.6 / 6.3 % | Y− / Y− |
| spread / error 8 s ETH/UCY / STEPS (calibrated 1) | 0.28 / 0.35 | 0.11 / 0.11 | 0.13 / 0.12 | Y+ / Y+ |
| energy score 8 s ETH/UCY / STEPS (lower better) | 1.216 / 0.192 | 1.274 / 0.201 | 1.278 / 0.200 | Y− / Y− |
| NN-distance W1 ETH/UCY | 0.024 | 0.036 | 0.023 | Y− |
| lone agents: speed ratio ETH/UCY / STEPS | 0.56 / 0.52 | 0.52 / 0.48 | 0.52 / 0.48 | Y+ / Y+ |
| D1 reaction stop / veer / fast | | | | +6–15 / +10 / +5–8 pp (Y+) |
| long episodes (real): mean speed (0.249 m/s) | 0.261 | 0.175 | 0.176 | Y+ |
| long: frozen walkers (8.9 %) / stall bout (14.4 s) | 10.3 % / 22 s | 14.9 % / 79 s | 14.6 % / 79 s | Y− / Y− |
| long: walkers stalled (23 %) | 35.6 % | 43.4 % | 43.0 % | −0.5 / −14.6 / −9.3 pp (2 of 3 seeds) |

**Verdict: `rf` is a strong alternative simulator model.** Every realism metric moves toward the data, most by a lot
(speed, freezing, stall bouts, diversity, overlaps, reactions; the proper energy score improves), at an explicit
single-sample ADE cost of +5.9 % (ETH/UCY 8 s) / +9 % (STEPS). It does not replace v2 (ADE rule); it is the
"realism-first" model next to it.

### B1. Test-time preferred-speed adapter (`realism/speed_adapter.py`, no training)
Per agent: preferred speed = mean of its own walking steps (observed history, then simulated); if > 1.5 m from its
goal and the model's step is < ½ that speed, the step is rescaled to the preferred speed (model direction, or toward
the goal). Same checkpoint with vs without (paired).

| metric | v2 + adapter vs v2 | rf + adapter vs rf |
|---|---|---|
| long: walkers stalled (real 23 %) | **29.3 vs 43.0 % (−14 pp, Y−)** | **21.4 vs 35.6 % (−8 to −22 pp, Y−)** |
| long: frozen walkers (real 8.9 %) | 9.6 vs 14.6 % (Y−) | 7.1 vs 10.3 % (Y−) |
| long: mean speed (real 0.249) | 0.213 vs 0.176 (Y+) | 0.292 vs 0.261 (Y+, overshoots) |
| long: stall bout (real 14.4 s) | 78 vs 79 s (n.s.) | 14.6 vs 22 s (1 of 3 seeds) |
| long: NN W1 | worse (Y+) | worse (Y+) |
| lone agents: ADE 8 s / speed ratio / frozen (ETH/UCY) | 1.54 vs 1.83 / 0.65 vs 0.52 (Y+) / 2.6 vs 37 % | 1.51 vs 1.79 / 0.68 vs 0.56 (Y+) / 2.3 vs 23 % |
| ETH/UCY ADE 8 s | **0.742 vs 0.708 (+4.8 %, Y+)** | 0.775 vs 0.741 (+4.6 %, Y+) |
| STEPS ADE 8 s | **0.185 vs 0.124 (+49 %, Y+)**; overlaps 0.43 vs 0.05 % (Y+) | 0.173 vs 0.135 (+28 %, Y+) |
| freezing ETH/UCY / STEPS | 7.4 / 4.0 vs 10.6 / 6.3 (Y−) | 2.0 / 1.8 vs 3.0 / 2.6 (Y−) |
| D1 probe | n.s. | n.s. |

**Verdict:** the adapter closes most of the long-episode stall gap (v2: 20 → 6 pp excess; with rf the stalled share
reaches the recorded 23 %) and fixes lone-agent freezing, without training. But it forces walkers who really pause to
keep walking: STEPS short-horizon ADE +28–49 % and more overlaps. So B2 (a longer-history "time since moved" input) is
**not started**: B1 shows the stall gap is closable at test time; the remaining issue is *when* to resume, which the
adapter's immediate trigger gets wrong. Next step queued instead (cheaper, still no training): the adapter firing only
after the agent has been slow for N consecutive steps (`sp5:` = 2 s, `sp10:` = 4 s), so short pauses stay with the
model and only stalls are cut — on v2 (N = 5) and rf (N = 5, 10), same checks (`enqueue.d/B3_delayed.sh`).

**Recommendation (pending the delayed-adapter results):** for long, open simulations (D5-style episodes, policy
training in crowds), use `rf` + the (delayed) adapter; for forecasting benchmarks and short-horizon ADE, use v2 without
the adapter.

## 10. Delayed adapter (round 5) and the recommended simulator

All 9 requests exit 0, no Traceback / KeyError. Tables: `scorecard/round5.*`, `long/long_round5.*`,
`controlled/probe_round5.*`, `scorecard/final_recommended.*`. `sp<N>:` = the adapter fires only after N consecutive slow
0.4 s steps (5 = 2 s, 10 = 4 s); `sp:` = immediate.

| | ETH/UCY ADE 8 s | STEPS ADE 8 s | STEPS overlap / close (%) | long: stalled (real 23 %) | long: frozen (8.9 %) | long: stall bout (14.4 s) | long: speed (0.249) | lone frozen ETH/UCY / STEPS |
|---|---|---|---|---|---|---|---|---|
| v2 | 0.708 | 0.124 | 0.05 / 0.21 | 43.0 | 14.6 | 79 | 0.176 | 37 / 32 % |
| v2 + `sp` | 0.742 | 0.185 | 0.43 / 1.45 | 29.3 | 9.6 | 78 | 0.213 | 2.6 / 5.8 % |
| v2 + `sp5` | 0.719 | 0.165 | 0.46 / 1.38 | 31.0 | 10.2 | 69 | 0.207 | 2.5 / 6.1 % |
| rf | 0.741 | 0.135 | 0.07 / 0.33 | 35.6 | 10.3 | 22 | 0.261 | 23 / 23 % |
| rf + `sp` | 0.775 | 0.173 | 0.29 / 0.99 | 21.4 | 7.1 | 14.6 | 0.292 | 2.3 / 6.4 % |
| rf + `sp5` | 0.752 | 0.152 | 0.15 / 0.68 | 23.6 | 7.7 | 15.4 | 0.286 | 2.2 / 6.5 % |
| **rf + `sp10`** | **0.743** | **0.142** | 0.13 / 0.52 | **25.6** | **8.1** | **14.5** | 0.281 | **3.4 / 7.4 %** |

Claims (3 seeds): every adapter variant cuts long-episode stalled share and frozen walkers vs no adapter (Y−) and raises
mean speed (Y+). The delay removes most of the short-horizon cost: rf + `sp10` vs rf + `sp`: ETH/UCY ADE −0.032, STEPS
ADE −0.031, STEPS overlaps and close passes, NN W1 (long) all better (Y−), at +4 pp stalled share and +1 pp frozen
(Y+). rf + `sp10` vs rf: ETH/UCY ADE +0.002 (+0.3 %, Y+), STEPS ADE +0.007 (+5 %, Y+), STEPS close passes 0.33 → 0.52 %
(Y+); long stalled −5 to −18 pp, frozen −0.8 to −3.8 pp (Y−); D1 reaction +0.7 to +1.6 pp for veer / fast (Y+). On v2,
`sp5` still costs STEPS ADE +33 % (the delay matters less for v2, whose STEPS agents are far slower).

### Recommendation
* **Forecasting / benchmarks (short horizon, ADE): v2** (`ep_rft_tsg_v2_s*`) = STREAM † + overlap hinge: same ADE,
  half the overlaps, stronger reactions. No adapter.
* **Crowd simulation (long, open episodes; policy training in crowds): `rf` + delayed adapter (`sp10`)**
  (`experiments/stars_ma/runs/mf_rf_last_s*`, `PreferredSpeedExecutor(patience=10)`). Against STREAM †: ETH/UCY ADE
  8 s 0.743 vs 0.708 (+5 %), STEPS 0.142 vs 0.123 (+15 %); in exchange speed ratio 1.05 / 1.10 (vs 0.92 / 0.42),
  freezing 2.3 / 1.9 % (vs 10.1 / 6.3), overlaps 4.9 vs 8.0 %, closed-loop spread / error 0.29 vs 0.11, energy score
  better, and in 4.8-min episodes stalled walkers 25.6 % (real 23, STREAM † 43.9), frozen 8.1 % (real 8.9, 14.7),
  stall bouts 14.5 s (real 14.4, 81.6). Remaining gaps: it walks ~13 % too fast in long episodes (0.281 vs 0.249 m/s),
  NN-distance W1 is worse than STREAM † in long episodes, and lone agents still move at ~0.6 × their recorded speed
  (better than 0.54, still behind SFM / ORCA on lone-agent ADE).
* B2 (longer-history "time since moved" input) is not needed for the stall gap; it remains the principled route to
  fix lone-agent speed without a test-time rule, if wanted.

## 11. Round 6 (B2): longer-history node features (2026-12-11)

`baselines/history.py`: per agent, from up to 20 s of its own prior track — seconds since it last moved (> 0.3 m/s,
clipped 20 s), preferred walking speed (mean of its moving steps), walked yes / no — stored as a new window-cache column
(`WindowStore.hist`), read by the decoder (`decoder_recipe["hist"]`, zero-initialised via `--hist-features`) and
carried forward in RFT rollouts, `sim.Stars` (benchmark windows: initialised from the recorded track before t0) and the
D5 long-episode wrapper. Fine-tunes (6 epochs, last epoch, 3 seeds): `rfh` from rf with rf's losses vs `rfc` (same
without the features), `v2h` from v2 vs `v2c`; each also with the delayed adapter `sp10`. All 48 evaluation logs exit
0, no Traceback. (Queue note: the `sp10` eval requests first had malformed `# needs:` paths — `req()`'s loop variable
`n` overwrote the caller's `n`; fixed with `local n` in `enqueue.sh`; the coordinator had repaired them by hand and they
ran cleanly.) Tables: `scorecard/round6.*`, `long/long_round6.*`, `controlled/probe_round6.*`.

| (features − control) | ETH/UCY ADE 8 s | overlap ETH/UCY | lone speed ratio ETH/UCY / STEPS | lone frozen ETH/UCY | long: NN W1 | long: stalled / frozen / stall bout | D1 |
|---|---|---|---|---|---|---|---|
| rfh − rfc | 0.739 / 0.743 n.s. | 4.2 / 3.8 n.s. | 0.561 / 0.559 n.s.; 0.51 / 0.52 n.s. | 11.2 / 4.7 % (descr.) | 0.405 / 0.428 n.s. | 37.9 / 39.1 n.s.; 11.6 / 12.2 n.s.; **18.5 / 25.9 s (Y−)** | n.s. |
| rfh − rfc, both + sp10 | 0.741 / 0.745 n.s. | n.s. | 0.60 / 0.60 n.s. | 2.3 / 1.8 | 0.457 / 0.478 n.s. | 27.7 / 29.2 n.s.; 8.9 / 9.5; 13.1 / 19.3 s n.s. | n.s. |
| v2h − v2c | 0.706 / 0.707 n.s. | n.s. | **0.48 / 0.51 (Y−, worse)**; n.s. | 45 / 40 % | n.s. | n.s. | n.s. |
| v2h − v2c, both + sp10 | n.s. | n.s. | **0.53 / 0.56 (Y−, worse)**; 0.49 / 0.52 (Y−) | | n.s. | n.s. | n.s. |

Also ETH/UCY freezing: rfh 3.4 vs 2.3 % (Y+, worse), with sp10 2.7 vs 1.8 % (Y+). ADE n.s. everywhere (no cost).

**Verdict: not adopted.** The longer history does not fix either target: lone-agent speed is unchanged with rf and
slightly *worse* with v2 (claim), and long-episode NN W1 is unchanged. Its only effect is shorter long-episode stall
bouts for rf (25.9 → 18.5 s, real 14.4; claim), which the delayed adapter already achieves (13–15 s), and it slightly
raises short-window freezing. **`rf` + `sp10` stays the simulator recommendation; `rfh` should not replace it, and D9
need not redo the THÖR mix.** Reading: the lone-agent slowdown is not a missing-memory problem (the model now knows the
agent's preferred speed and still slows down); it looks like a learnt behaviour of the goal-conditioned decoder when no
neighbours are present (D2: any extra node fixes it), i.e. a data / conditioning issue rather than history length.
Side result: the extra 6 rf epochs alone (`rfc` vs `rf`) lower ETH/UCY overlaps 4.7 → 3.8 % (claim).

## 12. Round 7: the lone-agent slowdown was a batching bug (decoder `always_social`)

**Cause.** `TrajectoryDecoder.decode` ran its social layer *and its LayerNorm* only `if edge_index.numel()`, i.e.
only when the whole batch had at least one edge. Training batches always have edges (an isolated node there goes
through the layer with an empty message and is LayerNorm-ed), so a batch without any edge took a path the decoder
never saw. Every lone-agent test (our `*_lone` sets: one agent per window, 32 windows per batch; D2's lone pedestrians)
ran in edge-less batches. CPU check (rf s1, 32 lone ETH/UCY walkers, prior-mean latent): first-step speed 0.77 m/s
alone, 1.02 with a dummy 5 m away, 1.01 with a dummy 30 m away (no edge to it; its context differs by only 1.7 %),
1.01 alone with the fix. **Fix:** `decoder.always_social = True` (off by default) runs the layer anyway; covered in
`TrajectoryDecoder` (social + refinement rounds) and `DiffusionDecoder` (`hidden`, joint denoiser) — our checkpoints
use the GRU `TrajectoryDecoder` without refinement; `LinearHead`'s neighbour mean already returns zeros consistently.
No training. Run names `fx:<stem>` / `fxsp10:<stem>`. Tables `scorecard/round7.*`, `scorecard/lone_fx.*`; 12 logs exit
0, no Traceback.

| lone sets, 8 s | ETH/UCY ADE | ETH/UCY speed ratio | ETH/UCY goal | STEPS ADE | STEPS speed ratio | STEPS goal |
|---|---|---|---|---|---|---|
| STREAM † off / **fx** | 1.778 / **1.101** (Y−) | 0.54 / **0.88** (Y+) | 9 / **80 %** (Y+) | 1.925 / **1.525** | 0.50 / **0.75** | 6 / **55 %** (Y+) |
| v2 off / **fx** | 1.831 / **1.091** (Y−) | 0.52 / **0.88** (Y+) | 12 / **81 %** | 1.951 / **1.533** | 0.48 / **0.76** | 6 / **56 %** |
| rf off / **fx** | 1.793 / **1.133** (Y−) | 0.56 / **0.91** (Y+) | 12 / **81 %** | 1.965 / **1.572** (Y−) | 0.52 / **0.80** | 7 / **57 %** |
| rf + sp10 off / **fx** | 1.738 / **1.127** (Y−) | 0.61 / **0.91** (Y+) | 13 / **82 %** | 1.935 / **1.568** (Y−) | 0.56 / **0.81** | 8 / **58 %** |
| CV / SFM † / ORCA † | 1.316 / 1.144 / 1.251 | 0.98 / 0.92 / 0.90 | 12 / 87 / 87 % | 2.088 / 1.809 / 2.014 | 0.93 / 0.78 / 0.75 | 6 / 69 / 70 % |

With the fix every STREAM model beats CV, SFM and ORCA on lone-agent ADE (ETH/UCY 1.09–1.13 vs SFM 1.14; STEPS
1.53–1.57 vs SFM 1.81) and walks at 0.88–0.91 (ETH/UCY) / 0.75–0.81 (STEPS) of the recorded speed (SFM 0.92 / 0.78).
Lone freezing falls to 2–11 % (ETH/UCY). **ETH/UCY and STEPS benchmarks are unchanged** (ADE, overlaps, speed, goal
identical to 3 decimals; freezing ±0.03 pp from the rare edge-less batch).

**Recommendation:** turn `always_social` on by default for simulation (it is the function the decoder was trained as;
it changes nothing when a batch has an edge). D2 should set `model.model.decoder.always_social = True` (sim.Stars) /
`decoder.always_social = True` (their crowd model) and re-run its lone slices.

**Corrections to earlier results (lone sets were all edge-less batches):**
* §3 "Lone agents (D2 finding)": STREAM † is *not* slower / worse than the physics baselines alone; that was the bug. The
  "present before RFT" reading and RFT adding lone freezing (12.5 → 31 %) were measured with the bug.
* §4, §6, §8 (`spd*`, `ss`/`cs`), §9 (rf, speed adapter), §10 (delayed adapter), §11 (B2): every *lone-set* column was
  measured with the bug; the conclusions drawn from them (lone slowdown motivating `ss`/`cs`, B2, the "remaining gap:
  lone agents at ~0.6×" in the recommendation) are void. All non-lone results (ETH/UCY, STEPS, long episodes, D1 probe)
  stand: those batches have edges (checked: the `fx` rerun leaves ETH/UCY / STEPS unchanged).
* B2's negative result stands for its other target (long-episode NN W1), but its lone-speed motivation is gone.
* D2: the lone-pedestrian slices (STREAM † 8 s ADE 1.92 vs SFM 1.00; "any extra node fixes it"; PeRoI fine-tune
  worsening lone ADE 2.45 → 3.0) need re-running with the switch.
* Anything else that simulated scenes whose *whole forward batch* had no edge: single-pedestrian scenes run one per
  batch (e.g. single-scene robot / policy rollouts with one pedestrian and the robot not a graph node). Long episodes
  (35 scenes per batch), the D1 probe, the floor-plan probe and the paper benchmarks are unaffected in practice.

## 13. Round 8: preferred-speed adapter variants (test-time only, `always_social` on)

Variants vs the current recommendation `fxsp10` (rf + sp10 + always_social), paired, 3 seeds; all 12 logs exit 0, no
Traceback. `m` = median instead of mean of the agent's walking speeds, `s` = target × 0.9, `c` = no rescaling while a
neighbour is within 1.5 m. Tables `scorecard/round8.*`, `long/long_round8.*`.

| long episodes (real) | stalled (23 %) | frozen (8.9 %) | stall bout (14.4 s) | speed (0.249) | NN W1 | STEPS ADE 8 s | STEPS close < 0.4 m | ETH/UCY ADE 8 s / close |
|---|---|---|---|---|---|---|---|---|
| rf, no adapter | 35.6 | 10.3 | 22.2 | 0.261 | 0.425 | 0.135 | 0.33 % | 0.741 / 15.4 % |
| **fxsp10** | 25.4 | 8.1 | 15.7 | 0.281 | 0.479 | 0.142 | 0.52 % | 0.743 / 15.7 % |
| fxsp10m (median) | 25.8 (n.s.) | 8.2 (n.s.) | 14.5 | 0.281 (n.s.) | 0.478 (n.s.) | 0.141 (Y−) | 0.50 % | 0.743 / 15.7 % |
| fxsp10s (× 0.9) | 25.9 (n.s.) | 8.0 (n.s.) | 14.2 | 0.278 (n.s.) | 0.471 (n.s.) | 0.140 (Y−) | 0.46 % | 0.743 (Y−, −0.0003) / 15.6 % |
| fxsp10c (not near others) | **30.8 (Y+, worse)** | **9.2 (Y+)** | 19.4 | 0.273 (n.s.) | 0.443 (1 of 3 seeds) | **0.138 (Y−)** | **0.33 % (Y−)** | 0.742 / **15.4 % (Y−)** |

Lone sets: unchanged for all three (speed ratio ±0.002).

**Readings.** Median and ×0.9 change almost nothing: the long-episode overspeed is not the adapter's target. rf alone
already walks at 0.261 m/s (+5 %) and the adapter adds about +0.02 m/s by restarting stalled walkers; the walkers it
restarts move at their own (typical) speed. The near-others cap removes most of the adapter's short-horizon cost
(STEPS ADE and close passes back to rf's level, fewer close passes on ETH/UCY, NN W1 slightly better) but gives back a
third of the stall fix (stalled 25 → 31 %, frozen 8.1 → 9.2 %, claim), because many stalls are in standing clusters.

**Recommendation: keep `fxsp10`** (rf + sp10 + always_social) as the simulator default. `fxsp10c` is a reasonable
alternative when close-range realism (overlaps, close passes, NN distances) matters more than the stall share. The
remaining ~10 % long-episode overspeed comes from rf's speed term, not from the adapter; reducing it would need a
lower speed-term weight in training (not done).

## 14. Round 9: non-reactive agents in RFT (yielding to an agent that does not yield)

`--rft-nonreactive 0.25` (off by default): in every training rollout a quarter of the agents with a fully recorded future
replay it instead of the model's step (`closed_loop_rollout(forced=...)`); they are left out of the rollout losses but
count in the overlap hinge. From rf (`rfnr`, rf's losses) and v2 (`v2nr`), 6 epochs, last epoch; matched controls
= the round-6 controls `rfc` / `v2c`. Evaluation with `always_social`. New tests: D1 probe condition `charge`
(controlled agent walks straight at its nearest neighbour at 0.8 m/s) and D9's blind-robot test (`mf_simrobot.py`,
copy of thor_simrobot.py; 0.8 m/s robot ignoring pedestrians, D5 atrium scenes). All 18 logs exit 0. Tables:
`scorecard/round9.*`, `controlled/probe_round9.*`, `long/long_round9.*`, `simrobot/`.

| (non-reactive − control) | D1 reaction stop / veer / fast / charge | D1 lateral dev. | D1 contact | blind robot: episode contact | encounter contact < 0.55 m / < 1 m | yield ratio (median) |
|---|---|---|---|---|---|---|
| rfnr − rfc | +4 to +6 / +3 to +7 / +6 to +10 / +6 (n.s.) pp (Y+ except charge) | +0.05 to +0.09 m (Y+, all four) | n.s. (all four) | 37–40 % vs 39–40 % (n.s.) | 15–17 % vs 16–17 % (n.s.) / n.s. | 0.90–1.04 vs 0.87–0.97 (n.s.) |
| v2nr − v2c | +4 to +9 / +4 to +11 / +9 to +13 / +4 to +10 pp (Y+, all four) | +0.05 to +0.13 m (Y+) | n.s. (veer clearance gain +0.006–0.010 m, Y+) | 37–41 % vs 39–41 % (n.s.) | n.s. | n.s. |

Costs (vs control): ADE n.s. on ETH/UCY and STEPS (rfnr 0.745 vs 0.743, v2nr 0.709 vs 0.707 at 8 s); overlaps n.s.;
rfnr ETH/UCY freezing 4.2 vs 2.3 % (Y+, worse) and speed ratio 1.03 vs 1.05 (Y−); long episodes (with sp10): rfnr mean
speed 0.304 vs 0.283 (more overspeed, n.s.), frozen 8.2 vs 9.5 %, median dwell shorter (claim, toward the recorded
8 s); lone sets n.s.

**Verdict: not adopted.** Training against non-yielding agents makes the crowd *react* more often and swerve more
(D1 probe, every perturbation, claim) at no ADE cost, but the reactions are too small to matter: contact rates in the
probe and against the blind robot are unchanged (blind robot: still ~38 % of episodes end in contact vs 17 % SFM / 4 %
ORCA in D9's run). So D9 need not redo rfmix-ro30 from it. Reading: the learned avoidance amplitude (≈ 0.2–0.4 m lateral
deviation) is what human data contains; avoiding a 0.8 m/s blind robot needs a larger, earlier evasive manoeuvre than
any recorded pedestrian makes. Closing that gap likely needs either training data with non-yielding agents (robot
datasets, e.g. PeRoI / THÖR robot runs, D2 / D9) or a test-time safety layer (the soft ORCA filter, which already
exists in `paper_bench` as `stream_goal`).

## 15. Round 10: optional robot-only ORCA safety layer (simulator option, not part of STREAM)

`mf_long.py` prefix `ra<cm>` (off by default): a model-driven pedestrian whose next 0.4 s position comes within the
trigger distance (centre to centre) of the robot's constant-velocity position is re-planned by ORCA with the robot as
its only neighbour (pedestrian radius 0.15 m, robot time horizon 2 s, 4 sub-steps); pedestrian-pedestrian interaction
untouched; no robot ⇒ no effect. Tested on rf + sp10 + always_social with D9's blind-robot test (0.8 m/s, 70 episodes
per seed), triggers 0.55 m (the soft filter's 0.4 m converted for the 0.3 m robot) and 1.0 m. Logs exit 0.

| blind robot (3 seeds) | episodes ending in contact | encounters < 0.55 m / < 1 m | mean min. distance | yield ratio (median) |
|---|---|---|---|---|
| no layer | 39.0 % | 15.8 / 34.1 % | 1.182 m | 0.98 |
| ra55 | 39.5 % | 16.0 / 34.1 % | 1.178 m | 1.03 |
| ra100 | 39.5 % | 15.9 / 34.2 % | 1.178 m | 1.05 |

No effect (paired per seed: contact differences 0 to +0.6 pp, CIs ±8 pp; robot collisions 24–27 per 70 episodes in
every arm, all with model-driven pedestrians, median age 4.6–4.8 s). Robot-free long episodes with ra100 match fxsp10
(stalled 25.7 vs 25.4 %, speed 0.281 vs 0.281, NN W1 0.481 vs 0.479; all n.s.); the human-only scorecard and the D1 probe
run through `sim.Stars`, which the layer does not touch (unchanged by construction). **Verdict:** a pedestrian-robot ORCA
layer at these trigger distances does not prevent the blind robot's contacts — with a 0.8 m/s robot that does not
yield and ~1 s of warning, the 0.4 s re-planning plus ORCA's speed cap (1.3 × the pedestrian's own speed, ≥ 0.5 m/s)
leave too little room; the collisions happen as the robot runs into pedestrians from its own motion. Not recommended
as a default; no default changed.
