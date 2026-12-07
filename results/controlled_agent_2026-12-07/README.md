# Controlled-agent test and perturbation probe (D1, 2026-12-07)

**Status: complete.** Every planned run finished (7 methods × 8 conditions × all seeds on both window sets: 848 rollout files); conclusions below use only these complete results.

Question: does STREAM respond to an agent whose motion it does not control (a stand-in for a robot)? Low closed-loop ADE
alone does not show this. Human data only: one recorded pedestrian per window is the *controlled agent*, its future is
fixed (replayed or edited), everyone else is simulated in closed loop by the method, and we measure how the others'
errors and trajectories change.

Code: `simplenavsim/scripts/controlled_agent.py` (selection, simulation, metrics, statistics),
`simplenavsim/scripts/controlled_agent_report.py` (tables in `tables/`, figures in `figures/`). Jobs:
`runs/controlled_agent/` (queue of `sim` requests, `node.slurm`, `keeper.sh`). Trajectories
(`{ethucy,steps}/trajectories/<method>__<condition>_r<seed>.npz`, 1.9 GB) are not committed.

## Setup

* **Windows**: the paper benchmark (`paper_bench.window_set`): 549 held-out ETH/UCY windows (zero-shot for STREAM) and
  600 held-out STEPS test windows; 50 simulated steps (20 s) at 0.4 s; same batching (32 windows, sorted by dataset /
  recording / cohort size) and random draws as the benchmark.
* **Controlled agent** (fixed rule, `select`). Eligible: full 8-step history, gap-free recorded future of at least
  20 steps (8 s), mean recorded speed over those 8 s ≥ 0.5 m/s (a walking robot), and at least one *other* agent scored
  at 8 s. Rule `most` (primary): the eligible agent with the most other 8 s-scored agents within 3 m of it at any of the
  20 future steps (recorded positions); ties → lowest cohort index. Rule `rand`: one eligible agent drawn uniformly
  (rng seeded by crc32 of the window id). After its recorded track ends it holds its last position.
  Windows with a controlled agent: ETH/UCY 192 / 549 (mean 7.8 other 8 s-scored agents within 3 m under `most`,
  5.8 under `rand`; the two rules pick the same agent in 31% of windows), STEPS 151 / 600 (4.0 / 3.8; same agent in
  87%: STEPS has few walking candidates, its median recorded speed is 0.05 m/s). Other windows run unchanged and
  contribute nothing to the differences. Selections: `selection_{ethucy,steps}.csv`.
* **Conditions** (per method, same seeds): `free` (nobody replaced: the benchmark rollout), `seen` (controlled agent
  replayed, visible to all others), `blind` (controlled agent replayed but removed from the scene for the model: not a
  graph node / neighbour, also not in the observed history; the others cannot see it). For STREAM the replay enters
  through `Stars._rollout`'s hook after every executed 0.4 s step, so the next re-forecast's history graph contains the
  replayed positions (true closed loop). SFM / ORCA: pinned to the recording (linear between 0.4 s samples) at every
  0.1 s substep, with its recorded velocity (`paper_probe.physics`). SocialVAE (@4, predict 12, execute 4): its rows of
  every executed chunk are overwritten before the chunk becomes history. CV ignores everyone (negative control).
* **Methods**: STREAM † (`stream_goal_nofilter`, `ep_rft_tsg_s{1,2,3}`), STREAM goal-free (`ep_rft_ts_s{1,2,3}`, no
  filter), SFM † and ORCA † (ETH/UCY-calibrated, oracle goal), constant velocity, SocialVAE rolled out (@4; official
  LOSO checkpoints on ETH/UCY, the STEPS-trained one on STEPS) and SocialVAE + closed-loop RFT (`x4_s{1,2,3}`). STREAM:
  3 training × 5 rollout seeds; SocialVAE: 5 rollout seeds (RFT: 3 × 5); SFM / ORCA / CV deterministic.
* **Deterministic GPU kernels**: `torch.use_deterministic_algorithms` (CUBLAS workspace `:4096:8`). Identical inputs
  give bit-identical rollouts (checked: two runs, max difference 0.0 m), so seen / blind / free differences are not
  blurred by run-to-run GPU noise. (The benchmark itself was not deterministic: an identical STREAM re-run differs by
  up to metres in single windows and ~0.007 m in ADE.)
* **Metric**: single-sample ADE (expectation over rollout seeds) of the *other* scored agents (benchmark scoring rule
  `Window.scored`; the controlled agent excluded) at 4.8 / 8 / 12 s (8 s primary), sliced by each agent's *recorded*
  closest approach to the controlled agent over the horizon (`near` < 3 m, `far` ≥ 3 m, bins < 1, 1–2, 2–3, 3–5, 5–10,
  > 10 m). The slicing uses recorded positions only, so it is identical across conditions.
* **Statistics**: 95% CIs from the paired stratified block bootstrap of `paper_bench` (blocks of 50 steps per recording,
  resampled within dataset, 2,000 reps, seed 0); differences use the same draws. Pooled rows average the per-window
  expectations over training seeds. Claim rule: the CI excludes 0 with the same sign in all 3 training seeds (STREAM,
  SocialVAE + RFT); single-model methods: their one CI.

## Sanity check: the `free` condition reproduces the benchmark

`{ethucy,steps}/sanity_free_vs_benchmark.csv`, summary `sanity_summary.csv` (ADE of all scored agents, our `free` run
vs the benchmark trajectory file of the same method / seed: `results/goal_conditioned_2026-12-03`,
`results/socialvae_rft_2026-12-04`).

| Set | Method | rollout files | ADE 8 s (ours) | ADE 8 s (benchmark) | max \|ΔADE 8 s\| | max \|ΔADE 12 s\| | max single-position diff (m) |
|---|---|---|---|---|---|---|---|
| ethucy | CV | 1 | 0.9073 | 0.9073 | 0 | 0 | 0.00 |
| ethucy | ORCA † | 1 | 0.8965 | 0.8965 | 0 | 0 | 0.00 |
| ethucy | SFM † | 1 | 0.9678 | 0.9678 | 0 | 0 | 0.00 |
| ethucy | SocialVAE (@4) | 5 | 1.1336 | 1.1336 | 0 | 0 | 0.00 |
| ethucy | SocialVAE + RFT (@4) | 15 | 0.8823 | 0.8823 | 0 | 0 | 0.00 |
| ethucy | STREAM † | 15 | 0.7075 | 0.7075 | 5.5e-06 | 2.5e-05 | 1.09 |
| ethucy | STREAM goal-free | 15 | 0.8605 | 0.8605 | 8.6e-05 | 4.4e-04 | 7.62 |
| steps | CV | 1 | 0.3854 | 0.3854 | 0 | 0 | 0.00 |
| steps | ORCA † | 1 | 0.2361 | 0.2361 | 0 | 0 | 0.00 |
| steps | SFM † | 1 | 0.2898 | 0.2898 | 0 | 0 | 0.00 |
| steps | SocialVAE (@4) | 5 | 0.3393 | 0.3393 | 0 | 0 | 0.00 |
| steps | SocialVAE + RFT (@4) | 15 | 0.1381 | 0.1381 | 0 | 0 | 0.00 |
| steps | STREAM † | 15 | 0.1230 | 0.1230 | 1.3e-06 | 9.9e-06 | 0.46 |
| steps | STREAM goal-free | 15 | 0.1397 | 0.1397 | 4.7e-06 | 7.4e-05 | 11.03 |

CV / SFM / ORCA / SocialVAE are bit-identical. STREAM matches to < 5e-4 m in ADE; single trajectories differ because the
benchmark ran with non-deterministic CUDA kernels and we run with deterministic ones (the benchmark's own identical
re-run differs by the same order: `results/goal_conditioned_2026-12-03/closed_loop_repro_ethucy.md`). Pooled STREAM †
ETH/UCY ADE 8 s = 0.708 m, as published.

## Experiment A: does replaying (and seeing) the controlled agent change the others' error?

Main table (rule `most`, 8 s): `tables/ade_most_8s.md`; also `ade_most_4.8s.md`, `ade_most_12s.md`, `ade_rand_8s.md`,
`did_*.md` (near − far difference in differences), `near_horizons_*.md`; all numbers in `ade_stats.csv`.
Figure: `figures/ade_vs_distance_most.png` (`_rand`): ADE difference per recorded-closest-approach bin.

*seen − blind* isolates reactivity: the controlled agent's motion is identical (the recording) and only its visibility
to the model differs. *seen − free* is the robot-relevant comparison (replayed agent vs the model's own simulation of it).

Others' ADE at 8 s, agents within 3 m of the controlled agent at some point (`near`), rule `most`, pooled over seeds
[95% CI]; claim = same-sign CI excluding 0 in every training seed:

| Method | ETH/UCY ADE blind | seen − blind | claim | seen − free | claim | STEPS ADE blind | seen − blind | claim | seen − free | claim |
|---|---|---|---|---|---|---|---|---|---|---|
| STREAM † | 0.730 | −0.016 [−0.021, −0.011] | yes | −0.014 [−0.019, −0.010] | yes | 0.150 | −0.012 [−0.021, −0.005] | yes | −0.007 [−0.015, −0.002] | yes |
| STREAM goal-free | 0.873 | −0.025 [−0.034, −0.017] | yes | −0.021 [−0.027, −0.015] | yes | 0.178 | −0.015 [−0.025, −0.006] | yes | −0.007 [−0.012, −0.003] | yes |
| SFM † | 0.985 | **+0.010** [+0.005, +0.015] | yes (+) | −0.002 [−0.007, +0.002] | no | 0.317 | **+0.002** [+0.000, +0.004] | yes (+) | −0.003 [−0.007, −0.000] | yes |
| ORCA † | 0.891 | +0.003 [−0.003, +0.010] | no | +0.004 [−0.003, +0.013] | no | 0.264 | +0.000 [−0.002, +0.003] | no | −0.001 [−0.004, +0.002] | no |
| Constant velocity | 0.916 | 0 | – | 0 | – | 0.407 | 0 | – | 0 | – |
| SocialVAE (@4) | 1.172 | −0.033 [−0.051, −0.014] | yes | −0.010 [−0.015, −0.007] | yes | 0.384 | +0.001 [−0.017, +0.019] | no | +0.001 [−0.007, +0.010] | no |
| SocialVAE + RFT (@4) | 0.902 | −0.019 [−0.028, −0.010] | yes | −0.013 [−0.019, −0.009] | yes | 0.183 | −0.009 [−0.018, −0.002] | yes | −0.006 [−0.010, −0.002] | yes |

Agents never within 3 m (`far`): every learned model's seen − blind is ≤ 0.003 m in magnitude and none passes the claim
rule (STEPS SocialVAE + RFT −0.001, CI excludes 0 in all seeds, negligible). Difference in differences (near − far) for
STREAM † is −0.015 [−0.021, −0.010] (ETH/UCY) and −0.012 [−0.022, −0.005] (STEPS), claim in both; it grows with the
horizon on ETH/UCY (−0.006 / −0.015 / −0.023 m at 4.8 / 8 / 12 s).

By distance (8 s, seen − blind; figure `ade_vs_distance_most`): the whole effect sits in the closest bin. Agents whose
recorded path comes within 1 m of the controlled agent (ETH/UCY 422 agents, STEPS 70):

| Method | ETH/UCY seen − blind | rel. | seen − free | STEPS seen − blind | rel. | seen − free |
|---|---|---|---|---|---|---|
| STREAM † | −0.056 [−0.076, −0.039] (claim) | −7.6% | −0.050 [−0.068, −0.036] (claim) | −0.087 [−0.164, −0.034] (claim) | −18% | −0.058 [−0.127, −0.015] (claim) |
| STREAM goal-free | −0.088 [−0.115, −0.065] (claim) | −9.6% | −0.073 [−0.094, −0.051] (claim) | −0.126 [−0.202, −0.062] (claim) | −20% | −0.059 [−0.099, −0.025] (claim) |
| SFM † | +0.035 [+0.023, +0.049] | +3.6% | −0.003 [−0.017, +0.011] | +0.019 [+0.005, +0.034] | +3.1% | +0.009 [−0.010, +0.031] |
| ORCA † | +0.003 [−0.017, +0.025] | +0.3% | +0.000 [−0.018, +0.021] | +0.007 [+0.001, +0.014] | +1.1% | +0.008 [−0.000, +0.020] |
| Constant velocity | 0 | 0 | 0 | 0 | 0 | 0 |
| SocialVAE (@4) | −0.118 [−0.160, −0.084] | −9.1% | −0.034 [−0.048, −0.023] | −0.043 [−0.150, +0.055] | −4.7% | −0.017 [−0.061, +0.023] |
| SocialVAE + RFT (@4) | −0.070 [−0.098, −0.046] (claim) | −7.5% | −0.045 [−0.063, −0.029] (claim) | −0.069 [−0.140, −0.014] (claim) | −11% | −0.041 [−0.079, −0.011] (claim) |

Random controlled agent (rule `rand`, `tables/ade_rand_8s.md`, `near_horizons_rand.md`): same picture. Near, 8 s,
seen − blind: STREAM † −0.023 [−0.032, −0.015] (ETH/UCY) / −0.012 [−0.023, −0.004] (STEPS), goal-free −0.034 / −0.013,
all claims; SFM † +0.011 (ETH/UCY, claim); SocialVAE −0.044 (ETH/UCY, claim), n.s. on STEPS; SocialVAE + RFT −0.029
(ETH/UCY, claim), −0.005 n.s. on STEPS. Within 1 m: STREAM † −0.071 (−9.1%) ETH/UCY, −0.086 (−16%) STEPS, claim.

## Experiment B: perturbation probe

The controlled agent (rule `most`) is replayed with an edited future (stop / veer 1 m toward its nearest neighbour /
1.5× speed); each other 8 s-scored agent's rollout is compared with its rollout in `seen_most` (same model, same seeds;
with deterministic kernels any difference is caused by the edit). *Exposure* = closest distance between the agent's
unperturbed path and the edited controlled path (where it would pass if it did not react). Metrics over 8 s: reaction
rate (max |Δposition| > 0.2 m), max lateral deviation (perpendicular to its observed heading), mean speed change,
clearance gain (achieved clearance − exposure), contact rate (< 0.4 m to the controlled agent) vs the no-reaction contact
rate, and the distance to the controlled agent at reaction onset. Tables: `tables/probe_exposed.md` (exposure < 1 m),
`probe_1to3.md`, `probe_unexposed.md` (> 5 m, control), `probe_seeds.md` (per training seed); `probe_stats.csv`.
Figures: `figures/probe_lateral.png`, one example per perturbation `figures/probe_example_{ethucy,steps}.png`
(window chosen by a fixed rule: the most agents exposed < 1 m under `stop`, ≤ 10 cohort agents; not by response size).

Exposed agents (< 1 m), ETH/UCY (277–518 agents per row; STEPS has 27–165, see the table):

| Perturbation | Method | reaction (%) | lateral dev. (m) | speed change (m/s) | clearance gain (m) | contact / no-reaction contact (%) | onset distance (m) |
|---|---|---|---|---|---|---|---|
| stop | STREAM † | 49.9 [43.3, 56.6] | 0.22 | −0.03 | +0.02 | 24.3 / 28.6 | 2.6 |
| stop | STREAM goal-free | 66.9 | 0.39 | −0.06 | +0.03 | 23.2 / 26.2 | 2.4 |
| stop | SFM † | 71.9 | 0.40 | −0.00 | +0.05 | 15.2 / 25.7 | 1.6 |
| stop | ORCA † | 42.5 | 0.25 | −0.01 | +0.05 | 1.9 / 27.9 | 1.7 |
| stop | SocialVAE (@4) | 69.0 | 0.34 | −0.04 | −0.00 | 23.8 / 23.6 | 3.0 |
| stop | SocialVAE + RFT | 65.6 | 0.27 | −0.04 | +0.00 | 22.1 / 22.3 | 3.0 |
| veer | STREAM † | 29.3 [25.1, 34.3] | 0.14 | 0.00 | +0.01 | 40.2 / 42.3 | 1.2 |
| veer | SFM † | 69.9 | 0.38 | 0.00 | +0.06 | 32.2 / 42.4 | 1.2 |
| veer | ORCA † | 53.9 | 0.29 | 0.01 | +0.11 | 18.5 / 41.9 | 1.0 |
| veer | SocialVAE + RFT | 34.5 | 0.15 | 0.00 | −0.00 | 44.4 / 44.1 | 2.4 |
| fast | STREAM † | 24.6 [20.5, 29.2] | 0.09 | +0.01 | −0.00 | 22.4 / 22.3 | 2.2 |
| fast | ORCA † | 41.8 | 0.24 | 0.00 | +0.04 | 7.5 / 21.6 | 1.4 |

CV: 0 in every column (control). Unexposed agents (> 5 m): reaction rates 0–2.4% and lateral deviation ≤ 0.02 m for
STREAM (ORCA 6.3% under `stop`), so the exposed responses are caused by the edit, not by noise. For STREAM † the exposed
reaction rate and lateral deviation exceed the unexposed control with non-overlapping CIs in every training seed, for
every perturbation, on both sets (`probe_seeds.md`).

Comparison with recorded humans (`figures/interaction_curve.png`, `interaction_stats.csv`): each other agent's max
lateral deviation from its own constant-velocity path over 8 s, against its closest approach to the controlled agent
(recorded data vs each method's `seen_most` rollout). On STEPS the recorded curve rises sharply below 1 m (0.13 m beyond
2 m, 0.77 m at 0.5–1 m, 1.37 m below 0.5 m); STREAM † has the same shape at about half the amplitude (0.04 → 0.40 →
0.87 m), goal-free and SocialVAE + RFT are flatter, SocialVAE, SFM and ORCA deviate more than humans also far from the controlled agent
(0.18–0.36 m vs 0.13 m recorded). On ETH/UCY the curve is flat for the recorded data itself (~1.0–1.2 m at every distance: the
deviation is dominated by path curvature, not interaction), so it does not discriminate.

## Conclusions (plain language)

1. **STREAM does respond to an agent it does not control.** With the controlled agent's motion fixed to the recording,
   letting STREAM see it lowers the error of the pedestrians that actually pass near it, and only those: −0.056 m
   (−7.6%) for agents that came within 1 m on held-out ETH/UCY and −0.087 m (−18%) on held-out STEPS (STREAM †; goal-free
   −9.6% / −20%), CIs excluding 0 in all 3 training seeds, ~0 for agents never within 3 m. Replacing STREAM's own
   simulation of that pedestrian by the real trajectory (seen − free) gives almost the same gain, so the others react to
   what the controlled agent actually does. This holds for a randomly chosen controlled agent too. In the probe, editing
   the controlled agent's future changes the trajectories of 25–67% of the exposed agents (lateral deviation 0.1–0.4 m,
   slowing for a stopped agent, reaction starting 1.2–2.6 m away) and of ≤ 2.4% of distant agents.
2. **The overall effect is small.** Averaged over all agents within 3 m it is 1–3% of ADE; most others are not
   strongly influenced by one specific neighbour over 8 s, in the data or in the models.
3. **Not unique to STREAM among learned models.** SocialVAE with rollout fine-tuning shows the same signature (−7.5% /
   −11% within 1 m, claim on both sets); plain SocialVAE does on ETH/UCY (larger, −9%) but not on STEPS. So the test
   shows STREAM is *as reactive as* a learned multi-agent forecaster trained on the same kind of data, not more.
4. **Classical models fail this test in a different way.** CV cannot react (exactly 0). Seeing the controlled agent does not improve ORCA's error (ETH/UCY n.s.; STEPS within 1 m
   +1.1%, slightly worse). SFM reacts, but seeing the real pedestrian makes the
   others' error *worse* (+3.6% within 1 m, claim on both sets): its repulsion pushes people away from someone they in
   reality passed closely. In the probe SFM / ORCA react more strongly and avoid contact far better (ORCA contact
   1.9% vs 27.9% without reaction for a stopped agent), whereas STREAM's reactions barely reduce contacts
   (24.3% vs 28.6%; clearance gain 0.01–0.03 m), as do SocialVAE's.
5. For a robot simulator this means: STREAM pedestrians respond to a robot's motion in a data-consistent direction
   (the response improves agreement with real behaviour and matches the recorded deviation-vs-distance shape on STEPS at
   lower amplitude), but they are *under-reactive* to abrupt or adversarial moves: when the controlled agent stops in
   their way or veers toward them, they rarely open up clearance. Collision-related robot metrics in a STREAM crowd will
   therefore be pessimistic for the robot (pedestrians do not get out of its way as much as ORCA agents do), and the
   evidence here does not show that STREAM is more reactive than other learned forecasters.

## Caveats

* Human data only: the controlled agent is a pedestrian, its edits are kinematic (no robot shape / appearance).
  Responses to a real robot may differ (D2, PeRoI, addresses this).
* `blind` removes the agent from the model's whole input (also its observed 3.2 s history), so seen − blind measures the
  total use of that agent, not only the use of its future motion; seen − free (same history, real vs simulated future)
  is the closer analogue of a robot whose plan the model cannot know.
* Recorded closest approach defines the distance slices; agents that came close in the data partly did so *because* of
  how both moved, so the "near" set is selected on the outcome (identical across conditions, so the paired differences
  are unaffected).
* Only 192 / 151 windows have an eligible controlled agent; STEPS `near` has 603 agents (70 within 1 m), hence wide
  STEPS CIs; STEPS `rand` mostly picks the same agent as `most` (87%).
* Probe contact rates use 0.4 m centre distance on point agents; edits (stop at t0, 1 m veer toward the nearest
  neighbour) are deliberately adversarial; the controlled agent's goal input is set to its edited destination.
* After its recorded track ends (beyond ≥ 8 s) the controlled agent stands still; 12 s results include that period.
* SocialVAE @4 only sees the replayed agent at re-plans (every 1.6 s), STREAM every 0.4 s.
* The perturbation probe is not a claim about what a pedestrian would have done (it is a model probe, not ground truth).
