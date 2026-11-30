# Revision eval-only runs (2026-11-30)

Eval-only experiments for the STREAM RSS extended-abstract revision: existing checkpoints, no training. Nothing in
`results/paper_runs_2026-11-27` was modified (its trajectories are read; `ethucy/trajectories/ground_truth_r0.npz` here
is a symlink to it).

## Code (new names / flags only; existing rows unchanged)
- `src/simplenavsim/realism/hybrid.py`: `OrcaExecutor(ttc=...)` + `ttc_hit()` (TTC-gated soft-ORCA trigger). `ttc=None`
  (default, and every existing spec) leaves the filter byte-identical.
- `simplenavsim/scripts/paper_bench.py`: `REVISION` variants (all on the STREAM † checkpoints `ep_rft_tsg_s{1,2,3}`):
  `stream_goal_ttc10_s{k}`, `stream_goal_ttc15_s{k}`, `stream_goal_iid_s{k}`, `stream_goal_orcapub_s{k}`,
  `stream_goal_orcagen_s{k}`; `sim --diag` saves per-agent-step filter modifications (`filter_diag/`); the method regex
  accepts digits; `stats` adds (variant, stream_goal) paired rows when present.
- `simplenavsim/scripts/paper_probe.py`: `sim --models a,b,... --diag`.
- `simplenavsim/scripts/paper_diag.py`: `runtime` stage (experiment 13).
- `simplenavsim/scripts/paper_revision.py`: experiment 11 (`realism`) and all tables (`tables`).
- Queue: `runs/paper_revision/` (copy of the paper-runs worker / node scripts; `runtime.slurm` runs alone on a node).

## Exact definitions
**TTC-gated trigger (exp. 9).** Every 0.4 s step, for agents i, j with current positions p and STREAM's proposed
velocities v = (proposed next position - p) / 0.4 s: r = p_j - p_i, w = v_j - v_i,
t* = max(0, -(r.w)/|w|^2), closest approach d* = |r + w t*|,
TTC = 0 if |r| < 0.4 m, else (-(r.w) - sqrt((r.w)^2 - |w|^2 (|r|^2 - 0.4^2))) / |w|^2 (first time the centre distance
reaches 0.4 m). Agent i is ORCA-corrected if [min_j |proposed_i - proposed_j| < 0.4 m] (current rule) OR
[exists j: d* < 0.4 m AND TTC < T], T in {1.0, 1.5} s. ORCA itself is unchanged (r = 0.15 m, horizon 5 s, neighbour
dist 5 m, 10 neighbours, 4 x 0.1 s substeps).

**Modified agent-steps.** Share of (cohort agent, executed step) pairs, within each window's own simulated steps (<= 50),
whose executed position differs from STREAM's proposed next position by > 1 mm; pooled over the 5 rollout seeds,
mean over training seeds. (The paper diagnostics counted the padded 50 steps of every window; this restricts to real
steps, so values differ slightly from `filter_diagnostics.csv`.) Probe: perturbed rollout, scripted agent excluded.

**i.i.d. latent (exp. 10).** `Stars.intent_correlation = 0`: eps_t = N(0, I) fresh at every 0.4 s re-plan (same
generator / seed sequence as rho = 0.8).

**Generic ORCA (exp. 12).** Filter ORCA = `sim.ORCA_PUBLISHED` (CrowdNav pedestrian settings: neighbour dist 10 m,
10 neighbours, time horizon 5 s, max speed factor 1.3) instead of the ETH/UCY-calibrated ORCA (`calibration.json`
`orca`: neighbour dist 5 m, time horizon 5 s; the calibrated time horizon equals the published one, so the only ORCA
parameter difference is the neighbour distance), with the agent radius either kept at the soft-filter 0.15 m
(`orcapub`) or set to the CrowdNav 0.3 m (`orcagen`). Trigger gap stays 0.4 m.

**Statistics.** ETH/UCY: paired stratified block bootstrap of `paper_bench` (blocks = 50 steps of one recording,
resampled within dataset, 2,000 reps, seed 0); claim rule = CI excludes 0 with the same sign in all 3 training seeds.
Probe: bootstrap over the 100 scenes (2,000 reps) of the per-scene mean over the 3 training seeds (as
`probe_summary.csv`).

## Priorities (coordinator change of plan, 2026-11-30 ~09:50)
Main STREAM = **no soft ORCA filter**. Order run: (1) goal-free STREAM without filter (`stream_nogoal_nofilter`,
ep_rft_ts_s1-3) on ETH/UCY + STEPS; (10) i.i.d.-latent control on the no-filter variants; (11) realism from saved
rollouts incl. no-filter rows; (13) runtime; then, only if compute is free, (9) TTC trigger and (12) generic ORCA
(filter-based, now lower priority).

## Files
- `exp1_nofilter_ethucy.md`, `exp1_nofilter_steps.md`: item 1 (main + realism columns, paired vs filtered and baselines).
- `exp10_iid_nofilter.md`: item 10 (no filter; rho = 0 vs 0.8, both STREAM variants).
- `exp11_realism.md` / `.csv`: item 11.
- `exp13_runtime.md`, `runtime/` (runtime.json/csv, lscpu.txt, nvidia_smi.txt): item 13.
- `exp9a_probe.md`, `exp9b_ttc_ethucy.md`, `exp12_generic_orca.md`: items 9 / 12 (only if present; see status).
- `ethucy/`, `steps/`: trajectories (new runs + symlinks to the 2026-11-27 runs) and `metrics/` (per_window, stats,
  paired, kinematics, diversity; methods already scored in 2026-11-27 are copied via `metrics --reuse`).
- `cpu_check/`: `stream_nogoal_nofilter_s1` r0-r4 simulated on the login-node CPU (not used in any table).

## Commands
    # GPU queue (runs/paper_revision/queue/*.req, workers = runs/paper_revision/node.slurm)
    python simplenavsim/scripts/paper_bench.py sim --set {ethucy,steps} --methods stream_nogoal_nofilter_s{k} --out $R/{set}
    python simplenavsim/scripts/paper_bench.py sim --set ethucy --methods stream_{goal,nogoal}_nofilter_iid_s{k} --out $R/ethucy
    python simplenavsim/scripts/paper_bench.py metrics --set {set} --reuse results/paper_runs_2026-11-27/{set}/metrics --out $R/{set}
    python simplenavsim/scripts/paper_bench.py stats --out $R/{set}
    python simplenavsim/scripts/paper_diag.py runtime --out $R/runtime          # alone on an exclusive GB200 node
    python simplenavsim/scripts/paper_probe.py sim --diag --models stream_goal_s1,...,stream_goal_ttc15_s3 --out $R/probe
    python simplenavsim/scripts/paper_bench.py sim --set ethucy --methods stream_goal_ttc{10,15}_s{k},stream_goal_orca{pub,gen}_s{k} --diag --out $R/ethucy
    # login node (CPU)
    python simplenavsim/scripts/paper_revision.py realism --out $R
    python simplenavsim/scripts/paper_revision.py tables --parts nofilter,realism,iid,runtime[,probe,ttc,orca] --out $R
Seeds: training seeds 1-3; rollout seeds 0-4 (ETH/UCY and STEPS); probe rollout seed 0 (as the paper probe).

## Reproduction checks
- `paper_bench stats` / `paired` recomputed through the new code (`metrics --reuse`) reproduce every existing
  2026-11-27 STEPS row exactly (max |diff| 1.1e-16 over 1,968 stats rows and 2,184 paired rows).
- Exp. 11 reproduces the existing mean speeds and the `diversity.csv` 8 s values exactly. W1 here is the exact W1
  (1 mm CDF bins); Table 3's `kinematics_8s.csv` W1 uses a 512-quantile approximation and differs by <= 0.003 m/s / m.
- The closed loop is chaotic w.r.t. floating point: the same seed on CPU vs GPU gives trajectories differing by a
  median 3.7 cm (max several metres) per window (`cpu_check/`), so every reported row was simulated on GB200 GPUs
  (as the paper runs).

## Notes / caveats
- SocialVAE with AR(1) noise across re-plans: not done. SocialVAE draws its latents inside its recurrent decoder from
  the global torch RNG (one `torch.manual_seed` per re-plan); carrying an AR(1) state across re-plans needs a change
  inside the SocialVAE sampler (> 5 min, not trivial).
- Runtime (c)/(d) are our own batched-torch ORCA (RVO2 port) and SFM implementations used for the ORCA / SFM rows,
  not the C++ RVO2 library; their per-agent cost is dominated by per-step Python/torch overhead at small N.
- Freezing and goal reached are whole-window (<= 20 s) metrics; everything else in the realism columns is the first 8 s.

## Status
All planned runs finished (3 training seeds x 5 rollout seeds; probe 3 x 1, as the paper probe). Items 9 and 12 ran
last, after items 1 / 10 / 11 / 13 were complete (seed-breadth-first order for the remaining requests).
Jobs: 112884 (gpu-dev), 112881, 112882 (gpu) ran the queue; **scancel 112883** (my own runtime-only job, made redundant
when the runtime stage ran alone on 112884; never started).

## Conclusions (evidence only; claim rule = CI excludes 0 with the same sign in all 3 training seeds)
**Item 1, goal-free STREAM without the filter (ETH/UCY, 549 windows).** vs goal-free with filter: ADE 4.8 s / 8 s
lower by 4-8 mm (claim); contact < 0.2 m at 8 s higher by 5.2-7.4 pp (claim; 6.1% vs 0.0%); contact < 0.4 m, goal
reached, freezing: no claim; realism: only diversity changes (0.244 vs 0.286 m, lower, claim). vs baselines: lower ADE
at 8 s and 12 s than CV, SFM / ORCA (CV goal), SocialVAE (claim, all 3 seeds); fewer contacts (< 0.2 and < 0.4 m) than
CV and SocialVAE (claim); more contacts than SFM / ORCA with the CV goal (< 0.2 m claim; ORCA also < 0.4 m); lower
W1 NN distance than every baseline (claim) but higher W1 speed than CV / SFM-CV / ORCA-CV / SocialVAE / ORCA † (claim:
STREAM is slower, mean speed 0.411 vs 0.466 m/s recorded); more stalls than CV and physics baselines (claim), not vs
SocialVAE; more freezing than CV / SFM † / ORCA † (claim). STEPS (600 windows): filter vs no filter differ by <= 1 mm
ADE (ADE 4.8 / 8 s claim, -1 mm) and no contact / goal / freezing claim.
**Item 10, i.i.d. latent (no filter).** rho = 0 vs 0.8: no ADE, contact or goal claim for either variant; diversity at
8 s lower (goal 0.096 vs 0.134 m; goal-free 0.162 vs 0.244 m, claim); mean speed +1-2 mm/s (claim); goal-free freezing
-0.2 to -0.8 pp (claim). With the filter (reference): no claim on any main metric.
**Item 11.** See table: Replay itself stalls 11.4% under the new stall definition; STREAM † 2.1%, goal-free 5.3%,
SocialVAE 10.0%, physics / CV <= 0.7%. STREAM rows have the lowest W1 NN distance (0.028-0.035 m vs >= 0.062 m) and
higher W1 speed (0.041-0.056 m/s) than CV / ORCA-CV / SocialVAE (0.010-0.026 m/s).
**Item 13.** On one GB200 node, at N = 10 / 20 / 50: STREAM no-filter closed-loop step 1071 / 565 / 229 us per agent-step
(forward pass alone 713 / 382 / 153), soft-ORCA step 1438 / 911 / 398, our CPU ORCA 373 / 310 / 196, SFM 136 / 73 / 35
(1 torch thread; 16 threads the same within ~10%). STREAM's cost is ~constant per scene step (~7 ms forward, ~11 ms
step), so per agent-step it falls with N.
**Item 9 (lower priority).** Probe: no collision-rate claim for either T in any script (head-on 38.3% -> 37.0% /
36.7%, CIs include 0); head-on reaction rate +5.3 pp (T = 1.0, CI [1.0, 10.0]) and lateral deviation +0.04-0.05 m
(both T, CI excludes 0). ETH/UCY: no ADE / goal / freezing claim; contact < 0.4 m -0.7 to -0.8 pp for T = 1.0 s
(claim), not for T = 1.5 s; modified agent-steps 10.9% -> 12.2% (T = 1.0) / 13.3% (T = 1.5) (claim). Caveat: in the
probe the scripted agent's *proposed* velocity seen by the trigger is STREAM's forecast for it (the script overrides it
after the filter), and the filter's ORCA radius 0.15 m only keeps centres >= 0.3 m apart, below the 0.4 m collision
threshold; neither was changed (ORCA "unchanged" as specified).
**Item 12 (lower priority).** Published ORCA parameters at r = 0.15 m (only the neighbour distance differs from the
calibrated filter): indistinguishable from the current filter (no claim on any metric). With CrowdNav r = 0.3 m: contact
< 0.4 m 19.8% -> 0.0% (claim), but ADE 4.8 / 8 / 12 s +31-63 mm and goal reached -4.1 to -4.5 pp (claim); modified
agent-steps 10.9% -> 2.5%.
**Noise floor.** An identical re-run of STREAM † (other GPU session) differs from the paper trajectories in ~80% of
windows (median <= 6 mm) but every aggregate metric agrees to 3 decimals and no paired difference is significant.

---

### Experiment 1 (new): STREAM without the soft ORCA filter, ethucy

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.2 [0.3, 2.1] | 15.6 [11.0, 19.9] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| Constant velocity | 0.497 [0.462, 0.534] | 0.907 [0.834, 0.991] | 1.428 [1.303, 1.572] | 2.052 [1.893, 2.235] | 14.6 [11.5, 17.7] | 29.3 [23.7, 34.9] | 45.3 [43.1, 47.8] | 6.5 [5.2, 8.2] |
| SFM, CV goal | 0.614 [0.581, 0.649] | 1.056 [0.985, 1.136] | 1.549 [1.437, 1.685] | 2.209 [2.057, 2.382] | 1.2 [0.7, 1.6] | 14.7 [11.6, 17.5] | 42.2 [40.2, 44.6] | 14.9 [12.9, 16.8] |
| ORCA, CV goal | 0.567 [0.531, 0.604] | 0.993 [0.918, 1.078] | 1.484 [1.361, 1.623] | 2.139 [1.983, 2.317] | 0.0 [0.0, 0.0] | 0.5 [0.1, 0.9] | 44.4 [42.2, 46.8] | 21.6 [18.9, 23.9] |
| SocialVAE rolled out (@4) | 0.639 [0.600, 0.679] | 1.134 [1.051, 1.225] | 1.687 [1.552, 1.841] | 2.500 [2.322, 2.698] | 15.8 [12.9, 18.7] | 31.7 [26.6, 36.7] | 38.4 [36.6, 40.5] | 13.1 [10.9, 15.2] |
| SFM † | 0.574 [0.539, 0.614] | 0.968 [0.896, 1.056] | 1.354 [1.238, 1.504] | 1.739 [1.610, 1.902] | 1.1 [0.5, 1.9] | 14.8 [12.2, 16.9] | 88.5 [86.5, 90.3] | 5.0 [3.8, 6.5] |
| ORCA † | 0.559 [0.517, 0.606] | 0.896 [0.817, 0.989] | 1.235 [1.112, 1.385] | 1.560 [1.427, 1.715] | 0.0 [0.0, 0.0] | 1.2 [0.5, 1.8] | 91.2 [89.5, 92.7] | 5.5 [4.2, 7.0] |
| STREAM goal-free | 0.490 [0.457, 0.524] | 0.868 [0.797, 0.948] | 1.313 [1.197, 1.450] | 1.884 [1.726, 2.058] | 0.0 [0.0, 0.0] | 15.5 [11.2, 20.5] | 45.6 [43.6, 47.9] | 16.9 [14.0, 19.7] |
| STREAM goal-free without soft ORCA | 0.486 [0.453, 0.520] | 0.861 [0.792, 0.939] | 1.305 [1.191, 1.438] | 1.868 [1.713, 2.038] | 6.1 [3.7, 8.9] | 16.5 [11.8, 22.2] | 45.5 [43.4, 47.7] | 17.1 [14.1, 20.0] |
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] |
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_nogoal_nofilter | stream_nogoal | ADE 4.8 s | -0.004 [-0.009, -0.001] | -0.004 [-0.008, -0.001] | -0.004 [-0.009, -0.001] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 8 s | -0.006 [-0.012, -0.001] | -0.006 [-0.011, -0.003] | -0.008 [-0.016, -0.002] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 12 s | -0.005 [-0.015, 0.003] | -0.007 [-0.017, 0.000] | -0.011 [-0.023, -0.002] | no |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.2 m @ 8 s | 5.6 [3.3, 8.7] | 5.2 [3.1, 7.8] | 7.4 [4.7, 10.7] | yes (+) |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.4 m @ 8 s | 1.0 [0.1, 2.0] | 0.8 [-0.0, 1.9] | 1.3 [0.3, 2.3] | no |
| stream_nogoal_nofilter | stream_nogoal | goal reached | -0.2 [-0.4, 0.1] | -0.1 [-0.5, 0.3] | -0.1 [-0.5, 0.3] | no |
| stream_nogoal_nofilter | stream_nogoal | freezing | 0.4 [0.1, 0.8] | -0.1 [-0.7, 0.4] | 0.2 [-0.3, 0.7] | no |
| stream_nogoal_nofilter | cv | ADE 4.8 s | -0.011 [-0.024, 0.002] | -0.012 [-0.024, 0.001] | -0.009 [-0.022, 0.004] | no |
| stream_nogoal_nofilter | cv | ADE 8 s | -0.050 [-0.071, -0.026] | -0.051 [-0.070, -0.028] | -0.039 [-0.059, -0.016] | yes (-) |
| stream_nogoal_nofilter | cv | ADE 12 s | -0.133 [-0.180, -0.083] | -0.130 [-0.177, -0.079] | -0.104 [-0.144, -0.055] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.2 m @ 8 s | -9.0 [-10.9, -6.7] | -9.4 [-11.1, -7.4] | -7.3 [-9.0, -5.4] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.4 m @ 8 s | -14.4 [-16.8, -11.4] | -13.9 [-16.5, -10.9] | -10.0 [-12.4, -7.0] | yes (-) |
| stream_nogoal_nofilter | cv | goal reached | -0.5 [-2.3, 1.3] | 0.3 [-1.1, 1.9] | 0.5 [-0.8, 2.0] | no |
| stream_nogoal_nofilter | cv | freezing | 14.2 [11.0, 17.1] | 9.8 [7.5, 12.1] | 7.8 [6.1, 9.3] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 4.8 s | -0.128 [-0.141, -0.115] | -0.129 [-0.142, -0.116] | -0.127 [-0.139, -0.114] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 8 s | -0.199 [-0.218, -0.175] | -0.199 [-0.218, -0.176] | -0.188 [-0.207, -0.165] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 12 s | -0.255 [-0.290, -0.218] | -0.252 [-0.286, -0.213] | -0.226 [-0.258, -0.189] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.2 m @ 8 s | 4.4 [2.0, 7.6] | 4.0 [1.9, 6.7] | 6.2 [3.5, 9.5] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.4 m @ 8 s | 0.2 [-2.7, 3.8] | 0.7 [-2.5, 4.6] | 4.6 [1.2, 8.6] | no |
| stream_nogoal_nofilter | sfm_cvgoal | goal reached | 2.6 [0.9, 4.2] | 3.5 [2.0, 4.9] | 3.7 [2.4, 5.0] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | freezing | 5.8 [3.3, 8.2] | 1.5 [-0.3, 3.2] | -0.6 [-1.9, 0.7] | no |
| stream_nogoal_nofilter | orca_cvgoal | ADE 4.8 s | -0.081 [-0.092, -0.071] | -0.082 [-0.094, -0.071] | -0.080 [-0.091, -0.069] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 8 s | -0.136 [-0.156, -0.114] | -0.137 [-0.158, -0.114] | -0.125 [-0.146, -0.103] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 12 s | -0.190 [-0.230, -0.147] | -0.187 [-0.226, -0.142] | -0.161 [-0.198, -0.118] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.2 m @ 8 s | 5.6 [3.3, 8.7] | 5.2 [3.1, 7.8] | 7.4 [4.7, 10.7] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.4 m @ 8 s | 14.4 [10.1, 19.6] | 14.9 [10.7, 20.1] | 18.8 [13.6, 24.5] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | goal reached | 0.4 [-1.3, 2.2] | 1.3 [-0.1, 2.8] | 1.5 [0.2, 2.9] | no |
| stream_nogoal_nofilter | orca_cvgoal | freezing | -0.9 [-3.2, 1.2] | -5.2 [-7.5, -3.0] | -7.3 [-9.5, -5.1] | no |
| stream_nogoal_nofilter | socialvae | ADE 4.8 s | -0.153 [-0.168, -0.137] | -0.154 [-0.169, -0.138] | -0.151 [-0.168, -0.135] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 8 s | -0.276 [-0.309, -0.245] | -0.277 [-0.308, -0.245] | -0.266 [-0.297, -0.234] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 12 s | -0.393 [-0.451, -0.334] | -0.390 [-0.446, -0.329] | -0.364 [-0.417, -0.307] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.2 m @ 8 s | -10.2 [-11.8, -8.4] | -10.6 [-12.1, -8.7] | -8.4 [-10.0, -6.9] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.4 m @ 8 s | -16.8 [-19.0, -14.3] | -16.3 [-18.5, -13.8] | -12.4 [-14.5, -10.0] | yes (-) |
| stream_nogoal_nofilter | socialvae | goal reached | 6.4 [4.9, 8.0] | 7.3 [6.0, 8.7] | 7.5 [6.3, 8.7] | yes (+) |
| stream_nogoal_nofilter | socialvae | freezing | 7.6 [5.4, 9.7] | 3.2 [0.8, 5.3] | 1.2 [-1.3, 3.2] | no |
| stream_nogoal_nofilter | sfm | ADE 4.8 s | -0.089 [-0.115, -0.063] | -0.089 [-0.116, -0.064] | -0.087 [-0.113, -0.062] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 8 s | -0.111 [-0.159, -0.066] | -0.111 [-0.160, -0.064] | -0.100 [-0.149, -0.055] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 12 s | -0.060 [-0.147, 0.023] | -0.057 [-0.145, 0.028] | -0.031 [-0.117, 0.053] | no |
| stream_nogoal_nofilter | sfm | contact < 0.2 m @ 8 s | 4.5 [2.2, 7.7] | 4.1 [2.0, 6.8] | 6.3 [3.6, 9.5] | yes (+) |
| stream_nogoal_nofilter | sfm | contact < 0.4 m @ 8 s | 0.2 [-3.2, 4.2] | 0.6 [-3.1, 4.8] | 4.5 [0.4, 9.2] | no |
| stream_nogoal_nofilter | sfm | goal reached | -43.7 [-45.9, -41.3] | -42.8 [-44.9, -40.7] | -42.6 [-44.8, -40.5] | yes (-) |
| stream_nogoal_nofilter | sfm | freezing | 15.7 [12.5, 18.6] | 11.4 [9.0, 13.6] | 9.3 [7.6, 10.9] | yes (+) |
| stream_nogoal_nofilter | orca | ADE 4.8 s | -0.074 [-0.096, -0.054] | -0.075 [-0.097, -0.055] | -0.072 [-0.095, -0.052] | yes (-) |
| stream_nogoal_nofilter | orca | ADE 8 s | -0.039 [-0.076, -0.004] | -0.040 [-0.076, -0.004] | -0.029 [-0.065, 0.007] | no |
| stream_nogoal_nofilter | orca | ADE 12 s | 0.059 [-0.015, 0.131] | 0.062 [-0.009, 0.134] | 0.088 [0.020, 0.154] | no |
| stream_nogoal_nofilter | orca | contact < 0.2 m @ 8 s | 5.6 [3.3, 8.7] | 5.2 [3.1, 7.8] | 7.4 [4.7, 10.7] | yes (+) |
| stream_nogoal_nofilter | orca | contact < 0.4 m @ 8 s | 13.7 [9.4, 19.1] | 14.2 [10.0, 19.6] | 18.1 [13.1, 24.0] | yes (+) |
| stream_nogoal_nofilter | orca | goal reached | -46.4 [-48.5, -43.9] | -45.5 [-47.7, -43.1] | -45.3 [-47.4, -43.1] | yes (-) |
| stream_nogoal_nofilter | orca | freezing | 15.2 [12.0, 18.1] | 10.9 [8.6, 13.1] | 8.8 [7.1, 10.5] | yes (+) |
| stream_goal_nofilter | cv | ADE 4.8 s | -0.085 [-0.103, -0.070] | -0.078 [-0.096, -0.063] | -0.085 [-0.102, -0.070] | yes (-) |
| stream_goal_nofilter | cv | ADE 8 s | -0.206 [-0.238, -0.177] | -0.196 [-0.229, -0.164] | -0.197 [-0.229, -0.167] | yes (-) |
| stream_goal_nofilter | cv | ADE 12 s | -0.407 [-0.464, -0.350] | -0.390 [-0.449, -0.333] | -0.393 [-0.453, -0.334] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.2 m @ 8 s | -6.1 [-7.8, -4.3] | -6.6 [-8.4, -4.6] | -7.4 [-9.3, -5.3] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.4 m @ 8 s | -8.9 [-11.3, -6.2] | -8.4 [-10.8, -5.8] | -9.8 [-12.0, -7.1] | yes (-) |
| stream_goal_nofilter | cv | goal reached | 41.8 [38.7, 44.5] | 39.9 [37.0, 42.7] | 37.6 [34.7, 40.4] | yes (+) |
| stream_goal_nofilter | cv | freezing | 1.7 [0.5, 2.9] | 2.6 [1.5, 3.8] | 6.3 [4.8, 7.8] | yes (+) |
| stream_goal_nofilter | sfm | ADE 4.8 s | -0.163 [-0.185, -0.142] | -0.155 [-0.178, -0.134] | -0.162 [-0.184, -0.142] | yes (-) |
| stream_goal_nofilter | sfm | ADE 8 s | -0.267 [-0.307, -0.228] | -0.256 [-0.299, -0.216] | -0.258 [-0.297, -0.220] | yes (-) |
| stream_goal_nofilter | sfm | ADE 12 s | -0.333 [-0.392, -0.280] | -0.317 [-0.382, -0.258] | -0.319 [-0.380, -0.263] | yes (-) |
| stream_goal_nofilter | sfm | contact < 0.2 m @ 8 s | 7.5 [4.9, 10.4] | 6.9 [4.5, 9.8] | 6.2 [3.5, 9.2] | yes (+) |
| stream_goal_nofilter | sfm | contact < 0.4 m @ 8 s | 5.6 [1.2, 9.7] | 6.1 [2.1, 9.8] | 4.7 [0.7, 8.7] | yes (+) |
| stream_goal_nofilter | sfm | goal reached | -1.4 [-2.9, 0.2] | -3.3 [-4.8, -1.5] | -5.6 [-6.9, -4.0] | no |
| stream_goal_nofilter | sfm | freezing | 3.3 [2.1, 4.6] | 4.2 [3.1, 5.5] | 7.9 [6.4, 9.5] | yes (+) |
| stream_goal_nofilter | orca | ADE 4.8 s | -0.148 [-0.169, -0.129] | -0.141 [-0.161, -0.121] | -0.148 [-0.167, -0.129] | yes (-) |
| stream_goal_nofilter | orca | ADE 8 s | -0.195 [-0.229, -0.165] | -0.185 [-0.217, -0.156] | -0.186 [-0.216, -0.159] | yes (-) |
| stream_goal_nofilter | orca | ADE 12 s | -0.214 [-0.261, -0.170] | -0.198 [-0.248, -0.156] | -0.201 [-0.246, -0.157] | yes (-) |
| stream_goal_nofilter | orca | contact < 0.2 m @ 8 s | 8.6 [6.1, 11.3] | 8.0 [5.6, 10.9] | 7.3 [4.6, 10.2] | yes (+) |
| stream_goal_nofilter | orca | contact < 0.4 m @ 8 s | 19.2 [14.7, 24.1] | 19.7 [15.3, 24.4] | 18.3 [14.1, 23.2] | yes (+) |
| stream_goal_nofilter | orca | goal reached | -4.1 [-5.3, -2.9] | -6.0 [-7.3, -4.5] | -8.2 [-9.6, -6.9] | yes (-) |
| stream_goal_nofilter | orca | freezing | 2.8 [1.6, 4.0] | 3.7 [2.5, 4.9] | 7.4 [5.8, 8.9] | yes (+) |
| stream_goal_nofilter | socialvae | ADE 4.8 s | -0.227 [-0.245, -0.210] | -0.220 [-0.238, -0.203] | -0.227 [-0.244, -0.209] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 8 s | -0.433 [-0.470, -0.394] | -0.422 [-0.460, -0.383] | -0.423 [-0.461, -0.385] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 12 s | -0.666 [-0.740, -0.597] | -0.650 [-0.724, -0.583] | -0.653 [-0.727, -0.584] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.2 m @ 8 s | -7.3 [-8.4, -6.0] | -7.8 [-9.0, -6.4] | -8.6 [-9.9, -7.1] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.4 m @ 8 s | -11.3 [-13.4, -9.3] | -10.8 [-13.0, -8.5] | -12.2 [-14.6, -9.8] | yes (-) |
| stream_goal_nofilter | socialvae | goal reached | 48.7 [45.7, 51.3] | 46.8 [44.1, 49.3] | 44.6 [41.9, 47.0] | yes (+) |
| stream_goal_nofilter | socialvae | freezing | -4.9 [-7.8, -2.3] | -4.0 [-6.7, -1.4] | -0.3 [-3.1, 1.9] | no |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| Real (replay) | 0.466 [0.426, 0.512] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 11.4 [8.7, 14.4] | - |
| Constant velocity | 0.481 [0.443, 0.525] | 0.015 [0.007, 0.030] | 0.146 [0.124, 0.173] | 0.0 [0.0, 0.0] | - |
| SFM, CV goal | 0.470 [0.435, 0.511] | 0.025 [0.020, 0.036] | 0.287 [0.261, 0.317] | 0.4 [0.1, 0.8] | - |
| ORCA, CV goal | 0.468 [0.431, 0.510] | 0.010 [0.009, 0.025] | 0.144 [0.120, 0.173] | 0.2 [0.0, 0.5] | - |
| SocialVAE rolled out (@4) | 0.441 [0.408, 0.480] | 0.026 [0.013, 0.045] | 0.163 [0.137, 0.192] | 10.0 [8.2, 11.6] | 2.951 [2.857, 3.057] |
| SFM † | 0.448 [0.413, 0.488] | 0.049 [0.039, 0.060] | 0.238 [0.218, 0.266] | 0.3 [0.0, 0.7] | - |
| ORCA † | 0.437 [0.400, 0.478] | 0.031 [0.020, 0.045] | 0.062 [0.043, 0.089] | 0.7 [0.3, 1.2] | - |
| STREAM goal-free | 0.410 [0.370, 0.457] | 0.056 [0.041, 0.072] | 0.028 [0.018, 0.044] | 5.3 [3.6, 7.0] | 0.286 [0.271, 0.301] |
| STREAM goal-free without soft ORCA | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 0.244 [0.234, 0.254] |
| STREAM-goal † | 0.427 [0.388, 0.471] | 0.043 [0.032, 0.055] | 0.029 [0.023, 0.042] | 2.1 [1.4, 2.9] | 0.186 [0.175, 0.196] |
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_nogoal_nofilter | stream_nogoal | mean_speed | 0.001 [-0.001, 0.003] | 0.002 [0.000, 0.004] | 0.001 [-0.001, 0.003] | no |
| stream_nogoal_nofilter | stream_nogoal | w1_speed | -0.001 [-0.003, 0.001] | -0.002 [-0.004, -0.000] | -0.001 [-0.003, 0.001] | no |
| stream_nogoal_nofilter | stream_nogoal | w1_nn | 0.004 [-0.000, 0.007] | 0.002 [-0.003, 0.005] | 0.002 [-0.002, 0.008] | no |
| stream_nogoal_nofilter | stream_nogoal | stall_pct | 0.2 [-0.5, 1.0] | -0.2 [-0.7, 0.4] | -0.1 [-0.6, 0.3] | no |
| stream_nogoal_nofilter | stream_nogoal | diversity_8s | -0.040 [-0.049, -0.030] | -0.039 [-0.049, -0.028] | -0.049 [-0.061, -0.038] | yes (-) |
| stream_nogoal_nofilter | cv | mean_speed | -0.081 [-0.090, -0.071] | -0.071 [-0.079, -0.062] | -0.057 [-0.063, -0.050] | yes (-) |
| stream_nogoal_nofilter | cv | w1_speed | 0.051 [0.022, 0.075] | 0.041 [0.012, 0.064] | 0.027 [0.001, 0.050] | yes (+) |
| stream_nogoal_nofilter | cv | w1_nn | -0.112 [-0.134, -0.089] | -0.120 [-0.141, -0.097] | -0.115 [-0.137, -0.091] | yes (-) |
| stream_nogoal_nofilter | cv | stall_pct | 8.2 [5.2, 11.2] | 4.6 [3.0, 6.3] | 3.0 [1.7, 4.4] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | mean_speed | -0.070 [-0.079, -0.059] | -0.060 [-0.068, -0.051] | -0.046 [-0.053, -0.038] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | w1_speed | 0.041 [0.024, 0.052] | 0.031 [0.015, 0.041] | 0.017 [0.004, 0.026] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | w1_nn | -0.253 [-0.280, -0.226] | -0.261 [-0.287, -0.234] | -0.256 [-0.284, -0.228] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | stall_pct | 7.8 [5.0, 10.7] | 4.2 [2.7, 5.8] | 2.6 [1.4, 4.0] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | mean_speed | -0.068 [-0.078, -0.057] | -0.059 [-0.067, -0.049] | -0.044 [-0.051, -0.037] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | w1_speed | 0.056 [0.027, 0.068] | 0.046 [0.017, 0.057] | 0.032 [0.005, 0.041] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | w1_nn | -0.110 [-0.136, -0.084] | -0.118 [-0.142, -0.092] | -0.113 [-0.139, -0.085] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | stall_pct | 8.0 [4.9, 10.9] | 4.4 [2.7, 6.1] | 2.8 [1.5, 4.2] | yes (+) |
| stream_nogoal_nofilter | socialvae | mean_speed | -0.041 [-0.053, -0.027] | -0.031 [-0.043, -0.019] | -0.017 [-0.027, -0.004] | yes (-) |
| stream_nogoal_nofilter | socialvae | w1_speed | 0.040 [0.026, 0.051] | 0.030 [0.017, 0.040] | 0.016 [0.004, 0.026] | yes (+) |
| stream_nogoal_nofilter | socialvae | w1_nn | -0.129 [-0.154, -0.103] | -0.137 [-0.160, -0.110] | -0.131 [-0.157, -0.105] | yes (-) |
| stream_nogoal_nofilter | socialvae | stall_pct | -1.8 [-4.1, 0.6] | -5.4 [-6.9, -3.8] | -7.0 [-8.5, -5.3] | no |
| stream_nogoal_nofilter | socialvae | diversity_8s | -2.702 [-2.806, -2.612] | -2.718 [-2.826, -2.624] | -2.701 [-2.804, -2.609] | yes (-) |
| stream_nogoal_nofilter | sfm | mean_speed | -0.048 [-0.057, -0.037] | -0.038 [-0.046, -0.029] | -0.024 [-0.031, -0.015] | yes (-) |
| stream_nogoal_nofilter | sfm | w1_speed | 0.018 [0.005, 0.029] | 0.008 [-0.005, 0.018] | -0.006 [-0.016, 0.003] | no |
| stream_nogoal_nofilter | sfm | w1_nn | -0.204 [-0.232, -0.178] | -0.213 [-0.239, -0.187] | -0.207 [-0.234, -0.181] | yes (-) |
| stream_nogoal_nofilter | sfm | stall_pct | 7.9 [5.0, 10.8] | 4.3 [2.8, 5.9] | 2.7 [1.5, 4.1] | yes (+) |
| stream_nogoal_nofilter | orca | mean_speed | -0.037 [-0.047, -0.025] | -0.027 [-0.036, -0.016] | -0.013 [-0.021, -0.003] | yes (-) |
| stream_nogoal_nofilter | orca | w1_speed | 0.035 [0.023, 0.045] | 0.025 [0.013, 0.034] | 0.011 [0.002, 0.019] | yes (+) |
| stream_nogoal_nofilter | orca | w1_nn | -0.028 [-0.053, -0.005] | -0.036 [-0.060, -0.012] | -0.031 [-0.056, -0.007] | yes (-) |
| stream_nogoal_nofilter | orca | stall_pct | 7.5 [4.5, 10.5] | 3.9 [2.2, 5.6] | 2.3 [1.0, 3.7] | yes (+) |
| stream_goal_nofilter | stream_goal | mean_speed | 0.001 [-0.001, 0.003] | 0.002 [-0.000, 0.006] | -0.001 [-0.003, 0.001] | no |
| stream_goal_nofilter | stream_goal | w1_speed | -0.003 [-0.005, -0.000] | -0.002 [-0.004, -0.001] | 0.001 [-0.002, 0.003] | no |
| stream_goal_nofilter | stream_goal | w1_nn | 0.006 [0.003, 0.009] | 0.007 [0.003, 0.010] | 0.005 [0.002, 0.008] | yes (+) |
| stream_goal_nofilter | stream_goal | stall_pct | -0.4 [-0.7, -0.2] | 0.0 [-0.3, 0.3] | -0.0 [-0.3, 0.2] | no |
| stream_goal_nofilter | stream_goal | diversity_8s | -0.053 [-0.062, -0.044] | -0.049 [-0.056, -0.041] | -0.053 [-0.061, -0.045] | yes (-) |
| stream_goal_nofilter | cv | mean_speed | -0.050 [-0.059, -0.041] | -0.051 [-0.060, -0.042] | -0.058 [-0.067, -0.050] | yes (-) |
| stream_goal_nofilter | cv | w1_speed | 0.023 [0.001, 0.041] | 0.025 [0.002, 0.044] | 0.031 [0.006, 0.052] | yes (+) |
| stream_goal_nofilter | cv | w1_nn | -0.114 [-0.137, -0.090] | -0.111 [-0.135, -0.088] | -0.108 [-0.131, -0.087] | yes (-) |
| stream_goal_nofilter | cv | stall_pct | 1.6 [0.9, 2.5] | 1.7 [0.9, 2.7] | 2.6 [1.8, 3.6] | yes (+) |
| stream_goal_nofilter | sfm | mean_speed | -0.017 [-0.025, -0.008] | -0.018 [-0.026, -0.009] | -0.025 [-0.032, -0.019] | yes (-) |
| stream_goal_nofilter | sfm | w1_speed | -0.011 [-0.016, -0.004] | -0.008 [-0.014, -0.002] | -0.002 [-0.011, 0.006] | no |
| stream_goal_nofilter | sfm | w1_nn | -0.206 [-0.230, -0.182] | -0.203 [-0.228, -0.181] | -0.200 [-0.225, -0.179] | yes (-) |
| stream_goal_nofilter | sfm | stall_pct | 1.3 [0.7, 2.0] | 1.4 [0.7, 2.2] | 2.3 [1.5, 3.3] | yes (+) |
| stream_goal_nofilter | orca | mean_speed | -0.005 [-0.013, 0.002] | -0.007 [-0.014, 0.001] | -0.014 [-0.020, -0.008] | no |
| stream_goal_nofilter | orca | w1_speed | 0.007 [0.001, 0.012] | 0.009 [0.003, 0.014] | 0.015 [0.008, 0.021] | yes (+) |
| stream_goal_nofilter | orca | w1_nn | -0.030 [-0.050, -0.009] | -0.027 [-0.048, -0.008] | -0.024 [-0.045, -0.006] | yes (-) |
| stream_goal_nofilter | orca | stall_pct | 0.9 [0.2, 1.7] | 1.0 [0.1, 2.0] | 1.9 [1.0, 3.0] | yes (+) |
| stream_goal_nofilter | socialvae | mean_speed | -0.010 [-0.022, 0.004] | -0.011 [-0.023, 0.002] | -0.018 [-0.029, -0.007] | no |
| stream_goal_nofilter | socialvae | w1_speed | 0.012 [0.000, 0.022] | 0.014 [0.003, 0.023] | 0.020 [0.009, 0.029] | yes (+) |
| stream_goal_nofilter | socialvae | w1_nn | -0.130 [-0.156, -0.103] | -0.127 [-0.154, -0.101] | -0.125 [-0.150, -0.100] | yes (-) |
| stream_goal_nofilter | socialvae | stall_pct | -8.4 [-9.9, -6.8] | -8.3 [-9.7, -6.7] | -7.4 [-9.1, -5.4] | yes (-) |
| stream_goal_nofilter | socialvae | diversity_8s | -2.820 [-2.926, -2.727] | -2.818 [-2.919, -2.727] | -2.812 [-2.916, -2.719] | yes (-) |

---

### Experiment 1 (new): STREAM without the soft ORCA filter, steps

600 steps windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| Constant velocity | 0.253 [0.241, 0.264] | 0.385 [0.367, 0.405] | 0.540 [0.511, 0.571] | 0.760 [0.722, 0.801] | 2.9 [2.3, 3.6] | 6.2 [5.4, 7.1] | 49.0 [45.2, 52.8] | 3.1 [2.6, 3.5] |
| SFM, CV goal | 0.261 [0.250, 0.273] | 0.365 [0.347, 0.384] | 0.465 [0.438, 0.492] | 0.651 [0.614, 0.690] | 0.1 [0.0, 0.2] | 0.9 [0.6, 1.4] | 49.4 [45.5, 53.4] | 5.3 [4.7, 6.0] |
| ORCA, CV goal | 0.217 [0.205, 0.228] | 0.309 [0.292, 0.328] | 0.399 [0.373, 0.427] | 0.578 [0.542, 0.617] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 48.3 [44.4, 52.4] | 6.1 [5.4, 6.9] |
| SocialVAE rolled out (@4) | 0.206 [0.195, 0.219] | 0.339 [0.320, 0.359] | 0.536 [0.506, 0.566] | 0.742 [0.700, 0.785] | 2.4 [2.1, 2.7] | 5.9 [5.4, 6.4] | 47.1 [43.3, 51.3] | 4.2 [3.7, 4.8] |
| SFM † | 0.219 [0.209, 0.231] | 0.290 [0.275, 0.306] | 0.349 [0.330, 0.371] | 0.468 [0.443, 0.497] | 0.0 [0.0, 0.1] | 1.0 [0.6, 1.4] | 86.3 [83.8, 88.7] | 2.4 [2.0, 2.9] |
| ORCA † | 0.177 [0.166, 0.190] | 0.236 [0.221, 0.254] | 0.289 [0.270, 0.312] | 0.395 [0.368, 0.426] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 88.1 [85.6, 90.5] | 2.3 [1.8, 2.7] |
| STREAM goal-free | 0.106 [0.099, 0.114] | 0.140 [0.128, 0.153] | 0.170 [0.153, 0.188] | 0.262 [0.236, 0.290] | 0.0 [0.0, 0.0] | 0.2 [0.1, 0.4] | 51.0 [47.0, 55.1] | 6.9 [6.1, 7.7] |
| STREAM goal-free without soft ORCA | 0.106 [0.098, 0.114] | 0.140 [0.127, 0.153] | 0.169 [0.152, 0.187] | 0.261 [0.235, 0.289] | 0.0 [0.0, 0.1] | 0.2 [0.1, 0.4] | 51.0 [47.1, 54.9] | 6.9 [6.1, 7.7] |
| STREAM-goal † | 0.097 [0.090, 0.105] | 0.124 [0.113, 0.135] | 0.144 [0.131, 0.158] | 0.213 [0.191, 0.235] | 0.0 [0.0, 0.0] | 0.3 [0.1, 0.5] | 73.6 [70.4, 76.9] | 6.3 [5.6, 7.1] |
| STREAM-goal † without soft ORCA | 0.097 [0.090, 0.104] | 0.123 [0.113, 0.134] | 0.143 [0.130, 0.158] | 0.212 [0.190, 0.234] | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 73.7 [70.5, 77.1] | 6.3 [5.6, 7.1] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_nogoal_nofilter | stream_nogoal | ADE 4.8 s | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 8 s | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 12 s | -0.001 [-0.001, 0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.002, -0.000] | no |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | no |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.4 m @ 8 s | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_nogoal_nofilter | stream_nogoal | goal reached | -0.0 [-0.2, 0.2] | -0.1 [-0.4, 0.1] | 0.0 [-0.3, 0.3] | no |
| stream_nogoal_nofilter | stream_nogoal | freezing | -0.0 [-0.0, 0.0] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.1] | no |
| stream_nogoal_nofilter | cv | ADE 4.8 s | -0.148 [-0.156, -0.142] | -0.147 [-0.154, -0.140] | -0.146 [-0.153, -0.139] | yes (-) |
| stream_nogoal_nofilter | cv | ADE 8 s | -0.248 [-0.261, -0.235] | -0.245 [-0.257, -0.233] | -0.244 [-0.257, -0.232] | yes (-) |
| stream_nogoal_nofilter | cv | ADE 12 s | -0.375 [-0.395, -0.355] | -0.368 [-0.388, -0.350] | -0.371 [-0.390, -0.352] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.2 m @ 8 s | -2.9 [-3.5, -2.2] | -2.9 [-3.5, -2.3] | -2.9 [-3.5, -2.2] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.4 m @ 8 s | -6.0 [-6.8, -5.1] | -6.0 [-6.9, -5.2] | -6.0 [-6.8, -5.1] | yes (-) |
| stream_nogoal_nofilter | cv | goal reached | 1.5 [-0.5, 3.5] | 2.3 [0.4, 4.4] | 2.0 [-0.0, 4.0] | no |
| stream_nogoal_nofilter | cv | freezing | 4.1 [3.6, 4.7] | 3.5 [3.0, 4.1] | 3.8 [3.2, 4.3] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 4.8 s | -0.157 [-0.166, -0.149] | -0.156 [-0.164, -0.147] | -0.155 [-0.163, -0.147] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 8 s | -0.227 [-0.239, -0.216] | -0.225 [-0.236, -0.213] | -0.224 [-0.235, -0.213] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 12 s | -0.299 [-0.317, -0.283] | -0.293 [-0.309, -0.278] | -0.295 [-0.311, -0.280] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.2 m @ 8 s | -0.1 [-0.2, 0.1] | -0.1 [-0.2, 0.0] | -0.1 [-0.2, 0.1] | no |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.4 m @ 8 s | -0.7 [-1.1, -0.3] | -0.7 [-1.1, -0.4] | -0.7 [-1.1, -0.3] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | goal reached | 1.2 [-0.8, 3.2] | 2.0 [-0.1, 4.1] | 1.6 [-0.5, 3.7] | no |
| stream_nogoal_nofilter | sfm_cvgoal | freezing | 1.8 [1.4, 2.3] | 1.2 [0.8, 1.6] | 1.5 [1.1, 1.9] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 4.8 s | -0.112 [-0.119, -0.106] | -0.111 [-0.117, -0.105] | -0.110 [-0.116, -0.104] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 8 s | -0.172 [-0.182, -0.161] | -0.169 [-0.180, -0.159] | -0.169 [-0.179, -0.159] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 12 s | -0.234 [-0.250, -0.219] | -0.227 [-0.242, -0.213] | -0.230 [-0.244, -0.215] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | no |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.4 m @ 8 s | 0.2 [0.1, 0.4] | 0.2 [0.0, 0.4] | 0.2 [0.1, 0.4] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | goal reached | 2.3 [0.4, 4.2] | 3.1 [1.2, 5.1] | 2.7 [0.8, 4.6] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | freezing | 1.1 [0.6, 1.5] | 0.4 [-0.0, 0.9] | 0.7 [0.3, 1.1] | no |
| stream_nogoal_nofilter | socialvae | ADE 4.8 s | -0.102 [-0.108, -0.096] | -0.101 [-0.107, -0.095] | -0.100 [-0.106, -0.094] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 8 s | -0.202 [-0.214, -0.190] | -0.199 [-0.210, -0.188] | -0.198 [-0.210, -0.187] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 12 s | -0.371 [-0.391, -0.351] | -0.364 [-0.383, -0.345] | -0.366 [-0.386, -0.347] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.2 m @ 8 s | -2.4 [-2.7, -2.1] | -2.4 [-2.7, -2.1] | -2.4 [-2.7, -2.1] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.4 m @ 8 s | -5.6 [-6.2, -5.1] | -5.7 [-6.2, -5.1] | -5.6 [-6.1, -5.1] | yes (-) |
| stream_nogoal_nofilter | socialvae | goal reached | 3.4 [1.6, 5.2] | 4.2 [2.4, 6.2] | 3.8 [1.9, 5.8] | yes (+) |
| stream_nogoal_nofilter | socialvae | freezing | 3.0 [2.5, 3.4] | 2.3 [2.0, 2.7] | 2.6 [2.2, 3.0] | yes (+) |
| stream_nogoal_nofilter | sfm | ADE 4.8 s | -0.115 [-0.124, -0.107] | -0.114 [-0.123, -0.105] | -0.113 [-0.122, -0.104] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 8 s | -0.152 [-0.165, -0.141] | -0.150 [-0.162, -0.138] | -0.149 [-0.161, -0.137] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 12 s | -0.184 [-0.200, -0.169] | -0.178 [-0.193, -0.162] | -0.180 [-0.195, -0.164] | yes (-) |
| stream_nogoal_nofilter | sfm | contact < 0.2 m @ 8 s | 0.0 [-0.1, 0.1] | -0.0 [-0.1, 0.1] | 0.0 [-0.1, 0.1] | no |
| stream_nogoal_nofilter | sfm | contact < 0.4 m @ 8 s | -0.7 [-1.2, -0.3] | -0.8 [-1.2, -0.4] | -0.7 [-1.1, -0.3] | yes (-) |
| stream_nogoal_nofilter | sfm | goal reached | -35.7 [-39.2, -32.2] | -34.9 [-38.6, -31.2] | -35.3 [-38.9, -31.6] | yes (-) |
| stream_nogoal_nofilter | sfm | freezing | 4.8 [4.2, 5.4] | 4.1 [3.6, 4.7] | 4.4 [3.8, 5.0] | yes (+) |
| stream_nogoal_nofilter | orca | ADE 4.8 s | -0.073 [-0.081, -0.065] | -0.071 [-0.079, -0.064] | -0.070 [-0.078, -0.063] | yes (-) |
| stream_nogoal_nofilter | orca | ADE 8 s | -0.098 [-0.110, -0.087] | -0.096 [-0.107, -0.085] | -0.095 [-0.107, -0.084] | yes (-) |
| stream_nogoal_nofilter | orca | ADE 12 s | -0.124 [-0.139, -0.108] | -0.117 [-0.133, -0.102] | -0.120 [-0.135, -0.104] | yes (-) |
| stream_nogoal_nofilter | orca | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | no |
| stream_nogoal_nofilter | orca | contact < 0.4 m @ 8 s | 0.2 [0.1, 0.4] | 0.2 [0.0, 0.3] | 0.2 [0.1, 0.4] | yes (+) |
| stream_nogoal_nofilter | orca | goal reached | -37.5 [-41.0, -34.0] | -36.7 [-40.4, -33.1] | -37.1 [-40.7, -33.4] | yes (-) |
| stream_nogoal_nofilter | orca | freezing | 4.9 [4.4, 5.5] | 4.3 [3.8, 4.9] | 4.6 [4.0, 5.1] | yes (+) |
| stream_goal_nofilter | cv | ADE 4.8 s | -0.157 [-0.165, -0.150] | -0.156 [-0.163, -0.148] | -0.156 [-0.164, -0.149] | yes (-) |
| stream_goal_nofilter | cv | ADE 8 s | -0.263 [-0.277, -0.250] | -0.262 [-0.275, -0.249] | -0.262 [-0.276, -0.249] | yes (-) |
| stream_goal_nofilter | cv | ADE 12 s | -0.399 [-0.420, -0.377] | -0.396 [-0.418, -0.375] | -0.397 [-0.418, -0.376] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.2 m @ 8 s | -2.9 [-3.5, -2.2] | -2.8 [-3.4, -2.2] | -2.9 [-3.5, -2.2] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.4 m @ 8 s | -5.9 [-6.8, -5.1] | -6.0 [-6.8, -5.1] | -5.9 [-6.8, -5.1] | yes (-) |
| stream_goal_nofilter | cv | goal reached | 24.3 [21.2, 27.6] | 24.9 [21.8, 28.1] | 24.7 [21.5, 28.1] | yes (+) |
| stream_goal_nofilter | cv | freezing | 3.3 [2.8, 3.8] | 3.2 [2.7, 3.7] | 3.3 [2.8, 3.9] | yes (+) |
| stream_goal_nofilter | sfm | ADE 4.8 s | -0.123 [-0.132, -0.116] | -0.122 [-0.131, -0.115] | -0.123 [-0.131, -0.115] | yes (-) |
| stream_goal_nofilter | sfm | ADE 8 s | -0.168 [-0.179, -0.158] | -0.166 [-0.178, -0.156] | -0.166 [-0.179, -0.156] | yes (-) |
| stream_goal_nofilter | sfm | ADE 12 s | -0.208 [-0.222, -0.195] | -0.205 [-0.219, -0.192] | -0.206 [-0.220, -0.193] | yes (-) |
| stream_goal_nofilter | sfm | contact < 0.2 m @ 8 s | 0.0 [-0.1, 0.1] | 0.1 [-0.0, 0.2] | 0.0 [-0.1, 0.1] | no |
| stream_goal_nofilter | sfm | contact < 0.4 m @ 8 s | -0.7 [-1.1, -0.3] | -0.7 [-1.1, -0.4] | -0.7 [-1.1, -0.4] | yes (-) |
| stream_goal_nofilter | sfm | goal reached | -12.9 [-15.7, -10.1] | -12.3 [-14.9, -9.6] | -12.5 [-15.1, -9.9] | yes (-) |
| stream_goal_nofilter | sfm | freezing | 3.9 [3.4, 4.5] | 3.8 [3.3, 4.4] | 4.0 [3.4, 4.5] | yes (+) |
| stream_goal_nofilter | orca | ADE 4.8 s | -0.081 [-0.089, -0.074] | -0.080 [-0.088, -0.073] | -0.080 [-0.088, -0.073] | yes (-) |
| stream_goal_nofilter | orca | ADE 8 s | -0.114 [-0.125, -0.104] | -0.113 [-0.124, -0.103] | -0.113 [-0.125, -0.102] | yes (-) |
| stream_goal_nofilter | orca | ADE 12 s | -0.148 [-0.162, -0.135] | -0.145 [-0.160, -0.132] | -0.146 [-0.160, -0.132] | yes (-) |
| stream_goal_nofilter | orca | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | no |
| stream_goal_nofilter | orca | contact < 0.4 m @ 8 s | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | yes (+) |
| stream_goal_nofilter | orca | goal reached | -14.8 [-17.6, -11.9] | -14.1 [-16.8, -11.3] | -14.3 [-17.0, -11.6] | yes (-) |
| stream_goal_nofilter | orca | freezing | 4.1 [3.5, 4.7] | 4.0 [3.5, 4.5] | 4.1 [3.6, 4.7] | yes (+) |
| stream_goal_nofilter | socialvae | ADE 4.8 s | -0.110 [-0.117, -0.104] | -0.109 [-0.116, -0.103] | -0.110 [-0.117, -0.103] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 8 s | -0.217 [-0.230, -0.205] | -0.216 [-0.229, -0.203] | -0.216 [-0.229, -0.203] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 12 s | -0.394 [-0.417, -0.373] | -0.391 [-0.414, -0.370] | -0.392 [-0.414, -0.371] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.2 m @ 8 s | -2.4 [-2.7, -2.1] | -2.3 [-2.6, -2.0] | -2.4 [-2.7, -2.1] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.4 m @ 8 s | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | yes (-) |
| stream_goal_nofilter | socialvae | goal reached | 26.2 [22.9, 29.4] | 26.8 [23.7, 29.9] | 26.6 [23.2, 30.1] | yes (+) |
| stream_goal_nofilter | socialvae | freezing | 2.1 [1.7, 2.5] | 2.0 [1.6, 2.4] | 2.2 [1.8, 2.6] | yes (+) |

---

### Experiment 10: i.i.d. latent (rho = 0) vs AR(1) rho = 0.8, no filter

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |
| STREAM-goal † without soft ORCA, i.i.d. latent (rho = 0) | 0.413 [0.384, 0.444] | 0.706 [0.644, 0.775] | 1.030 [0.925, 1.155] | 1.362 [1.235, 1.504] | 7.9 [5.4, 10.7] | 20.2 [15.4, 25.3] | 85.2 [82.9, 87.2] | 9.8 [7.6, 12.1] |
| STREAM goal-free without soft ORCA | 0.486 [0.453, 0.520] | 0.861 [0.792, 0.939] | 1.305 [1.191, 1.438] | 1.868 [1.713, 2.038] | 6.1 [3.7, 8.9] | 16.5 [11.8, 22.2] | 45.5 [43.4, 47.7] | 17.1 [14.1, 20.0] |
| STREAM goal-free without soft ORCA, i.i.d. latent (rho = 0) | 0.485 [0.453, 0.519] | 0.859 [0.790, 0.938] | 1.303 [1.189, 1.437] | 1.865 [1.710, 2.035] | 6.0 [3.7, 8.9] | 16.6 [11.9, 22.3] | 45.6 [43.5, 47.9] | 16.7 [13.8, 19.5] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter_iid | stream_goal_nofilter | ADE 4.8 s | -0.000 [-0.001, 0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.001] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | ADE 8 s | -0.000 [-0.001, 0.001] | -0.002 [-0.003, -0.001] | -0.002 [-0.003, -0.001] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | ADE 12 s | 0.001 [-0.002, 0.003] | -0.002 [-0.004, 0.001] | -0.003 [-0.005, -0.000] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | contact < 0.2 m @ 8 s | -0.1 [-0.7, 0.5] | -0.2 [-0.6, 0.2] | 0.1 [-0.3, 0.5] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | contact < 0.4 m @ 8 s | -0.2 [-0.5, 0.2] | -0.2 [-0.7, 0.2] | 0.1 [-0.2, 0.5] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | goal reached | 0.2 [-0.0, 0.3] | -0.0 [-0.2, 0.1] | 0.1 [-0.0, 0.3] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | freezing | -0.4 [-0.7, -0.2] | -0.1 [-0.2, 0.1] | -0.4 [-0.7, -0.2] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | ADE 4.8 s | -0.001 [-0.001, -0.000] | -0.000 [-0.001, 0.000] | -0.001 [-0.001, -0.000] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | ADE 8 s | -0.001 [-0.002, -0.000] | -0.001 [-0.002, 0.000] | -0.002 [-0.003, -0.001] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | ADE 12 s | -0.001 [-0.004, 0.001] | -0.001 [-0.004, 0.001] | -0.002 [-0.005, 0.000] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | -0.1 [-0.4, 0.2] | -0.2 [-0.6, 0.1] | 0.1 [-0.3, 0.5] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 0.2 [-0.2, 0.6] | 0.0 [-0.3, 0.3] | 0.0 [-0.4, 0.4] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | goal reached | 0.1 [-0.1, 0.4] | -0.1 [-0.3, 0.2] | 0.3 [0.0, 0.5] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | freezing | -0.8 [-1.1, -0.5] | -0.2 [-0.4, -0.0] | -0.3 [-0.5, -0.2] | yes (-) |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |
| STREAM-goal † without soft ORCA, i.i.d. latent (rho = 0) | 0.429 [0.389, 0.473] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.047] | 1.8 [1.1, 2.6] | 0.096 [0.092, 0.100] |
| STREAM goal-free without soft ORCA | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 0.244 [0.234, 0.254] |
| STREAM goal-free without soft ORCA, i.i.d. latent (rho = 0) | 0.412 [0.372, 0.459] | 0.054 [0.039, 0.069] | 0.031 [0.019, 0.048] | 5.0 [3.2, 6.8] | 0.162 [0.155, 0.169] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter_iid | stream_goal_nofilter | mean_speed | 0.002 [0.001, 0.002] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | yes (+) |
| stream_goal_nofilter_iid | stream_goal_nofilter | w1_speed | 0.000 [-0.002, 0.001] | 0.000 [-0.001, 0.001] | -0.001 [-0.001, -0.000] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | w1_nn | -0.001 [-0.001, 0.000] | 0.000 [-0.001, 0.001] | -0.000 [-0.001, 0.001] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | stall_pct | -0.0 [-0.2, 0.2] | -0.4 [-0.7, -0.1] | -0.2 [-0.5, 0.0] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | diversity_8s | -0.036 [-0.040, -0.031] | -0.038 [-0.042, -0.033] | -0.041 [-0.044, -0.038] | yes (-) |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | mean_speed | 0.002 [0.001, 0.002] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | yes (+) |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | w1_speed | -0.002 [-0.002, -0.001] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | yes (-) |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | w1_nn | 0.001 [-0.001, 0.001] | 0.000 [-0.001, 0.001] | -0.000 [-0.001, 0.001] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | stall_pct | -0.4 [-0.9, -0.0] | -0.2 [-0.5, 0.0] | -0.2 [-0.5, 0.1] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | diversity_8s | -0.082 [-0.088, -0.076] | -0.075 [-0.082, -0.069] | -0.088 [-0.095, -0.082] | yes (-) |

---

### Experiment 10 (reference, with soft ORCA): i.i.d. latent vs rho = 0.8

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) | modified agent-steps (%) |
|---|---|---|---|---|---|---|---|---|---|
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | n/a |
| STREAM-goal †, i.i.d. latent (rho = 0) | 0.418 [0.389, 0.450] | 0.716 [0.653, 0.787] | 1.045 [0.938, 1.172] | 1.388 [1.259, 1.531] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.0] | 85.0 [82.8, 87.0] | 9.7 [7.7, 12.1] | 11.01 [9.30, 12.81] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_iid | stream_goal | ADE 4.8 s | -0.000 [-0.001, 0.001] | -0.001 [-0.002, -0.000] | -0.001 [-0.002, -0.001] | no |
| stream_goal_iid | stream_goal | ADE 8 s | -0.000 [-0.002, 0.001] | -0.002 [-0.004, -0.000] | -0.002 [-0.004, -0.001] | no |
| stream_goal_iid | stream_goal | ADE 12 s | -0.001 [-0.004, 0.003] | -0.003 [-0.006, 0.000] | -0.004 [-0.008, -0.000] | no |
| stream_goal_iid | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_iid | stream_goal | contact < 0.4 m @ 8 s | -0.2 [-0.6, 0.2] | -0.0 [-0.4, 0.4] | 0.0 [-0.5, 0.4] | no |
| stream_goal_iid | stream_goal | goal reached | 0.2 [-0.0, 0.5] | -0.0 [-0.2, 0.2] | 0.0 [-0.2, 0.3] | no |
| stream_goal_iid | stream_goal | freezing | -0.3 [-0.6, -0.0] | 0.1 [-0.1, 0.3] | -0.4 [-0.6, -0.3] | no |

---

### Experiment 11: distributional realism from the saved ETH/UCY rollouts (horizon 8 s)

549 ETH/UCY windows, results/paper_runs_2026-11-27/ethucy/trajectories (no new simulation). Stochastic rows pool 5 rollout seeds; STREAM rows = mean of training seeds 1-3. 95% CI = stratified block bootstrap (2,000 reps). Freezing and goal reached: the existing whole-window (<= 20 s) metrics.

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | freezing (%) | goal reached (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|---|---|
| Replay | 0.466 [0.426, 0.512] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 11.4 [8.7, 14.4] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | - |
| CV | 0.481 [0.443, 0.525] | 0.015 [0.007, 0.030] | 0.146 [0.124, 0.173] | 0.0 [0.0, 0.0] | 6.5 [5.2, 8.2] | 45.3 [43.1, 47.8] | - |
| SFM (CV goal) | 0.470 [0.435, 0.511] | 0.025 [0.020, 0.036] | 0.287 [0.261, 0.317] | 0.4 [0.1, 0.8] | 14.9 [12.9, 16.8] | 42.2 [40.2, 44.6] | - |
| ORCA (CV goal) | 0.468 [0.431, 0.510] | 0.010 [0.009, 0.025] | 0.144 [0.120, 0.173] | 0.2 [0.0, 0.5] | 21.6 [18.9, 23.9] | 44.4 [42.2, 46.8] | - |
| SocialVAE (iter.) | 0.441 [0.408, 0.480] | 0.026 [0.013, 0.045] | 0.163 [0.137, 0.192] | 10.0 [8.2, 11.6] | 13.1 [10.9, 15.2] | 38.4 [36.6, 40.5] | 2.951 [2.857, 3.057] |
| STREAM goal-free | 0.410 [0.370, 0.457] | 0.056 [0.041, 0.072] | 0.028 [0.018, 0.044] | 5.3 [3.6, 7.0] | 16.9 [14.0, 19.7] | 45.6 [43.6, 47.9] | 0.286 [0.271, 0.301] |
| SFM † | 0.448 [0.413, 0.488] | 0.049 [0.039, 0.060] | 0.238 [0.218, 0.266] | 0.3 [0.0, 0.7] | 5.0 [3.8, 6.5] | 88.5 [86.5, 90.3] | - |
| ORCA † | 0.437 [0.400, 0.478] | 0.031 [0.020, 0.045] | 0.062 [0.043, 0.089] | 0.7 [0.3, 1.2] | 5.5 [4.2, 7.0] | 91.2 [89.5, 92.7] | - |
| STREAM † | 0.427 [0.388, 0.471] | 0.043 [0.032, 0.055] | 0.029 [0.023, 0.042] | 2.1 [1.4, 2.9] | 10.0 [7.9, 12.3] | 84.9 [82.7, 86.9] | 0.186 [0.175, 0.196] |
| STREAM goal-free, no filter | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 17.1 [14.1, 20.0] | 45.5 [43.4, 47.7] | 0.244 [0.234, 0.254] |
| STREAM †, no filter | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 10.1 [7.9, 12.5] | 85.1 [82.8, 87.1] | 0.134 [0.128, 0.140] |

Initially moving agents (stall denominator): 1237 per rollout. Per-seed STREAM values:
- STREAM goal-free: mean_speed = 0.3994;0.4075;0.4228; w1_speed = 0.0668;0.0586;0.0434; w1_nn = 0.0306;0.0240;0.0290; stall_pct = 7.9547;4.8019;3.1690; diversity_8s = 0.2884;0.2710;0.2994
- STREAM †: mean_speed = 0.4302;0.4274;0.4236; w1_speed = 0.0406;0.0425;0.0453; w1_nn = 0.0266;0.0286;0.0325; stall_pct = 2.0534;1.6815;2.6839; diversity_8s = 0.1832;0.1819;0.1926
- STREAM goal-free, no filter: mean_speed = 0.3999;0.4096;0.4240; w1_speed = 0.0663;0.0565;0.0422; w1_nn = 0.0341;0.0259;0.0315; stall_pct = 8.1973;4.6403;3.0234; diversity_8s = 0.2483;0.2323;0.2500
- STREAM †, no filter: mean_speed = 0.4312;0.4297;0.4225; w1_speed = 0.0378;0.0403;0.0463; w1_nn = 0.0325;0.0353;0.0380; stall_pct = 1.6168;1.6977;2.6354; diversity_8s = 0.1304;0.1332;0.1392

---

### Experiment 13: like-for-like runtime

One exclusive node: GPU NVIDIA GB200; CPU Neoverse-V2 (144 CPUs); torch 2.9.1+cu130. Single scene (batch = 1), 50 closed-loop steps of 0.4 s after a 5-step warm-up, best of 3, CUDA-synchronised. us per agent-step = time per 0.4 s step / N.

| Part | device | torch threads | N = 10 | N = 20 | N = 50 |
|---|---|---|---|---|---|
| (a) STREAM network forward only | gpu | 16 | 713 | 382 | 153 |
| (a) STREAM goal-free network forward only | gpu | 16 | 687 | 370 | 147 |
| (a') STREAM closed-loop step, no filter | gpu | 1 | 1071 | 565 | 229 |
| (a') STREAM goal-free closed-loop step, no filter | gpu | 1 | 1034 | 547 | 224 |
| (b) STREAM closed-loop step + soft ORCA filter | gpu + cpu filter | 1 | 1438 | 911 | 398 |
| (b') STREAM closed-loop step + TTC-gated soft ORCA (T = 1.5 s) | gpu + cpu filter | 1 | 1445 | 942 | 399 |
| (c) ORCA (calibrated, oracle goal) | cpu | 1 | 373 | 310 | 196 |
| (d) SFM (calibrated, oracle goal) | cpu | 1 | 136 | 73 | 35 |
| (a') STREAM closed-loop step, no filter | gpu | 16 | 1069 | 562 | 230 |
| (a') STREAM goal-free closed-loop step, no filter | gpu | 16 | 1034 | 542 | 224 |
| (b) STREAM closed-loop step + soft ORCA filter | gpu + cpu filter | 16 | 1427 | 919 | 409 |
| (b') STREAM closed-loop step + TTC-gated soft ORCA (T = 1.5 s) | gpu + cpu filter | 16 | 1432 | 954 | 412 |
| (c) ORCA (calibrated, oracle goal) | cpu | 16 | 378 | 331 | 212 |
| (d) SFM (calibrated, oracle goal) | cpu | 16 | 133 | 73 | 36 |

---

### Experiment 9a: TTC-gated soft ORCA, agent-perturbation probe

100 scenes (60 ETH/UCY + 40 STEPS), STREAM † training seeds 1-3, rollout seed 0 (as the paper probe); per scene the mean over the 3 seeds; 95% CI = bootstrap over scenes (2,000 reps); paired differences resample the same scenes.

Reproduction of the paper probe (current soft ORCA, 900 episodes): collision flag identical in 900/900, max |clearance diff| = 5.92e-03 m, max |lateral dev diff| = 3.93e-02 m.

| Script | Filter trigger | collision < 0.4 m (%) | reaction rate (%) | lateral dev. (m) | clearance (m) | modified agent-steps, perturbed run (%) | target's steps modified (%) |
|---|---|---|---|---|---|---|---|
| head_on | proposed-position gap (current) | 38.3 [30.0, 46.3] | 54.3 [47.0, 61.3] | 0.198 [0.166, 0.233] | 0.626 [0.544, 0.714] | 9.82 | 5.78 |
| head_on | gap OR TTC < 1.0 s | 37.0 [29.0, 45.0] | 59.7 [52.7, 66.7] | 0.240 [0.198, 0.284] | 0.623 [0.545, 0.708] | 12.23 | 11.13 |
| head_on | gap OR TTC < 1.5 s | 36.7 [29.0, 44.3] | 59.3 [52.3, 66.3] | 0.252 [0.207, 0.305] | 0.623 [0.545, 0.707] | 13.54 | 12.67 |
| crossing | proposed-position gap (current) | 22.0 [15.3, 29.0] | 50.7 [42.3, 58.7] | 0.214 [0.166, 0.268] | 1.281 [1.062, 1.521] | 9.93 | 6.52 |
| crossing | gap OR TTC < 1.0 s | 23.3 [16.3, 30.7] | 53.7 [45.3, 62.3] | 0.223 [0.173, 0.281] | 1.277 [1.059, 1.518] | 12.03 | 10.56 |
| crossing | gap OR TTC < 1.5 s | 22.7 [15.7, 30.0] | 53.3 [45.0, 61.7] | 0.229 [0.179, 0.287] | 1.272 [1.054, 1.512] | 13.54 | 11.60 |
| abrupt_stop | proposed-position gap (current) | 24.0 [16.7, 31.3] | 65.3 [57.7, 72.0] | 0.310 [0.235, 0.397] | 1.353 [1.151, 1.562] | 9.88 | 7.56 |
| abrupt_stop | gap OR TTC < 1.0 s | 23.3 [16.0, 30.7] | 65.7 [58.3, 72.7] | 0.289 [0.224, 0.364] | 1.355 [1.155, 1.565] | 11.89 | 10.24 |
| abrupt_stop | gap OR TTC < 1.5 s | 23.0 [15.7, 30.7] | 65.7 [58.0, 72.7] | 0.330 [0.258, 0.410] | 1.348 [1.146, 1.558] | 13.46 | 12.83 |

Paired differences vs current trigger (scene-level, mean over seeds):

| Script | Variant | collision (pp) | reaction rate (pp) | lateral dev. (m) | clearance (m) |
|---|---|---|---|---|---|
| head_on | gap OR TTC < 1.0 s | -1.3 [-4.3, 1.7] | 5.3 [1.0, 10.0] | 0.042 [0.014, 0.074] | -0.003 [-0.016, 0.008] |
| head_on | gap OR TTC < 1.5 s | -1.7 [-5.3, 2.3] | 5.0 [-0.0, 10.3] | 0.054 [0.026, 0.088] | -0.003 [-0.019, 0.010] |
| crossing | gap OR TTC < 1.0 s | 1.3 [-0.3, 3.3] | 3.0 [-1.0, 7.3] | 0.009 [-0.023, 0.046] | -0.003 [-0.014, 0.007] |
| crossing | gap OR TTC < 1.5 s | 0.7 [-1.3, 2.7] | 2.7 [-1.7, 7.3] | 0.015 [-0.019, 0.052] | -0.009 [-0.018, -0.000] |
| abrupt_stop | gap OR TTC < 1.0 s | -0.7 [-2.3, 1.0] | 0.3 [-3.0, 3.7] | -0.020 [-0.068, 0.017] | 0.002 [-0.008, 0.013] |
| abrupt_stop | gap OR TTC < 1.5 s | -1.0 [-3.7, 1.7] | 0.3 [-3.3, 4.0] | 0.020 [-0.032, 0.067] | -0.005 [-0.018, 0.009] |

---

### Experiment 9b: TTC-gated soft ORCA on ETH/UCY

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) | modified agent-steps (%) |
|---|---|---|---|---|---|---|---|---|---|
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | n/a |
| STREAM-goal † (identical re-run) | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | 10.94 [9.26, 12.70] |
| STREAM-goal †, TTC-gated soft ORCA (T = 1.0 s) | 0.420 [0.391, 0.452] | 0.721 [0.658, 0.792] | 1.051 [0.945, 1.177] | 1.399 [1.270, 1.544] | 0.0 [0.0, 0.0] | 19.1 [14.5, 24.2] | 84.9 [82.7, 86.9] | 10.1 [8.0, 12.4] | 12.20 [10.49, 14.04] |
| STREAM-goal †, TTC-gated soft ORCA (T = 1.5 s) | 0.421 [0.391, 0.453] | 0.719 [0.656, 0.790] | 1.047 [0.941, 1.173] | 1.395 [1.265, 1.538] | 0.0 [0.0, 0.0] | 19.5 [14.7, 24.8] | 84.7 [82.6, 86.8] | 10.1 [8.0, 12.5] | 13.34 [11.54, 15.25] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_rerun | stream_goal | ADE 4.8 s | 0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | no |
| stream_goal_rerun | stream_goal | ADE 8 s | 0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | no |
| stream_goal_rerun | stream_goal | ADE 12 s | -0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | no |
| stream_goal_rerun | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_rerun | stream_goal | contact < 0.4 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_rerun | stream_goal | goal reached | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_goal_rerun | stream_goal | freezing | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | no |
| stream_goal_ttc10 | stream_goal_rerun | ADE 4.8 s | 0.001 [-0.001, 0.003] | 0.001 [-0.001, 0.003] | 0.002 [-0.001, 0.004] | no |
| stream_goal_ttc10 | stream_goal_rerun | ADE 8 s | 0.002 [-0.001, 0.006] | 0.003 [-0.001, 0.007] | 0.003 [-0.001, 0.008] | no |
| stream_goal_ttc10 | stream_goal_rerun | ADE 12 s | 0.001 [-0.003, 0.005] | 0.004 [-0.003, 0.012] | 0.005 [0.000, 0.011] | no |
| stream_goal_ttc10 | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc10 | stream_goal_rerun | contact < 0.4 m @ 8 s | -0.7 [-1.3, -0.1] | -0.7 [-1.4, -0.1] | -0.8 [-1.7, -0.0] | yes (-) |
| stream_goal_ttc10 | stream_goal_rerun | goal reached | -0.1 [-0.4, 0.1] | 0.1 [-0.1, 0.4] | -0.1 [-0.5, 0.1] | no |
| stream_goal_ttc10 | stream_goal_rerun | freezing | 0.0 [-0.2, 0.3] | 0.1 [-0.2, 0.4] | 0.2 [-0.1, 0.4] | no |
| stream_goal_ttc10 | stream_goal_rerun | modified agent-steps | 1.20 [0.98, 1.39] | 1.33 [1.07, 1.57] | 1.27 [1.03, 1.49] | yes (+) |
| stream_goal_ttc15 | stream_goal_rerun | ADE 4.8 s | 0.001 [-0.002, 0.003] | 0.002 [-0.001, 0.004] | 0.003 [0.000, 0.005] | no |
| stream_goal_ttc15 | stream_goal_rerun | ADE 8 s | 0.001 [-0.003, 0.005] | 0.001 [-0.003, 0.005] | 0.003 [-0.002, 0.008] | no |
| stream_goal_ttc15 | stream_goal_rerun | ADE 12 s | -0.004 [-0.010, 0.003] | -0.001 [-0.009, 0.008] | 0.003 [-0.004, 0.012] | no |
| stream_goal_ttc15 | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc15 | stream_goal_rerun | contact < 0.4 m @ 8 s | -0.7 [-1.2, -0.1] | -0.2 [-0.7, 0.3] | -0.2 [-0.9, 0.6] | no |
| stream_goal_ttc15 | stream_goal_rerun | goal reached | -0.2 [-0.4, 0.0] | -0.1 [-0.4, 0.2] | -0.2 [-0.6, 0.1] | no |
| stream_goal_ttc15 | stream_goal_rerun | freezing | 0.1 [-0.1, 0.3] | 0.1 [-0.2, 0.4] | 0.1 [-0.2, 0.4] | no |
| stream_goal_ttc15 | stream_goal_rerun | modified agent-steps | 2.32 [2.05, 2.60] | 2.48 [2.19, 2.75] | 2.43 [2.13, 2.71] | yes (+) |
| stream_goal_ttc10 | stream_goal | ADE 4.8 s | 0.001 [-0.001, 0.003] | 0.001 [-0.001, 0.003] | 0.002 [-0.001, 0.004] | no |
| stream_goal_ttc10 | stream_goal | ADE 8 s | 0.002 [-0.001, 0.006] | 0.003 [-0.001, 0.007] | 0.003 [-0.001, 0.008] | no |
| stream_goal_ttc10 | stream_goal | ADE 12 s | 0.001 [-0.003, 0.005] | 0.004 [-0.003, 0.012] | 0.005 [0.000, 0.011] | no |
| stream_goal_ttc10 | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc10 | stream_goal | contact < 0.4 m @ 8 s | -0.7 [-1.3, -0.1] | -0.7 [-1.4, -0.1] | -0.8 [-1.7, -0.0] | yes (-) |
| stream_goal_ttc10 | stream_goal | goal reached | -0.1 [-0.4, 0.1] | 0.1 [-0.1, 0.4] | -0.1 [-0.4, 0.2] | no |
| stream_goal_ttc10 | stream_goal | freezing | 0.0 [-0.2, 0.3] | 0.1 [-0.2, 0.4] | 0.1 [-0.1, 0.4] | no |
| stream_goal_ttc15 | stream_goal | ADE 4.8 s | 0.001 [-0.002, 0.003] | 0.002 [-0.001, 0.004] | 0.003 [0.000, 0.005] | no |
| stream_goal_ttc15 | stream_goal | ADE 8 s | 0.001 [-0.003, 0.005] | 0.001 [-0.003, 0.005] | 0.003 [-0.002, 0.008] | no |
| stream_goal_ttc15 | stream_goal | ADE 12 s | -0.004 [-0.010, 0.003] | -0.001 [-0.009, 0.008] | 0.003 [-0.004, 0.012] | no |
| stream_goal_ttc15 | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc15 | stream_goal | contact < 0.4 m @ 8 s | -0.7 [-1.2, -0.1] | -0.2 [-0.7, 0.3] | -0.2 [-0.9, 0.6] | no |
| stream_goal_ttc15 | stream_goal | goal reached | -0.2 [-0.4, 0.1] | -0.1 [-0.4, 0.2] | -0.2 [-0.6, 0.1] | no |
| stream_goal_ttc15 | stream_goal | freezing | 0.1 [-0.2, 0.3] | 0.2 [-0.2, 0.5] | 0.1 [-0.3, 0.4] | no |

---

### Experiment 12: generic ORCA parameters in the filter

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) | modified agent-steps (%) |
|---|---|---|---|---|---|---|---|---|---|
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | n/a |
| STREAM-goal † (identical re-run) | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | 10.94 [9.26, 12.70] |
| STREAM-goal †, soft ORCA with published ORCA parameters (r = 0.15 m) | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.535] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 87.0] | 10.0 [7.9, 12.3] | 10.93 [9.25, 12.70] |
| STREAM-goal †, soft ORCA with published ORCA parameters (r = 0.3 m) | 0.452 [0.422, 0.486] | 0.768 [0.700, 0.843] | 1.106 [0.990, 1.242] | 1.480 [1.344, 1.631] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 80.6 [78.4, 82.7] | 9.8 [7.6, 12.3] | 2.47 [2.10, 2.91] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_orcapub | stream_goal_rerun | ADE 4.8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | -0.000 [-0.000, 0.000] | no |
| stream_goal_orcapub | stream_goal_rerun | ADE 8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal_rerun | ADE 12 s | 0.000 [-0.000, 0.001] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | contact < 0.4 m @ 8 s | 0.0 [0.0, 0.0] | -0.1 [-0.2, -0.0] | -0.1 [-0.2, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | goal reached | -0.0 [-0.1, 0.1] | 0.0 [-0.0, 0.1] | -0.0 [-0.1, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | freezing | -0.0 [-0.0, 0.0] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | modified agent-steps | -0.01 [-0.05, 0.04] | -0.02 [-0.07, 0.02] | 0.01 [-0.02, 0.05] | no |
| stream_goal_orcagen | stream_goal_rerun | ADE 4.8 s | 0.032 [0.023, 0.041] | 0.031 [0.021, 0.041] | 0.036 [0.025, 0.046] | yes (+) |
| stream_goal_orcagen | stream_goal_rerun | ADE 8 s | 0.049 [0.033, 0.064] | 0.047 [0.032, 0.062] | 0.053 [0.038, 0.068] | yes (+) |
| stream_goal_orcagen | stream_goal_rerun | ADE 12 s | 0.057 [0.032, 0.085] | 0.056 [0.031, 0.082] | 0.063 [0.039, 0.086] | yes (+) |
| stream_goal_orcagen | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcagen | stream_goal_rerun | contact < 0.4 m @ 8 s | -19.5 [-24.6, -14.8] | -20.6 [-25.4, -15.9] | -19.5 [-25.1, -14.8] | yes (-) |
| stream_goal_orcagen | stream_goal_rerun | goal reached | -4.1 [-4.8, -3.4] | -4.5 [-5.3, -3.6] | -4.4 [-5.0, -3.7] | yes (-) |
| stream_goal_orcagen | stream_goal_rerun | freezing | -0.3 [-0.9, 0.3] | -0.2 [-0.9, 0.6] | 0.1 [-0.6, 0.7] | no |
| stream_goal_orcagen | stream_goal_rerun | modified agent-steps | -7.21 [-8.46, -6.01] | -8.81 [-10.24, -7.46] | -9.37 [-10.81, -7.94] | yes (-) |
| stream_goal_orcapub | stream_goal | ADE 4.8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | -0.000 [-0.000, 0.000] | no |
| stream_goal_orcapub | stream_goal | ADE 8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal | ADE 12 s | 0.000 [-0.000, 0.001] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal | contact < 0.4 m @ 8 s | 0.0 [0.0, 0.0] | -0.1 [-0.2, -0.0] | -0.1 [-0.2, 0.0] | no |
| stream_goal_orcapub | stream_goal | goal reached | 0.0 [-0.0, 0.1] | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal | freezing | -0.0 [-0.1, 0.0] | 0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_goal_orcagen | stream_goal | ADE 4.8 s | 0.032 [0.023, 0.041] | 0.031 [0.021, 0.041] | 0.036 [0.025, 0.046] | yes (+) |
| stream_goal_orcagen | stream_goal | ADE 8 s | 0.049 [0.033, 0.064] | 0.047 [0.032, 0.062] | 0.053 [0.038, 0.068] | yes (+) |
| stream_goal_orcagen | stream_goal | ADE 12 s | 0.057 [0.032, 0.085] | 0.056 [0.031, 0.082] | 0.063 [0.039, 0.086] | yes (+) |
| stream_goal_orcagen | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcagen | stream_goal | contact < 0.4 m @ 8 s | -19.5 [-24.6, -14.8] | -20.6 [-25.4, -15.9] | -19.5 [-25.1, -14.8] | yes (-) |
| stream_goal_orcagen | stream_goal | goal reached | -4.1 [-4.7, -3.3] | -4.5 [-5.3, -3.7] | -4.4 [-5.0, -3.7] | yes (-) |
| stream_goal_orcagen | stream_goal | freezing | -0.3 [-1.0, 0.3] | -0.1 [-0.9, 0.7] | 0.0 [-0.6, 0.7] | no |
