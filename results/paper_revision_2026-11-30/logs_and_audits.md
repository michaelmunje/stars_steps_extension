# Reviewer questions: answers from existing logs and code (2026-11-30)

No training and no simulation were run. Every number comes from an existing file. Numbers marked **[computed]** were
recomputed on CPU from saved per-window metrics, using the repository's own scoring and bootstrap code
(`paper_bench.Boot` / `ratio_stats` / `paired` / `expected`). The scripts and outputs are in
`stars-final/results/paper_revision_2026-11-30/logs_audits_computed/`.

Paths are relative to `/scratch/09865/mmunje/`. Short names used below:
- `PR` = `stars-final/results/paper_runs_2026-11-27`
- `EP` = `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18`
- `EX` = `stars-final/results/paper_export_2026-11-27`
- `LA` = `stars-final/results/paper_revision_2026-11-30/logs_audits_computed`

`file:Ln` is a line number in a CSV (header = line 1) or a source file.

**Closed-loop CIs** (Table I): paired 95% block bootstrap over blocks of 50 steps of one recording, stratified by
scene, 2,000 reps (`paper_bench.py:48, 343–371`). For STREAM rows, every window's metric is first averaged over
3 training seeds × 5 rollout seeds (`expected`, `paper_bench.py:374–377`), so **the CIs do not include
training-seed variance**.

---

## PART 1

### Q1. Missing closed-loop rows (ETH/UCY, 549 windows) and seed counts

**STREAM goal-free without the soft ORCA filter was never simulated.**
- `VARIANT` has only `stream_goal`, `stream_nogoal`, `stream_goal_nofilter` and `stream_goal_norft`
  (`simplenavsim/scripts/paper_bench.py:52–53`). Only `stream_goal_nofilter` skips the executor (`:130–131`).
- There is no `stream_nogoal_nofilter` queue log or marker (`runs/paper_runs/queue/`, `PR/markers/`).
- There is no trajectory file for it (`PR/ethucy/trajectories/`), and nothing named `*nogoal_nofilter*` exists
  anywhere under `/scratch/09865/mmunje`.

The closest existing row is a different, older model: `stars_final` A+RFT without the filter. It is the end-to-end
`ep_rft_zs` (not the SSL two-stage encoder), goal-free, on the same 549 windows, with 3 seeds × 5 rollouts. Its
values are below, **for reference only**; it is not the STREAM goal-free model.

| Row | ADE 4.8 s [95% CI] | ADE 8 s [95% CI] | ADE 12 s [95% CI] | contact <0.2 m @8 s (%) [CI] | contact <0.4 m @8 s (%) [CI] | Source |
|---|---|---|---|---|---|---|
| 8 STREAM goal-free (with soft ORCA) | 0.490 [0.457, 0.524] | 0.868 [0.797, 0.948] | 1.313 [1.197, 1.450] | 0.0 [0.0, 0.0] | 15.5 [11.2, 20.5] | `PR/ethucy/metrics/stats.csv:L988, L1004, L1020, L1006, L1007` |
| STREAM goal-free **without** filter | **not simulated** | – | – | – | – | – |
| (proxy) stars_final A+RFT, no filter, goal-free, 3 seeds | 0.496 ± 0.007 (per-seed CIs: s1 [0.460, 0.527], s2 [0.461, 0.527], s3 [0.472, 0.539]) | 0.882 ± 0.008 (s1 [0.807, 0.953]) | 1.347 ± 0.009 (s1 [1.224, 1.459]) | 7.1 ± 0.8 (no CI in source) | 18.0 ± 1.2 (no CI in source) | `stars-final/results/stars_final_2026-11-24/closed_loop_summary.csv:L56, L103, L150`; `EX/export.md:L77–89` |
| 11 STREAM† without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | `PR/ethucy/metrics/stats.csv:L1316, L1332, L1348, L1334, L1335` |
| 10 SocialVAE (iterative) + soft ORCA | 0.633 [0.594, 0.672] | 1.123 [1.041, 1.215] | 1.673 [1.537, 1.828] | 0.0 [0.0, 0.0] | 28.9 [24.5, 33.2] | `PR/ethucy/metrics/stats.csv:L578, L594, L610, L596, L597` |
| (ref.) 9 STREAM† with soft ORCA | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | `PR/ethucy/metrics/stats.csv:L660, L676, L692, L678, L679` |
| (ref.) 7 SocialVAE (iterative) | 0.639 [0.600, 0.679] | 1.134 [1.051, 1.225] | 1.687 [1.552, 1.841] | 15.8 [12.9, 18.7] | 31.7 [26.6, 36.7] | `PR/ethucy/metrics/stats.csv:L496, L512, L528, L514, L515` |

**Effect of the filter on STREAM†** (paired, without filter − with filter, all 3 seeds pooled) [computed]
(`LA/pooled_paired.csv`):
- ADE: without the filter is **lower**. The differences are −0.005 [−0.010, −0.002] at 4.8 s, −0.010
  [−0.018, −0.005] at 8 s and −0.016 [−0.024, −0.011] at 12 s.
- Contacts: <0.2 m +8.0 pts [+5.5, +10.7]; <0.4 m +0.4 pts [−0.0, +0.8].

Per seed (`PR/ethucy/metrics/paired.csv`, filtered − unfiltered):
- ADE 8 s: +0.012 / +0.009 / +0.010 (L1884, L1936, L1988), CI excludes 0 in every seed.
- Contact <0.2 m: −8.6 / −8.0 / −7.3 pts (L1889, L1941, L1993).
- Contact <0.4 m: −0.9 / −0.3 / +0.0 pts (L1890, L1942, L1994), CI excludes 0 only in seed 1.

**Seed counts.** Runs are enumerated in `PR/ethucy/metrics/per_window.csv.gz` (column `seed`) and
`PR/ethucy/trajectories/`. `cmd_sim` runs 5 rollout seeds only for stochastic methods and seed 0 otherwise
(`paper_bench.py:136–137, 215`).

| Closed-loop row (ETH/UCY and STEPS alike) | Training seeds | Rollout seeds | Runs per window |
|---|---|---|---|
| 1 Real data (replay) | – | 1 (deterministic) | 1 |
| 2 CV; 3/4 SFM/ORCA (CV goal); 5/6 SFM†/ORCA† | – (calibrated parameters, deterministic) | 1 (seed 0) | 1 |
| 7 SocialVAE (iter.); 10 SocialVAE (iter.) + soft ORCA | 1 released checkpoint (ETH/UCY: the official checkpoint of each window's LOSO fold; STEPS: a SocialVAE trained on STEPS, `paper_bench.py:116–125`) | 5 (0–4) | 5 |
| 8 STREAM goal-free; 9 STREAM†; 11 STREAM† without filter; abl. STREAM† without RFT | 3 (1, 2, 3; `ep_rft_ts_s{k}` / `ep_rft_tsg_s{k}` / `ep_tsg_pre4_s{k}`; `paper_bench.py:51–53`) | 5 (0–4) each | 15 |

| Open-loop row (Table II) | Training seeds | Samples | Source |
|---|---|---|---|
| STREAM (B = A + LOSO fine-tune) | **4 (42, 1, 2, 3)**. Each seed has its own per-fold LOSO checkpoint (`ep_loso_s{42,1,2,3}/<fold>`). | K = 20 per agent | `EP/ci.csv:L11` (`seeds` = 4); pred files `experiments/forecast_bench/preds/ethucy_*/ep_loso_s*.npz` shape [E, 20, 12, 2] |
| STREAM zero-shot (A) | 4 (42, 1, 2, 3) | K = 20 | `EP/ci.csv:L8` |
| SocialVAE / MoFlow / AgentFormer / Trajectron++ / Social-GAN | 1 official released checkpoint per fold (n = 1) | K = 20 (e.g. `agentformer_official.npz` [24334, 20, 12, 2]; `predict_moflow.py:40` `K = 20`) | `EP/ci.csv:L2–L6` (`seeds` = 1) |
| CV | deterministic | K = 1 | `EP/ci.csv:L7` |

Confirmed. Open-loop STREAM CIs are computed on the per-agent mean over seeds; the seed sd is reported separately
(`protocol.py:1–13, 120–176`).

---

### Q2. Ablations with 95% CIs

The studies have different bases, so compare each Δ only with its own reference.
- S1 = ablation ladder: an ETH/UCY-LOSO decoder on an SSL encoder pretrained on 4 datasets; KL 0.5; seeds 1–3.
- S2 = protocol study: A/B, end-to-end, KL 0.0799.
- S3 = diversity study: B'-like base with SSL encoder, 20-epoch stage A and fixed LOSO configs; closed loop adds
  per-fold RFT and 4× oversampling.
- S4 = `stars_final`: S2 A/B + RFT, closed loop, per-seed CIs only.
- PR = paper runs: the Table I STREAM.

Sources are summarised in `EX/export.md:L41–49`.

| Ablation | Study / base | Setting | Variant | Reference | Δ (variant − ref.) [95% CI] | Paired CI? | Source |
|---|---|---|---|---|---|---|---|
| **ETH/UCY only** (LOSO from scratch, no external data; `ep_scratch`, seeds 0–2) | S2 | open loop, ss ADE 4.8 s | 0.649 [0.607, 0.695] (3 seeds) | B (4 seeds) 0.574 [0.524, 0.645] | scratch − B = +0.075 [+0.045, +0.097] | yes (pooled; seeds not matched) | `EP/ci.csv:L14, L11`; `EP/ci_paired.csv:L9` (B − scratch −0.0748 [−0.0974, −0.0450]) |
| same, seeds 1–3 vs 0–2 | S2 | ss ADE 4.8 s | 0.649 | B 0.577 | B − scratch −0.072 [−0.094, −0.044] | yes | `EP/two_stage_paired.csv:L8` |
| **Frozen STARS encoder** (ladder L4 frozen vs L5 fine-tuned) | S1 | open loop, ss ADE 4.8 s | L4 0.568 ± 0.005 | L5 0.518 ± 0.002 | L5 − L4 = −0.050 [−0.056, −0.041] [computed in EX]; per seed −0.055 / −0.050 / −0.044, each CI excludes 0 | yes | `EX/computed/ladder_paired.csv:L22–L25`; `stars-ablation/results/stars_ablation_2026-11-18/summary.csv:L6–L7` |
| Frozen encoder, S2 two-stage (A' frozen vs A' fine-tuned, seed 1) | S2 | ss ADE 4.8 s | 0.625 | 0.564 | +0.061 [+0.050, +0.072] | yes (n = 1) | `EP/two_stage_paired.csv:L5` |
| **Without node motion features** (E3nf encoder) | S3 | open loop, det. GRU base, ss ADE 4.8 s | 0.480 ± 0.002 | 0.463 ± 0.005 | +0.018 [+0.011, +0.024]; per seed +0.014 / +0.021 / +0.017 | yes | `stars-diversity/results/stars_diversity_2026-11-23/paired.csv:L139` (FDE L140); `summary.csv:L11, L2` |
| Node features with frozen enc. + linear probe (L1 − L0) | S1 | ss ADE 4.8 s | 0.585 | 0.580 | +0.005 [−0.006, +0.018] n.s. | yes [computed in EX] | `EX/computed/ladder_paired.csv:L6` |
| **Without SSL init** (A' SSL-init − A end-to-end, zero-shot) | S2 | ss ADE 4.8 s | A' 0.572 | A 0.581 | −0.009 [−0.014, −0.004]; per seed −0.011 / −0.021 / +0.004 → n.s. by the claim rule | yes | `EP/two_stage_paired.csv:L2`; `EP/two_stage.md:L49` |
| Without SSL init after LOSO (B' − B) | S2 | ss ADE 4.8 s | B' 0.580 | B 0.577 | +0.004 [−0.003, +0.011] n.s. | yes | `EP/two_stage_paired.csv:L3` |
| SSL vs scratch encoder in ladder (L5 − L5 scratch) | S1 | ss ADE 4.8 s | 0.518 | 0.515 | +0.003 [−0.000, +0.007] n.s. | yes [computed in EX] | `EX/computed/ladder_paired.csv:L26` |
| **Linear vs GRU decoder** (linear head − GRU, fine-tuned enc., det.) | S3 | ss ADE 4.8 s | 0.469 ± 0.005 | 0.463 ± 0.005 | +0.006 [−0.000, +0.011] n.s. (seeds −0.003 / +0.014 / +0.007) | yes | `stars-diversity/.../paired.csv:L123` |
| GRU (L4) − linear (L3), frozen enc. | S1 | ss ADE 4.8 s | 0.568 | 0.589 | −0.021 [−0.031, −0.007] | yes [computed in EX] | `EX/computed/ladder_paired.csv:L18` |
| **Deterministic vs CVAE**, open loop (CVAE KL 0.08 − det.) | S3 | ss ADE 4.8 s | CVAE 0.576 ± 0.007 | det. 0.463 ± 0.005 | +0.114 [+0.106, +0.121] (det. better open loop) | yes | `stars-diversity/.../paired.csv:L11`; `summary.csv:L3, L2` |
| CVAE KL 0.5 − det. (L6 − L5) | S1 | ss ADE 4.8 s | 0.523 | 0.518 | +0.005 [−0.000, +0.009] n.s. | yes [computed in EX] | `EX/computed/ladder_paired.csv:L30` |
| **Deterministic vs CVAE, closed loop with RFT** (CVAE KL 0.03 + RFT − det. + RFT; 4× oversampling) | S3 closed loop, 549 windows, 3 seeds × 5 rollouts | ADE 4.8 / 8 / 12 s | 0.506 [0.478, 0.535] / 0.973 [0.901, 1.045] / 1.600 [1.461, 1.722] | 0.549 [0.519, 0.578] / 1.048 [0.976, 1.118] / 1.713 [1.573, 1.841] | −0.042 [−0.051, −0.034] / −0.075 [−0.092, −0.057] / −0.113 [−0.148, −0.079]; 12 s seeds disagree (+0.004 / −0.338 / −0.004) | yes (pooled; per-seed from 3-dp values) | `stars-diversity/.../closed_loop/metrics/family.csv:L6, L10, L22, L46, L50, L62, L86, L90, L102` |
| **Without RFT, Table I base** (STREAM† − STREAM† without RFT) | PR, ETH/UCY closed loop | ADE 4.8 / 8 / 12 s | 0.419 / 0.718 / 1.047 | 0.518 [0.487, 0.550] / 0.976 [0.905, 1.056] / 1.530 [1.403, 1.676] | −0.098 [−0.107, −0.088] / −0.258 [−0.284, −0.230] / −0.483 [−0.531, −0.427] [computed, pooled]; per seed at 8 s −0.237 / −0.256 / −0.281, all CIs exclude 0 | yes | `PR/tables/table3_ethucy_main.md` row abl.; `PR/ethucy/metrics/paired.csv:L2030–L2154`; `LA/pooled_paired.csv` |
| same, contacts @8 s | PR | <0.2 / <0.4 m (%) | 0.0 / 19.8 | 0.0 [0.0, 0.0] / 24.6 [19.8, 29.0] | <0.4 m: −4.7 pts [−6.2, −3.1] [computed]; seeds −4.4 / −3.8 / −5.9 | yes | `PR/ethucy/metrics/paired.csv:L2046, L2098, L2150` |
| same, held-out STEPS | PR, STEPS | ADE 4.8 / 8 / 12 s | 0.097 / 0.124 / 0.144 | 0.106 / 0.137 / 0.162 | −0.009 [−0.011, −0.007] / −0.013 [−0.016, −0.010] / −0.018 [−0.023, −0.014] [computed] | yes | `LA/pooled_paired.csv` |
| Without RFT, S4 (A+RFT − A, goal-free, end-to-end, no filter) | S4 closed loop | ADE 4.8 / 8 / 12 s | 0.496 ± 0.007 / 0.882 ± 0.008 / 1.347 ± 0.009 | 0.553 ± 0.006 / 0.988 ± 0.019 / 1.479 ± 0.022 | −0.056 / −0.106 / −0.132; per-seed CIs only, e.g. 8 s [−0.132, −0.096] [−0.108, −0.065] [−0.138, −0.090] | per-seed only (no pooled CI) | `EX/export.md:L77–80`; `stars-final/results/stars_final_2026-11-24/paired_3seed.csv:L7–L9` |
| B+RFT − B (S4) | S4 | ADE 4.8 / 8 / 12 s | 0.493 / 0.959 / 1.607 | 0.685 / 1.452 / 2.550 | −0.192 / −0.493 / −0.944 (each seed CI excludes 0) | per-seed only | `EX/export.md:L81–84`; `paired_3seed.csv:L77–L79` |

Notes:
- `EX/export.md:L454` (caveat 1) prints the L5 − L4 CI as [−0.056, −0.042]. The full-precision upper bound is
  −0.04150 (`ladder_paired.csv:L22`), which rounds to **−0.041**, as in `export.md:L64`.
- The S3 closed loop has no <0.4 m contact rate with groups excluded.

---

### Q3. Held-out STEPS closed loop

600 windows from the 20 STEPS test-split recordings. Scored agents: 7,080 / 6,649 / 6,287 at 4.8 / 8 / 12 s.
Values are from `PR/steps/metrics/stats.csv` (lines in brackets after each row).

| Method | ADE 4.8 s | ADE 8 s | ADE 12 s | contact <0.2 m @8 s (%) | contact <0.4 m @8 s (%) | stats.csv lines |
|---|---|---|---|---|---|---|
| Replay (real) | 0 (ref.) | 0 | 0 | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | L4, L20, L36, L22, L23 |
| CV | 0.253 [0.241, 0.264] | 0.385 [0.367, 0.405] | 0.540 [0.511, 0.571] | 2.9 [2.3, 3.6] | 6.2 [5.4, 7.1] | L86, L102, L118, L104, L105 |
| SFM† | 0.219 [0.209, 0.231] | 0.290 [0.275, 0.306] | 0.349 [0.330, 0.371] | 0.0 [0.0, 0.1] | 1.0 [0.6, 1.4] | L168, L184, L200, L186, L187 |
| ORCA† | 0.177 [0.166, 0.190] | 0.236 [0.221, 0.254] | 0.289 [0.270, 0.312] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | L250, L266, L282, L268, L269 |
| SocialVAE (iter.; trained on STEPS) | 0.206 [0.195, 0.219] | 0.339 [0.320, 0.359] | 0.536 [0.506, 0.566] | 2.4 [2.1, 2.7] | 5.9 [5.4, 6.4] | L496, L512, L528, L514, L515 |
| STREAM† | 0.097 [0.090, 0.105] | 0.124 [0.113, 0.135] | 0.144 [0.131, 0.158] | 0.0 [0.0, 0.0] | 0.3 [0.1, 0.5] | L660, L676, L692, L678, L679 |

Paired differences [computed] (`LA/pooled_paired.csv`):
- STREAM† − ORCA†: ADE −0.080 [−0.087, −0.073] / −0.112 [−0.124, −0.102] / −0.145 [−0.160, −0.132] at
  4.8 / 8 / 12 s. The CI excludes 0 in each seed (`PR/steps/metrics/paired.csv:L158–L282`).
- STREAM† − real: contact <0.4 m −0.1 pts [−0.3, +0.1].

**Sentences:**
1. On the 600 held-out STEPS test windows, STREAM† has the lowest closed-loop ADE at every horizon: 0.124 m
   [0.113, 0.135] at 8 s vs 0.236 [0.221, 0.254] for ORCA† and 0.339 [0.320, 0.359] for SocialVAE. Its paired
   difference to ORCA† is −0.112 m [−0.124, −0.102] at 8 s.
2. Its 8 s contact rates (0.0% < 0.2 m, 0.3% [0.1, 0.5] < 0.4 m) match the recorded 0.1% / 0.4%. CV and SocialVAE
   produce 2.4–2.9% < 0.2 m and 5.9–6.2% < 0.4 m.

Caveat: STEPS is in-domain for STREAM (other recordings of the same atrium in training). SocialVAE is trained on STEPS
too. SFM/ORCA are calibrated on ETH/UCY calibration recordings.

---

### Q4. Per-scene ETH/UCY closed-loop ADE [computed]

**Method.**
- Data: `LA/per_scene.csv`, from `PR/ethucy/metrics/per_window.csv.gz`.
- Metric: micro ADE over scored agents per scene. For STREAM the per-window sums are averaged over 3 training
  × 5 rollout seeds (`paper_bench.expected`).
- CIs: the same block bootstrap as Table I (50-step blocks, 2,000 reps), restricted to that scene.
- Paired CIs: STREAM† (3 seeds pooled) − baseline, the same draws. Per-seed CIs are in `per_scene.csv`.
- Check: the scene counts sum to the table totals (549 windows; 2,460 / 1,749 scored agents).

| Scene (windows; scored @8 s / @12 s) | ORCA† 8 s | SFM† 8 s | SocialVAE 8 s | **STREAM† 8 s** | ORCA† 12 s | SFM† 12 s | SocialVAE 12 s | **STREAM† 12 s** |
|---|---|---|---|---|---|---|---|---|
| eth (144; 75 / 40) | 0.927 [0.573, 1.544] | 0.862 [0.565, 1.370] | 1.218 [0.916, 1.495] | **0.611** [0.464, 0.802] | 1.426 [0.593, 2.802] | 1.348 [0.585, 2.552] | 1.604 [1.110, 2.111] | **0.914** [0.563, 1.310] |
| hotel (117; 62 / 39) | 0.160 [0.088, 0.235] | 0.214 [0.125, 0.290] | 0.525 [0.346, 0.696] | **0.132** [0.078, 0.187] | 0.152 [0.064, 0.187] | 0.212 [0.083, 0.268] | 0.677 [0.431, 0.987] | **0.137** [0.058, 0.198] |
| univ (97; 1801 / 1305) | 0.996 [0.901, 1.111] | 1.068 [0.976, 1.176] | 1.233 [1.130, 1.350] | **0.792** [0.715, 0.880] | 1.393 [1.250, 1.585] | 1.507 [1.358, 1.697] | 1.882 [1.725, 2.078] | **1.177** [1.053, 1.341] |
| zara1 (87; 107 / 43) | 0.979 [0.825, 1.202] | 0.920 [0.773, 1.124] | 1.362 [1.237, 1.511] | **0.842** [0.668, 1.088] | 1.622 [1.185, 2.422] | **1.596** [1.172, 2.371] | 2.546 [2.045, 3.395] | 1.637 [1.062, 2.706] |
| zara2 (104; 415 / 322) | 0.547 [0.416, 0.690] | 0.677 [0.566, 0.791] | 0.721 [0.594, 0.860] | **0.471** [0.373, 0.584] | 0.652 [0.480, 0.851] | 0.841 [0.698, 1.000] | 0.917 [0.751, 1.110] | **0.568** [0.433, 0.738] |

| Scene | STREAM† − ORCA† 8 s [CI] | STREAM† − ORCA† 12 s [CI] |
|---|---|---|
| eth | **−0.316 [−0.813, −0.043]** | −0.512 [−1.571, +0.066] |
| hotel | −0.029 [−0.060, +0.003] (only seed 3 excludes 0) | −0.015 [−0.048, +0.028] |
| univ | **−0.204 [−0.242, −0.171]** | **−0.216 [−0.268, −0.171]** |
| zara1 | **−0.137 [−0.260, −0.023]** | +0.015 [−0.412, +0.594] |
| zara2 | **−0.076 [−0.135, −0.024]** | **−0.083 [−0.160, −0.017]** |

**Counts.**
- STREAM† has the lowest ADE of the four methods on **5/5 scenes at 8 s** and on **4/5 at 12 s**. On zara1 at 12 s,
  SFM† 1.596 and ORCA† 1.622 are below STREAM† 1.637, all with wide, overlapping CIs; only 43 agents are scored there.
- The paired CI vs ORCA† excludes 0 on **4/5 scenes at 8 s** (all except hotel) and on **2/5 at 12 s** (univ, zara2).
  In each of those cases all 3 per-seed CIs also exclude 0.
- univ holds 73% of the 8 s scored agents, so it dominates the pooled Table I numbers. eth and zara1 have few scored
  agents at 12 s (40 and 43).

---

### Q5. Training datasets of STREAM (STEPS, PTDPES, MADRAS, Grand Central)

From `EX/export.md:L413–420`. Hours come from `paper/stats/*_paper_stats.json`, tracks and windows from the split
manifests.

| | STEPS | PTDPES | MADRAS | Grand Central |
|---|---|---|---|---|
| Recording duration (h) | 31.870 (converted; 32.8 h raw release) | 184.889 | 0.439 | 1.333 |
| Tracks (distinct ids) | 25,997 (16,844 usable) | 344,056 (203,230 usable) | 7,010 (5,003 usable) | 17,862 (13,867 usable) |
| Tracks train / val / test | 20,517 / 2,770 / 2,710 | 250,295 / 47,023 / 46,738 | 6,060 / 673 / 277 | 17,862 (temporal 40/10/50 % split) |
| Dense per-target forecast windows, train (manifest) | 2,830,340 | 11,005,582 | 150,908 | 195,598 |
| **STARS-MA scene windows actually used for training** | 76,675 | 90,972 | 3,110 | 4,781 |

**Confirmation from the STREAM† pretraining log** (`stars-final/experiments/stars_ma/runs/ep_tsg_pre4_s1/training.log:L4`):
- `"n_train_windows": 175538`, `"n_val_windows": 19622`, `"n_train_nodes": 5486390`,
  `train_windows_per_dataset = {grand_central: 4781, madras: 3110, ptdpes: 90972, steps: 76675}`.
- The same 175,538 appears in `ep_ts_pre4_s1`, `ep_tsg_pre4_s2/s3`, `ep_pre4_s1` and the RFT runs.

These are **multi-agent scene windows**: one graph per distinct (dataset, recording, start_step) window. They are not
per-agent windows.
- `windows="unique"` keeps the first sample of each scene window (`src/baselines/stars_ma_data.py:1–13, 43–51`;
  `stars_ma_batch.py:196–206`; `train_stars_ma.py:347, 877`).
- Every node of the graph is forecast and supervised.
- That gives 5,486,390 nodes in 175,538 windows, about 31 agents per window.
- `L5`: `targets.count = 175538` = one benchmark target per window.

---

## PART 2

### Q6. Open-loop table (Table II) audit

**Contact code.**
- `forecast_bench/protocol.py:53–65` (`per_agent`) calls `metrics._proximity` (`metrics.py:54–75`).
- For each scored agent and each sample k, it takes the closest approach over the 12 predicted steps (4.8 s) to
  **every other scored agent's *prediction* in the same sample index k, at the same step**. It does not compare
  against ground-truth neighbours.
- Pairs that are an observed walking group are excluded: within 1 m and velocities within 0.3 m/s at the last
  observed step (`metrics.py:39–43, 74`).
- The thresholds are strict: `< 0.2` and `< 0.4` (`protocol.py:62–63`).
- The rate is the share of (agent, sample) pairs. Agents alone in their window are NaN and skipped.
- Fold value = micro over the fold's agents. The table value is the **unweighted mean of the 5 folds**
  (`protocol.py:142–151`). For example, SocialVAE: (2.9 + 1.6 + 15.0 + 3.3 + 4.3) / 5 = 5.4.
- The ground-truth row applies the same code to the recorded futures (`EX/computed/gt_contacts_protocol_def.csv:L2–L7`).
- For Trajectron++, samples are independent per agent (`predict_trajectron.py:25–26`), so "same sample" is not a
  joint scene sample for that model.

**Why ground truth is 0.2 / 3.3% in Table II but 1.2 / 15.6% in Table I.** The main reason is aggregation (macro vs
micro), not the definition.

| | Table II (open loop) | Table I (closed loop) |
|---|---|---|
| Code | `protocol.per_agent` | `realism/metrics.py:69–78` (`contacts`), called from `window_metrics` (`:93–107`) |
| Horizon | 4.8 s (12 steps) | 8 s (20 steps) |
| Pairs | scored agents vs other scored agents' same-sample predictions | scored agents (at 8 s) vs other **scored** agents' simulated positions. `pred[s]` is passed, so unscored context agents are not counted, although the README says "another simulated agent". |
| Windows / agents | Social-GAN/SocialVAE `test` files; agents with full 8 + 12 steps (364 / 1197 / 24334 / 2356 / 5910) | realism windows (stride 10 over whole recordings); agents scored at 8 s (75 / 62 / 1801 / 107 / 415) |
| Aggregation | 5-fold macro mean | micro over all scored agents (univ = 73%) |

GT per scene:
- Table II, <0.2 / <0.4 m: eth 0 / 0, hotel 0 / 0.4, univ 1.05 / 14.5, zara1 0 / 0.4, zara2 0 / 1.4.
- Table I [computed] (`LA/gt_contacts_by_scene.csv`), at 8 s: univ 1.61 / 20.8, hotel 0 / 3.2, zara2 0 / 1.9, eth and
  zara1 0 / 0. At 4.8 s: univ 1.25 / 15.5.
- Taking the closed-loop GT at 4.8 s as a 5-scene macro mean gives **0.25 / 3.96%**, close to Table II's 0.2 / 3.3.
- Taking it as a micro mean at 8 s gives 1.2 / 15.6%.
- The rest of the gap comes from different windows and agent sets, and from the longer horizon (micro 4.8 s:
  0.85 / 10.9%).

**Why the learned baselines all sit near 5.5 / 12.7%.** It is mostly univ density, but not only that.
- Per fold (`EP/ci.csv:L2–L7`), contact <0.2 m in % (eth / hotel / univ / zara1 / zara2):

  | Model | eth | hotel | univ | zara1 | zara2 |
  |---|---|---|---|---|---|
  | SocialVAE | 2.9 | 1.6 | 15.0 | 3.3 | 4.3 |
  | MoFlow | 2.5 | 2.1 | 13.7 | 2.4 | 3.7 |
  | AgentFormer | 4.3 | 1.6 | 15.2 | 2.0 | 4.4 |
  | Trajectron++ | 2.3 | 1.9 | 15.3 | 3.5 | 4.5 |
  | Social-GAN | 2.7 | 2.0 | 15.7 | 2.7 | 4.3 |
  | CV | 1.1 | 2.0 | 13.4 | 2.3 | 3.8 |

- univ is 13.7–15.7% (<0.2) and 31.9–35.1% (<0.4) for every baseline. That is **52–57% of each 5-fold mean**.
- The non-univ mean is still 2.7–3.1% (<0.2) and 6.8–7.8% (<0.4). Ground truth on those scenes is 0% (<0.2) and
  0–1.4% (<0.4).
- Even non-interactive CV reaches 4.5 / 11.2%.
- STREAM B is 4.1 / 10.2% (eth / hotel / univ / zara1 / zara2 <0.2 m: 2.1 / 0.8 / 13.3 / 1.4 / 2.9; `EP/ci.csv:L11`).
  Its univ rate is CV-like (13.3 vs 13.4).
- CV has no interaction model yet comes within 1 point of the learned baselines. So the shared level is driven by
  scene density (mostly univ), not by model-specific behaviour.

**ADE_ML** (`EX/computed/ml_baselines.csv`; code in `stars-ethucy-protocol/src/forecast_bench/predict_ml.py`).
- **Social-GAN:** zero generator noise passed via `user_noise` (`predict_ml.py:19, 40–62`: `noise = torch.zeros(...)`
  at L54, `generator(..., user_noise=noise)` at L59; upstream `sgan/models.py:466–467`).
  ADE_ML 0.668 [0.631, 0.702].
- **MoFlow:** `torch.randn` is patched to zeros, so the initial flow noise is 0 (`_zero_randn`, `predict_ml.py:138–145`).
  Of the K = 20 heads, the one with the highest `pred_score` logit is kept (`:147–165`, `argmax` at L157; docstring
  L21–23; upstream `flow_matching.py:285, 427–437`). ADE_ML 0.574 [0.533, 0.626].

**Trajectron++ "observed-only inputs."**
- The released weights were trained on features from `np.gradient` over whole tracks. That is a central difference,
  so the current-step velocity and acceleration used x[t+1] and x[t+2] (future leakage).
- Our adapter keeps `np.gradient` but applies it to the **8 observed steps only**: the last step becomes a one-sided
  backward difference. The relevant lines are `predict_trajectron.py:19–26` (docstring), `:50–56` (`derivative_of`)
  and `:78–93`. In `window_scene`, `x = obs[j, first:]` and v/a = `derivative_of` of the observed run.

**Which STREAM checkpoints Table II uses.**
- A = `ep_pre4_s{42,1,2,3}/checkpoints/best.pt` (`predict.py:40, 49–50`): pretrained on the 4 datasets, 60 epochs,
  goal-free, no RFT.
- **A is end to end:** `encoder_mode: "scratch"`, `encoder_checkpoint: null`
  (`stars-ethucy-protocol/experiments/stars_ma/runs/ep_pre4_s1/config.json`). It has no SSL encoder.
- B = `experiments/forecast_bench/loso/ep_loso_s{seed}/<fold>/best.pt` (`predict.py:55`): A fine-tuned per fold on
  the other 4 scenes' `train` files.
- B's sweep was 12 configs: LR {3e-5, 1e-4, 3e-4} × encoder-LR mult {1, 0.1} × {10, 30} epochs.
- The selected config per (run, fold) is `idxmin` of val minADE20 on the fold's val files (`protocol.py:32–50`, L40;
  `EP/README.md` "Protocols"). **Confirmed.**
- **These are not the Table I STREAM models.** Table I uses the SSL two-stage encoder (`E3_s{k}_long`, fine-tuned)
  + RFT (`ep_rft_ts_s{k}` / `ep_rft_tsg_s{k}`).
- An open-loop scoring of the Table I models exists in `PR/openloop/openloop.md`. STREAM goal-free (no oversampling):
  ss ADE 4.8 s 0.564 ± 0.007. The two-stage B' (`ep_loso_ts`, 3 seeds) is 0.580, n.s. vs B (`EP/two_stage_paired.csv:L3`).

---

### Q7. Window selection and the scoring rule (closed loop)

**Windows** (`src/simplenavsim/realism/data.py:98–124`; `paper_bench.py:75–91`).
- Scenes: eth = seq_eth, hotel = seq_hotel, univ = students001 + students003, zara1 = crowds_zara01,
  zara2 = crowds_zara02 (`data.py:30–31`).
- These are the **whole converted 2.5 Hz recordings**, not the Social-GAN `test` files.
- A window starts every **stride = 10 steps (4 s)** from the first recorded step. `t0 = start + 7` (8 observed steps).
- **Cohort:** every track with a recorded point exactly at `t0` (`:105`). There is **no history requirement** for
  simulation: missing history steps are masked, and `pad` fills them with the current position (`sim.py:99`).
- Simulated length: `min(MAX_STEPS, last_step − t0)`, with `MAX_STEPS` set to 50 (20 s) in `paper_bench.py:41`.
  Windows with fewer than 5 steps left are dropped.
- Tracks that enter after `t0` are not simulated (fixed cohort).
- Goal = the track's last recorded position in the recording (`:115`).
- Result: 549 windows (eth 144, hotel 117, univ 97, zara1 87, zara2 104); 6,828 cohort agents
  (`PR/ethucy/metrics/counts.csv`).

**Scoring.** `Window.scored(H)` (`data.py:69–73`) requires:
- all 8 history steps;
- a recorded future continuous through `t0 + H`;
- `end_step > t0 + H`, i.e. the track continues past the horizon.

Consequences:
- Shorter tracks are simulated as context agents for the whole window but not scored at longer horizons. Scored
  agents: 3,424 / 2,460 / 1,749 / 1,327 / 1,047 at 4.8 / 8 / 12 / 16 / 20 s.
- Contacts at H use only agents scored at H (`metrics.py:103`).
- Goal-reached uses agents with full history whose track ends strictly inside the simulated window and not at the
  recording end (`paper_bench.py:248`).

**When a pedestrian reaches its endpoint or its track ends in † rollouts.** No agent is ever removed. All cohort
agents are simulated for all `w.steps` steps (`paper_bench.py:204–206`; `sim.py:279–343`).
- **SFM† / ORCA†:** the preferred velocity is `_toward(goal)`, which slows so as not to overshoot and is **0 within
  `ARRIVAL` = 0.3 m** (`sim.py:68, 115–120, 160, 187`). These agents stop at the goal and stay there as stationary
  obstacles that others still avoid.
- **STREAM†** (`ep_rft_tsg`): the goal is a decoder input with validity flag 1 at every step (`sim.py:291–292`).
  There is no stop rule and no goal-steering adapter: `goal_weight` = 0, because `paper_bench` never calls
  `with_goal`. The agent keeps executing its own forecasts, so whether it stops at the goal is learned behaviour.
- **STREAM goal-free and CV:** keep walking on their forecasts / constant velocity.
- Agents with fewer than 2 valid observed points are not graph nodes and stand still until they have 2 points
  (`sim.py:282, 287`).
- In the replay row, positions after the real track end are NaN and never count as contacts.

---

### Q8. Method facts

| Item | Fact | Source |
|---|---|---|
| Encoder init (Table I STREAM) | Two-stage. The SSL STARS encoder `stars-ablation/experiments/stars_ablation/ssl/E3_s{k}_long/checkpoints/best.pt` is loaded with `encoder_mode: "finetune"` (seed k = 1, 2, 3), then the forecaster is trained 60 epochs (KL 0.0799, kNN 24 / 10 m). RFT follows: `ep_rft_ts(g)_s{k}`, `init_checkpoint` = `ep_ts(g)_pre4_s{k}`, 12 epochs, `rft_steps` 12, `rft_rho` 0.8. | `experiments/stars_ma/runs/ep_tsg_pre4_s{1,2,3}/config.json`, `ep_ts_pre4_s1/config.json`, `ep_rft_tsg_s1/config.json`; `ep_tsg_pre4_s1/training.log:L6` ("phase-1 encoder loaded", mode finetune) |
| Goal training detail (†) | `goal: true`, `goal_beyond_horizon: false`, so training goals may lie inside the 12-step window. Log: `goal_valid` 1.0; `track_ends_in_future` 12.5% of nodes, 1.7% of targets. | `ep_tsg_pre4_s1/config.json`; `training.log:L5` |
| "Deterministic mean embedding" | `decoder_recipe.representation = "mu"`: the decoder reads the encoder's posterior mean `out["mu"]`, not a sample. | `src/baselines/stars_ma_model.py:56` (default), `:563–570` (`encode`, L566), `:529` (dim) |
| Nodes | One node per pedestrian visible at the last observed step and seen ≥ 2 times in the 8-step window (`MIN_HISTORY_POINTS` = 2). Each node carries its own 8-step sequence of `[x, y, vx, vy, speed, cos Δθ, sin Δθ]` in its local frame. Edges: SE(2) features, kNN-24 within 10 m. | `stars_ma_graph.py:1–24` (docstring), `:105–114` (`node_features`); `stars_data.py:24` |
| Heading of stationary agents | Per step, θ = angle of the last displacement with \|dx\| + \|dy\| > 1e-8. With `backfill=True`, steps before the first movement take that movement's angle. An agent that **never moves keeps θ = 0**, the scene x axis, so its local frame is the scene axis. | `stars_ma_graph.py:36, 73–97` |
| Latent noise correlation | ε_t = ρ ε_{t−1} + √(1−ρ²) n_t, ρ = 0.8 (`intent_correlation`), redrawn at every 0.4 s re-forecast; z = μ + σ ε. The same AR(1) is used in RFT. | Simulator: `realism/sim.py:199, 276–281, 322–323`. RFT: `stars_ma_model.py:696–726` (L726), `train_stars_ma.py:238` (`--rft-rho` 0.8) |
| Soft ORCA filter | Spec `{"kind": "orca", "subgoal": 1, "radius": 0.15, "gap": 0.4}`. Preferred velocity = STREAM's next step / 0.4 s. Proposed next positions `pos + pref·0.4` are compared **centre to centre**; an agent is ORCA-corrected only if another agent's proposed position is within 0.4 m (the "free" mask is decided once per step). Free agents execute their preferred velocity exactly. Corrected agents are solved by ORCA with radius 0.15 m (pairwise 0.30 m), so executed contacts < 0.2 m are 0 by construction. Time horizon 5.0 s, neighbour distance 5.0 m, 10 neighbours, no obstacles. Max speed for corrected agents is max(1.3 × mean observed speed ≥ 0.5, ‖pref‖). 4 × 0.1 s substeps. | `hybrid.py:96–112` (gap logic L101–110); `calibration.json` `hybrid.orcas`, `orca`; `sim.py:70, 168, 346–353` |
| Soft filter calibration | On the ETH/UCY calibration recordings crowds_zara03, arxiepiskopi1 and uni_examples (152 windows; never test scenes). Base: **STARS A seed 1** (end to end, goal-free; not STREAM), rollout seeds 0–1. Grid: radius {0.05, 0.075, 0.1, 0.125, 0.15, 0.2} × gap {none, 0.4, 0.6, 1.0}. Rule: admissible if ADE 8 s ≤ hard filter + 0.01; then minimum \|contact<0.4 − recorded\|; ties within 1 pt ranked by NN-distance W1. Chosen (0.15, 0.4): ADE 8 s 1.216, contact <0.2 / <0.4 = 0 / 7.7% vs recorded 5.1%; hard filter 1.231, 0 / 0%. | `simplenavsim/scripts/ethucy_benchmark.py:214–267`; `stars_final_2026-11-24/calibration/calibration.json` `soft_grid` |
| SFM / ORCA baseline calibration | Same 3 recordings (152 windows). Grid search minimising **micro ADE at 8 s** (seed 0). SFM grid: ped_strength {1, 2.1, 4} × ped_range {0.2, 0.3, 0.5} × tau {0.5, 1}. ORCA grid: time_horizon {1, 2, 5} × neighbor_dist {3, 5, 10} × radius {0.2, 0.3}. Chosen SFM: 1.0 / 0.2 / 1.0. Chosen ORCA: 5.0 / 5.0 / 0.2 (ADE 8 s 1.1656). Desired speed = mean observed speed; max speed 1.3× (≥ 0.5 m/s); goal = track end (†) or the CV point after 12 s. | `ethucy_benchmark.py:102–105, 315–350`; `calibration.json` `sfm`, `orca`, `grid`; `hybrid.py:164–168` |
| % agent-steps modified by the filter | `PR/diagnostics/filter_diagnostics.csv` measures **STREAM† only** (`stream_goal`, model seeds 1–3, rollout seed 0). It covers the **whole window up to 20 s** (`D.MAX_STEPS` = 50, set on import of `paper_bench`; `paper_diag.py:39, 45–57`), all cohort agents, and counts a step as modified if \|executed − proposed\| > 1 mm. Soft filter: ETH/UCY 9.6 / 11.2 / 11.5% (L2, L4, L6; mean 10.7%), mean correction 0.021–0.024 m; STEPS 1.2 / 2.2 / 3.1% (L8, L10, L12). Hard filter: ETH/UCY 25.5–28.5%. Another agent is computing the 8 s / goal-free version; it is not duplicated here. | as stated |
| Probe definitions | Target = one moving scored pedestrian (speed ≥ 0.6 m/s, recorded over 12 s). The perturbed scene replaces another cohort member by a scripted agent; the unperturbed scene uses the same seed and batch layout. **reacted** = there is some t ≤ 12 s with \|x_pert(t) − x_unpert(t)\| > 0.2 m (target's two rollouts). **lateral_dev** = max_t \|(x_pert(t) − x_unpert(t)) · n\| in m, with n the unit normal to the target's last observed heading. collision = min distance to the scripted agent < 0.4 m. Per scene, STREAM is averaged over model seeds 1–3 (rollout seed 0). CIs: i.i.d. bootstrap over the 100 scenes (60 ETH/UCY + 40 STEPS), 2,000 reps. `head_on`: scripted agent starts 8 m ahead and walks at 1.3 m/s toward the target. | `simplenavsim/scripts/paper_probe.py:1–25, 77–78, 187–202` (reacted L193/L201, lateral L200), `:205–231` |

**Probe, `head_on`** (`PR/probe/probe_summary.csv`, 100 scenes each):

| Model | csv line | reacted (%) [95% CI] | lateral_dev (m) [CI] | collision < 0.4 m (%) [CI] | clearance (m) [CI] | mean onset (s) |
|---|---|---|---|---|---|---|
| Replay | L2 | 0.0 [0.0, 0.0] (by construction) | 0.000 [0.000, 0.000] | 46.0 [36.0, 56.0] | 0.643 [0.531, 0.768] | – |
| SFM† | L3 | 42.0 [33.0, 51.0] | 0.183 [0.141, 0.226] | 30.0 [21.0, 39.0] | 0.997 [0.845, 1.166] | 6.05 |
| ORCA† | L4 | 36.0 [27.0, 45.0] | 0.220 [0.152, 0.298] | 1.0 [0.0, 3.0] | 1.103 [0.936, 1.287] | 4.24 |
| STREAM† (soft filter) | L5 | 54.3 [47.0, 61.3] | 0.198 [0.165, 0.233] | 38.3 [30.0, 46.3] | 0.626 [0.544, 0.714] | 5.34 |
| STREAM† without filter | L6 | 41.7 [34.0, 49.3] | 0.152 [0.120, 0.186] | 38.0 [29.7, 46.3] | 0.628 [0.542, 0.719] | 5.51 |

---

## Inconsistencies found

1. `PR/README.md` says contacts are counted against "another simulated agent". The code counts only other agents
   **scored at that horizon**: `metrics.window_metrics` passes `pred[s]` to `contacts` (`realism/metrics.py:96, 103`).
2. Table II's STREAM (protocol B, end-to-end `ep_pre4` + LOSO, no SSL, no RFT, goal-free) is a different model from
   Table I's STREAM (SSL two-stage + RFT). The paper text should not describe them as one model.
3. `EX/export.md:L454` prints L5 − L4 as [−0.056, −0.042]. The source value rounds to −0.041 (`ladder_paired.csv:L22`).
4. The soft filter was calibrated with STARS A seed 1, not with STREAM (`calibration.json` `soft_grid.base`).
