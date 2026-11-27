# Paper export for the RSS Stage-1 extended abstract (STREAM), 2026-11-27

Branch `stars-final`. **No training and no simulation.** Every number comes from an existing result file, with two
exceptions computed here from **saved prediction files** using the repository's unchanged scoring code on the login
node (CPU). They are marked **[computed]** wherever they appear:
1. paired CIs for the ablation ladder (the ladder results had seed std only);
2. ground-truth contact rates under the Table-2 contact definition, and open-loop paired CIs for the STEPS-only diffusion rows.

The script is `scripts/compute_missing.py` and its outputs are in `computed/`. `scripts/build_export.py` reads every
source, writes `tables/*.md|tex`, and logs each value with its source file and line in `provenance.csv`.
`export.md` is generated from `scripts/export_template.md`.

This package extends `../paper_prelim_2026-11-27/`, whose `inconsistencies.md` and `claims.md` still apply.
Paths are relative to `/scratch/09865/mmunje/` unless absolute. Source keys:

| Key | File |
|---|---|
| ABL_S | `stars-ablation/results/stars_ablation_2026-11-18/summary.csv` |
| ABL_R | `stars-ablation/results/stars_ablation_2026-11-18/README.md` |
| LAD_P | `stars-final/results/paper_export_2026-11-27/computed/ladder_paired.csv` (computed here) |
| DIFF_P | `stars-final/results/paper_export_2026-11-27/computed/diffusion_paired.csv` (computed here) |
| GT_C | `stars-final/results/paper_export_2026-11-27/computed/gt_contacts_protocol_def.csv` (computed here) |
| PROT_P | `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/primary.csv` |
| PROT_PF | `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/primary_per_fold.csv` |
| PROT_CI | `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/ci.csv` |
| PROT_CIP | `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/ci_paired.csv` |
| PROT_TS | `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/two_stage_paired.csv` |
| PROT_TSMD | `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/two_stage.md` |
| DIV_S | `stars-diversity/results/stars_diversity_2026-11-23/summary.csv` |
| DIV_P | `stars-diversity/results/stars_diversity_2026-11-23/paired.csv` |
| DIV_R | `stars-diversity/results/stars_diversity_2026-11-23/README.md` |
| DIV_F | `stars-diversity/results/stars_diversity_2026-11-23/closed_loop/metrics/family.csv` |
| FIN_S | `stars-final/results/stars_final_2026-11-24/closed_loop_summary.csv` |
| FIN_P | `stars-final/results/stars_final_2026-11-24/paired_3seed.csv` |
| IMPR_AGG | `stars-improve/results/ethucy_2026-11-16_improved/metrics/aggregate.csv` |
| BENCH_CL | `stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol/closed_loop_metrics.csv` |

**Formatting.** ADE/FDE/W1 have 3 decimals (m) and percentages 1 decimal. Each value is rounded once, from the source's
full precision (CSV cells). Mean ± sd is over seeds, using the sample sd (ddof 1), as the sources do. CIs are 95%.

**Studies (bases) used below. Rows from different studies are not strictly comparable.**

| Key | Study | Base | Seeds |
|---|---|---|---|
| S1 | ablation ladder, `stars-ablation/results/stars_ablation_2026-11-18` | decoder trained on ETH/UCY LOSO data only, on a STARS SSL encoder pretrained on STEPS/PTDPES/MADRAS/Grand Central; CVAE KL 0.5 | 1–3 |
| S2 | protocol study, `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18` | STARS-MA trained end to end on the 4 datasets (60 epochs, CVAE KL 0.0799) = A; B = A + LOSO fine-tune (configs selected on val minADE20); A'/B' = SSL-initialised | A, B: 42, 1, 2, 3; others 1–3 / 0–2 |
| S3 | diversity study, `stars-diversity/results/stars_diversity_2026-11-23` | B'-like: SSL encoder, **20-epoch** stage A, fixed LOSO configs, selection on val single-sample ADE; closed loop with per-fold RFT and 4× oversampling | 1–3 |
| S4 | `stars-final/results/stars_final_2026-11-24` | S2's A/B checkpoints (+ RFT), closed loop in the ETH/UCY realism simulator, 549 windows, 5 rollouts per seed | 1–3 |
| STEPS-only | `ethucy_2026-11-16_improved` / benchmark 11-19 | older STEPS-only STARS-MA (`cvae_kl01_finetune` lineage), zero-shot | n = 1 |

---

## Table 1: core ablation (ETH/UCY LOSO)

`tables/table1_core_ablation.{md,tex}`. Each row pairs a variant with its own reference inside one study.

| # | Row (change) | Source study / base | n | Metric | Variant | Reference | Δ (variant − ref.) | 95% CI of Δ | Per-seed Δ (per-seed 95% CI) | Verdict | Sources |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Original STARS (frozen SSL enc. + single-target linear probe) [L0] vs CV | S1 | 3 | ss ADE 4.8 s (m) | 0.580 ± 0.008 | 0.534 | +0.046 | [+0.026, +0.066] [computed] | +0.044 +0.054 +0.039 ([+0.023, +0.066] [+0.036, +0.074] [+0.019, +0.060]) | sig. (pooled CI excl. 0, seeds agree; CI excl. 0 in each seed) | ABL_S:2,12; LAD_P:2,3,4,5 |
| 1 | Original STARS (frozen SSL enc. + single-target linear probe) [L0] vs CV | S1 | 3 | ss FDE 4.8 s (m) | 1.219 ± 0.022 | 1.148 | +0.072 | [+0.015, +0.125] [computed] | +0.066 +0.096 +0.053 ([+0.007, +0.123] [+0.043, +0.148] [-0.007, +0.107]) | sig. (pooled CI excl. 0, seeds agree) | ABL_S:2,12; LAD_P:2,3,4,5 |
| 2 | Constant velocity (reference) | S2 open-loop protocol (same windows as S1/S3) | det. | open-loop ADE / FDE 4.8 s [95% CI] | 0.534 [0.489, 0.592] / 1.148 [1.019, 1.296] | – | – | – | – | reference | PROT_CI:7 |
| 2 | Constant velocity (reference) | S4 realism simulator | det. | closed-loop ADE 4.8 / 8 / 12 s [95% CI] | 0.497 [0.464, 0.533] / 0.907 [0.832, 0.987] / 1.428 [1.304, 1.558] | – | – | – | – | reference | FIN_S:2,57,104 |
| 2 | Constant velocity (reference) | S4 realism simulator | det. | closed-loop contact <0.2 / <0.4 m @8 s (%); mean speed @8 s (m/s) | 14.6 / 29.3; 0.481 | real: see row 8 | – | – | – | reference | FIN_S:2,57,104 |
| 3 | + Fine-tuned encoder [L5 vs L4] | S1 | 3 | ss ADE 4.8 s (m) | 0.518 ± 0.002 | 0.568 ± 0.005 | -0.050 | [-0.056, -0.041] [computed] | -0.055 -0.050 -0.044 ([-0.064, -0.047] [-0.059, -0.041] [-0.055, -0.028]) | sig. (pooled CI excl. 0, seeds agree; CI excl. 0 in each seed) | ABL_S:7,6; LAD_P:22,23,24,25 |
| 3 | + Fine-tuned encoder [L5 vs L4] | S1 | 3 | ss FDE 4.8 s (m) | 1.077 ± 0.009 | 1.160 ± 0.015 | -0.083 | [-0.100, -0.058] [computed] | -0.103 -0.082 -0.065 ([-0.121, -0.087] [-0.102, -0.057] [-0.092, -0.021]) | sig. (pooled CI excl. 0, seeds agree; CI excl. 0 in each seed) | ABL_S:7,6; LAD_P:22,23,24,25 |
| 4 | + Large-scale human-human pretraining (STEPS, PTDPES, MADRAS, Grand Central) [protocol B vs LOSO from scratch] | S2 (B seeds 1-3; scratch seeds 0-2) | 3 vs 3 | ss ADE 4.8 s (m) | 0.577 ± 0.003 | 0.649 ± 0.009 | -0.072 | [-0.094, -0.043] | n/a (seeds not matched; CI pools seeds) | sig. (pooled CI excl. 0; per-seed sign n/a) | PROT_TS:8; PROT_PF:17-209,25-217 |
| 4 | + Large-scale human-human pretraining (STEPS, PTDPES, MADRAS, Grand Central) [protocol B vs LOSO from scratch] | S2 (B seeds 1-3; scratch seeds 0-2) | 3 vs 3 | ss FDE 4.8 s (m) | 1.225 ± 0.006 | 1.374 ± 0.020 | -0.148 | [-0.192, -0.084] | n/a (seeds not matched; CI pools seeds) | sig. (pooled CI excl. 0; per-seed sign n/a) | PROT_TS:8; PROT_PF:17-209,25-217 |
| 5 | − Node motion features [S3 det. base without vs with] | S3 open loop (det. GRU base) | 3 | ss ADE 4.8 s (m) | 0.480 ± 0.002 | 0.463 ± 0.005 | +0.018 | [+0.011, +0.024] | +0.014 +0.021 +0.017 | sig. (pooled CI excl. 0, seeds agree) | DIV_S:11,2; DIV_P:139 |
| 5 | − Node motion features [S3 det. base without vs with] | S3 open loop (det. GRU base) | 3 | ss FDE 4.8 s (m) | 1.003 ± 0.009 | 0.974 ± 0.011 | +0.028 | [+0.018, +0.040] | +0.025 +0.029 +0.031 | sig. (pooled CI excl. 0, seeds agree) | DIV_S:11,2; DIV_P:140 |
| 6a | Decoder: CVAE KL 0.08 (= B', 60-ep stage A) vs deterministic, open loop | S3 open loop | 3 | ss ADE 4.8 s (m) | 0.576 ± 0.007 | 0.463 ± 0.005 | +0.114 | [+0.106, +0.121] | +0.116 +0.113 +0.111 | sig. (pooled CI excl. 0, seeds agree) | DIV_S:3,2; DIV_P:11 |
| 6a | Decoder: CVAE KL 0.03 vs deterministic, open loop | S3 open loop | 3 | ss ADE 4.8 s (m) | 0.620 ± 0.004 | 0.463 ± 0.005 | +0.158 | [+0.151, +0.164] | +0.152 +0.161 +0.160 | sig. (pooled CI excl. 0, seeds agree) | DIV_S:5,2; DIV_P:43 |
| 6b | Decoder: CVAE KL 0.03 + RFT vs deterministic + RFT, closed loop | S3 closed loop | 3 | closed-loop ADE 4.8 s (m) [95% CI] | 0.506 [0.478, 0.535] | 0.549 [0.519, 0.578] | -0.042 | [-0.051, -0.034] | -0.022 -0.060 -0.045 (from 3dp per-seed values) | sig. (pooled CI excl. 0, seeds agree) | DIV_F:6,10,22; DIV_R:83 |
| 6b | Decoder: CVAE KL 0.03 + RFT vs deterministic + RFT, closed loop | S3 closed loop | 3 | closed-loop ADE 8 s (m) [95% CI] | 0.973 [0.901, 1.045] | 1.048 [0.976, 1.118] | -0.075 | [-0.092, -0.057] | -0.019 -0.149 -0.056 (from 3dp per-seed values) | sig. (pooled CI excl. 0, seeds agree) | DIV_F:46,50,62; DIV_R:83 |
| 6b | Decoder: CVAE KL 0.03 + RFT vs deterministic + RFT, closed loop | S3 closed loop | 3 | closed-loop ADE 12 s (m) [95% CI] | 1.600 [1.461, 1.722] | 1.713 [1.573, 1.841] | -0.113 | [-0.148, -0.079] | +0.004 -0.338 -0.004 (from 3dp per-seed values) | n.s. (seeds disagree) | DIV_F:86,90,102; DIV_R:83 |
| 6b | Decoder: CVAE KL 0.03 + RFT vs deterministic + RFT, closed loop | S3 closed loop | 3 | contact <0.2 m @8 s (%, groups excl.) | 10.4 [7.5, 13.2] | 11.0 [7.9, 14.0] | -0.6 pts | [-1.4, +0.2] | per-seed n/a in source | n.s. | DIV_F:48,52,64 |
| 6b | Decoder: CVAE KL 0.03 + RFT vs deterministic + RFT, closed loop | S3 closed loop | 3 | agents in collision ≤0.4 m @8 s (%, groups incl.) | 31.0 [24.4, 36.9] | 31.0 [25.6, 36.2] | -0.1 pts | [-1.7, +1.5] | per-seed n/a in source | n.s. | DIV_F:49,53,65 |
| 7 | + Closed-loop rollout fine-tuning (RFT) [A+RFT vs A] | S4 | 3 | closed-loop ADE 4.8 s (m) | 0.496 ± 0.007 | 0.553 ± 0.006 | -0.056 | per-seed CIs only → | -0.062 -0.053 -0.054 ([-0.069, -0.054] [-0.061, -0.045] [-0.063, -0.045]) | sig. (CI excl. 0 in each seed) | FIN_S:56,103,150;54,102,149; FIN_P:7 |
| 7 | + Closed-loop rollout fine-tuning (RFT) [A+RFT vs A] | S4 | 3 | closed-loop ADE 8 s (m) | 0.882 ± 0.008 | 0.988 ± 0.019 | -0.106 | per-seed CIs only → | -0.115 -0.087 -0.115 ([-0.132, -0.096] [-0.108, -0.065] [-0.138, -0.090]) | sig. (CI excl. 0 in each seed) | FIN_S:56,103,150;54,102,149; FIN_P:8 |
| 7 | + Closed-loop rollout fine-tuning (RFT) [A+RFT vs A] | S4 | 3 | closed-loop ADE 12 s (m) | 1.347 ± 0.009 | 1.479 ± 0.022 | -0.132 | per-seed CIs only → | -0.157 -0.099 -0.141 ([-0.196, -0.113] [-0.138, -0.059] [-0.189, -0.090]) | sig. (CI excl. 0 in each seed) | FIN_S:56,103,150;54,102,149; FIN_P:9 |
| 7 | + RFT [A+RFT vs A]: speed drift | S4 | 3 | mean speed @8 s (m/s); real = 0.466 | 0.425 ± 0.006 | 0.385 ± 0.012 | n/a | CI n/a (no CI for speed in source) | – | descriptive | FIN_S:56,103,150;54,102,149;3,58,105 |
| 7 | + Closed-loop rollout fine-tuning (RFT) [B+RFT vs B] | S4 | 3 | closed-loop ADE 4.8 s (m) | 0.493 ± 0.002 | 0.685 ± 0.048 | -0.192 | per-seed CIs only → | -0.208 -0.136 -0.231 ([-0.227, -0.188] [-0.154, -0.116] [-0.253, -0.207]) | sig. (CI excl. 0 in each seed) | FIN_S:51,99,146;49,98,145; FIN_P:77 |
| 7 | + Closed-loop rollout fine-tuning (RFT) [B+RFT vs B] | S4 | 3 | closed-loop ADE 8 s (m) | 0.959 ± 0.005 | 1.452 ± 0.132 | -0.493 | per-seed CIs only → | -0.539 -0.340 -0.599 ([-0.591, -0.483] [-0.383, -0.294] [-0.667, -0.531]) | sig. (CI excl. 0 in each seed) | FIN_S:51,99,146;49,98,145; FIN_P:78 |
| 7 | + Closed-loop rollout fine-tuning (RFT) [B+RFT vs B] | S4 | 3 | closed-loop ADE 12 s (m) | 1.607 ± 0.023 | 2.550 ± 0.270 | -0.944 | per-seed CIs only → | -1.095 -0.605 -1.131 ([-1.228, -0.936] [-0.693, -0.508] [-1.299, -0.980]) | sig. (CI excl. 0 in each seed) | FIN_S:51,99,146;49,98,145; FIN_P:79 |
| 7 | + RFT [B+RFT vs B]: speed drift | S4 | 3 | mean speed @8 s (m/s); real = 0.466 | 0.529 ± 0.004 | 0.668 ± 0.040 | n/a | CI n/a (no CI for speed in source) | – | descriptive | FIN_S:51,99,146;49,98,145;3,58,105 |
| 8 | + Soft-ORCA execution filter [A+RFT + soft ORCA vs A+RFT] | S4 | 3 | closed-loop ADE 4.8 s (m) | 0.499 ± 0.007 | 0.496 ± 0.007 | +0.003 | per-seed CIs only → | +0.003 +0.002 +0.004 ([+0.001, +0.007] [-0.001, +0.006] [+0.000, +0.008]) | n.s. | FIN_S:28,81,128;56,103,150; FIN_P:52 |
| 8 | + Soft-ORCA execution filter [A+RFT + soft ORCA vs A+RFT] | S4 | 3 | closed-loop ADE 8 s (m) | 0.887 ± 0.009 | 0.882 ± 0.008 | +0.005 | per-seed CIs only → | +0.004 +0.003 +0.007 ([-0.000, +0.009] [-0.003, +0.009] [+0.002, +0.013]) | n.s. | FIN_S:28,81,128;56,103,150; FIN_P:53 |
| 8 | + Soft-ORCA execution filter [A+RFT + soft ORCA vs A+RFT] | S4 | 3 | closed-loop ADE 12 s (m) | 1.353 ± 0.009 | 1.347 ± 0.009 | +0.006 | per-seed CIs only → | +0.006 +0.000 +0.011 ([+0.000, +0.012] [-0.010, +0.012] [+0.000, +0.021]) | n.s. | FIN_S:28,81,128;56,103,150; FIN_P:54 |
| 8 | + Soft-ORCA execution filter [A+RFT + soft ORCA vs A+RFT] | S4 | 3 | contact <0.2 m @8 s (%); real = 1.2 | 0.0 | 7.1 ± 0.8 | -7.1 pts | per-seed CIs only → | -6.6 -8.1 -6.7 ([-8.9, -4.3] [-11.7, -5.2] [-9.4, -4.4]) | sig. (CI excl. 0 in each seed) | FIN_S:28,81,128;56,103,150;3,58,105; FIN_P:55 |
| 8 | + Soft-ORCA execution filter [A+RFT + soft ORCA vs A+RFT] | S4 | 3 | contact <0.4 m @8 s (%); real = 15.6 | 16.9 ± 0.7 | 18.0 ± 1.2 | -1.1 pts | per-seed CIs only → | -0.7 -1.6 -0.9 ([-1.7, +0.2] [-2.3, -0.8] [-1.7, -0.2]) | n.s. | FIN_S:28,81,128;56,103,150;3,58,105; FIN_P:56 |
| 8 | + Soft-ORCA execution filter [B+RFT + soft ORCA vs B+RFT] | S4 | 3 | closed-loop ADE 4.8 s (m) | 0.497 ± 0.001 | 0.493 ± 0.002 | +0.004 | per-seed CIs only → | +0.006 +0.002 +0.003 ([+0.001, +0.012] [-0.003, +0.008] [-0.002, +0.010]) | n.s. | FIN_S:26,79,126;51,99,146; FIN_P:122 |
| 8 | + Soft-ORCA execution filter [B+RFT + soft ORCA vs B+RFT] | S4 | 3 | closed-loop ADE 8 s (m) | 0.961 ± 0.004 | 0.959 ± 0.005 | +0.002 | per-seed CIs only → | +0.010 -0.005 +0.001 ([+0.002, +0.019] [-0.014, +0.005] [-0.008, +0.010]) | n.s. | FIN_S:26,79,126;51,99,146; FIN_P:123 |
| 8 | + Soft-ORCA execution filter [B+RFT + soft ORCA vs B+RFT] | S4 | 3 | closed-loop ADE 12 s (m) | 1.597 ± 0.023 | 1.607 ± 0.023 | -0.010 | per-seed CIs only → | +0.015 -0.023 -0.022 ([+0.001, +0.031] [-0.047, +0.001] [-0.044, +0.003]) | n.s. | FIN_S:26,79,126;51,99,146; FIN_P:124 |
| 8 | + Soft-ORCA execution filter [B+RFT + soft ORCA vs B+RFT] | S4 | 3 | contact <0.2 m @8 s (%); real = 1.2 | 0.0 | 9.3 ± 0.1 | -9.3 pts | per-seed CIs only → | -9.3 -9.3 -9.2 ([-12.4, -6.5] [-12.1, -6.8] [-11.6, -6.8]) | sig. (CI excl. 0 in each seed) | FIN_S:26,79,126;51,99,146;3,58,105; FIN_P:125 |
| 8 | + Soft-ORCA execution filter [B+RFT + soft ORCA vs B+RFT] | S4 | 3 | contact <0.4 m @8 s (%); real = 15.6 | 20.7 ± 0.5 | 22.8 ± 0.1 | -2.1 pts | per-seed CIs only → | -1.8 -1.8 -2.8 ([-3.2, -0.3] [-3.1, -0.7] [-3.5, -2.0]) | sig. (CI excl. 0 in each seed) | FIN_S:26,79,126;51,99,146;3,58,105; FIN_P:126 |

**Studies (rows from different studies/bases are NOT strictly comparable; compare each Δ only with its own reference):**
- **S1** = ablation ladder (ETH/UCY-only decoder on SSL encoder pretrained on 4 datasets; seeds 1-3); `stars-ablation/results/stars_ablation_2026-11-18`. Open loop, ETH/UCY LOSO, 4.8 s.
- **S2** = protocol study (STARS-MA pretrained on 4 datasets, 60 ep, CVAE KL 0.0799; A zero-shot, B = A + LOSO); `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18`.
- **S3** = diversity study, `stars-diversity/results/stars_diversity_2026-11-23`: open loop = (base B'-like: SSL enc., 20-ep stage A, fixed LOSO configs; seeds 1-3); closed loop = (S3 models + per-fold RFT, 4x oversampling; 3 model seeds × 5 rollouts).
- **S4** = stars_final closed loop (S2 models A/B + RFT; 549 windows; 3 seeds × 5 rollouts); `stars-final/results/stars_final_2026-11-24`.

**Metrics.** ss = single-sample ADE/FDE (one random sample, averaged over K = 20 draws; = the plain error for deterministic
models), 5-fold (scene) mean of per-agent micro averages; values are mean ± sd over seeds (sd: sample sd over seeds).
Closed loop: ETH/UCY realism simulator, 549 windows, micro ADE over scored agents; contacts = share of scored agents within
0.2 / 0.4 m (strict <) of another simulated agent at some step up to 8 s, pairs that walk as an observed group excluded;
"agents in collision" (S3 only) = within ≤ 0.4 m centre distance, groups NOT excluded. Real recordings: contact 1.2% / 15.6%.

**CIs.** Paired 95% block-bootstrap (blocks of 50 consecutive window starts, i.e. 20 s, of one recording; 2000 reps;
same blocks for both sides). S1/S2/S3-open: each side = per-agent mean over its seeds ("pooled"); per-seed differences
listed separately. S1 CIs did not exist in the ladder results: **[computed]** here from the saved ladder predictions with
the unchanged `forecast_bench.protocol.paired` (stars-final worktree, CPU) — see `scripts/compute_missing.py`,
`computed/ladder_paired.csv`. S4 (stars_final) has **per-seed CIs only, no pooled CI**: Δ = mean of the 3 per-seed
differences; per-seed CIs shown. Claim rule: pooled CI excludes 0 and per-seed signs agree (S4: CI excludes 0 in each seed).
Row 6b closed-loop per-seed differences are recomputed from the 3-decimal per-seed values printed in `family.csv`
(the source has no per-seed difference column); the 12 s seed disagreement matches `DIV_R` (README) text.

**Row 4.** B seeds 1–3 vs scratch seeds 0–2 (not seed-matched); B over its 4 seeds (42, 1, 2, 3) is
0.574 ± 0.006 (`primary.csv` line 6). sd for the 1–3 / 0–2 subsets recomputed from `primary_per_fold.csv`.
**Row 7** speeds: no CI exists for mean speed. **Row 8** A+RFT + soft ORCA: the 4.8 s ADE CI excludes 0 (+) in seeds 1 and 3
but not seed 2 → n.s. under the rule.

## Appendix table: further design choices

`tables/table1_appendix.{md,tex}`.

| Comparison (a − b) | Source study / base | n | Setting | Metric | a | b | Δ | 95% CI | Per-seed Δ | Verdict | Sources |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A' (SSL-init) − A (end-to-end), zero-shot | S2 | 3 | open loop | ss ADE 1.2 s | 0.127 | 0.132 | -0.004 | [-0.005, -0.003] | see PROT_TSMD | CI excl. 0; seeds: see two_stage.md | PROT_TS:2 |
| A' (SSL-init) − A (end-to-end), zero-shot | S2 | 3 | open loop | ss ADE 4.8 s | 0.572 | 0.581 | -0.009 | [-0.014, -0.004] | see PROT_TSMD | CI excl. 0; seeds: see two_stage.md | PROT_TS:2 |
| A' (SSL-init) − A (end-to-end), zero-shot | S2 | 3 | open loop | ss FDE 4.8 s | 1.189 | 1.200 | -0.011 | [-0.021, -0.001] | see PROT_TSMD | CI excl. 0; seeds: see two_stage.md | PROT_TS:2 |
| A' (SSL-init) − A (end-to-end), zero-shot | S2 | 3 | open loop | KDE NLL 4.8 s | 5.05 | 5.72 | -0.67 | [-0.88, -0.46] | see PROT_TSMD | CI excl. 0; seeds: see two_stage.md | PROT_TS:2 |
| B' (SSL-init) − B (end-to-end), LOSO | S2 | 3 | open loop | ss ADE 1.2 s | 0.118 | 0.117 | +0.001 | [+0.000, +0.002] | see PROT_TSMD | CI excl. 0; seeds: see two_stage.md | PROT_TS:3 |
| B' (SSL-init) − B (end-to-end), LOSO | S2 | 3 | open loop | ss ADE 4.8 s | 0.580 | 0.577 | +0.004 | [-0.003, +0.011] | see PROT_TSMD | n.s.; seeds: see two_stage.md | PROT_TS:3 |
| B' (SSL-init) − B (end-to-end), LOSO | S2 | 3 | open loop | ss FDE 4.8 s | 1.234 | 1.225 | +0.009 | [-0.006, +0.024] | see PROT_TSMD | n.s.; seeds: see two_stage.md | PROT_TS:3 |
| B' (SSL-init) − B (end-to-end), LOSO | S2 | 3 | open loop | KDE NLL 4.8 s | 3.74 | 3.92 | -0.18 | [-0.27, -0.08] | see PROT_TSMD | CI excl. 0; seeds: see two_stage.md | PROT_TS:3 |
| A' frozen SSL encoder − A | S2 | 1 | open loop | ss ADE 1.2 s | 0.137 | 0.130 | +0.007 | [+0.005, +0.009] | 1 seed | CI excl. 0 (n=1) | PROT_TS:4 |
| A' frozen SSL encoder − A | S2 | 1 | open loop | ss ADE 4.8 s | 0.625 | 0.575 | +0.050 | [+0.043, +0.056] | 1 seed | CI excl. 0 (n=1) | PROT_TS:4 |
| A' frozen SSL encoder − A | S2 | 1 | open loop | ss FDE 4.8 s | 1.288 | 1.192 | +0.097 | [+0.078, +0.113] | 1 seed | CI excl. 0 (n=1) | PROT_TS:4 |
| A' frozen SSL encoder − A | S2 | 1 | open loop | KDE NLL 4.8 s | 2.99 | 5.35 | -2.36 | [-2.58, -2.13] | 1 seed | CI excl. 0 (n=1) | PROT_TS:4 |
| Linear head (original STARS) − GRU head | S3 open loop | 3 | open loop | ss ADE 4.8 s | 0.469 ± 0.005 | 0.463 ± 0.005 | +0.006 | [-0.000, +0.011] | -0.003 +0.014 +0.007 | n.s. | DIV_S:10,2; DIV_P:123 |
| Linear head (original STARS) − GRU head | S3 open loop | 3 | open loop | ss FDE 4.8 s | 0.976 ± 0.010 | 0.974 ± 0.011 | +0.001 | [-0.014, +0.014] | -0.019 +0.018 +0.006 | n.s. | DIV_S:10,2; DIV_P:124 |
| GRU head [L4] − linear head [L3] (frozen encoder) | S1 | 3 | open loop | ss ADE 4.8 s | 0.568 ± 0.005 | 0.589 ± 0.004 | -0.021 | [-0.031, -0.007] [computed] | -0.017 -0.025 -0.021 | sig. (pooled CI excl. 0, seeds agree; CI excl. 0 in each seed) | ABL_S:6,5; LAD_P:18 |
| + node motion features, frozen enc. [L1 − L0] | S1 | 3 | open loop | ss ADE 4.8 s | 0.585 ± 0.005 | 0.580 ± 0.008 | +0.005 | [-0.006, +0.018] [computed] | +0.011 -0.009 +0.011 | n.s. | ABL_S:3,2; LAD_P:6 |
| SSL-pretrained − scratch encoder [L5 − L5 scratch] | S1 | 3 | open loop | ss ADE 4.8 s | 0.518 ± 0.002 | 0.515 ± 0.013 | +0.003 | [-0.000, +0.007] [computed] | +0.013 -0.014 +0.010 | n.s. | ABL_S:7,8; LAD_P:26 |
| CVAE KL 0.5 − deterministic [L6 − L5] | S1 | 3 | open loop | ss ADE 4.8 s | 0.523 ± 0.010 | 0.518 ± 0.002 | +0.005 | [-0.000, +0.009] [computed] | -0.001 +0.001 +0.014 | n.s. | ABL_S:9,7; LAD_P:30 |
| Multi-hypothesis K=6 − det. | S3 open loop | 3 | open loop | ss ADE 4.8 s | 0.517 ± 0.002 | 0.463 ± 0.005 | +0.054 | [+0.044, +0.067] | +0.049 +0.060 +0.054 | sig. (pooled CI excl. 0, seeds agree) | DIV_S:6,2; DIV_P:59 |
| Deep ensemble M=5 − det. | S3 open loop | 3 | open loop | ss ADE 4.8 s | 0.461 ± 0.001 | 0.463 ± 0.005 | -0.001 | [-0.007, +0.003] | -0.006 +0.005 -0.002 | n.s. | DIV_S:7,2; DIV_P:75 |
| Mixture of experts − det. | S3 open loop | 3 | open loop | ss ADE 4.8 s | 0.467 ± 0.002 | 0.463 ± 0.005 | +0.005 | [+0.001, +0.007] | +0.002 +0.008 +0.004 | sig. (pooled CI excl. 0, seeds agree) | DIV_S:9,2; DIV_P:107 |
| Bagged ensemble M=5 − det. | S3 open loop | 1 | open loop | ss ADE 4.8 s | 0.461 | 0.463 ± 0.005 | -0.002 | [-0.007, +0.002] | -0.006 | n.s. (n=1) | DIV_S:8,2; DIV_P:91 |
| Multi-hypothesis + RFT − det. + RFT | S3 closed loop | 3 | closed loop | ADE 4.8 s | 0.535 | 0.549 | -0.014 | [-0.021, -0.007] | -0.034 -0.024 +0.017 | n.s. | DIV_F:18,10,34 |
| Multi-hypothesis + RFT − det. + RFT | S3 closed loop | 3 | closed loop | ADE 8 s | 1.016 | 1.048 | -0.031 | [-0.052, -0.014] | -0.071 -0.076 +0.054 | n.s. | DIV_F:58,50,74 |
| Multi-hypothesis + RFT − det. + RFT | S3 closed loop | 3 | closed loop | ADE 12 s | 1.649 | 1.713 | -0.063 | [-0.112, -0.022] | -0.125 -0.186 +0.122 | n.s. | DIV_F:98,90,114 |
| Multi-hypothesis + RFT − det. + RFT | S3 closed loop | 3 | closed loop | contact <0.2 m @8 s (%) | 11.9 | 11.0 | +1.0 pts | [-0.2, +2.1] | n/a | n.s. | DIV_F:60,52,76 |
| Deep ensemble + RFT − det. + RFT | S3 closed loop | 3 | closed loop | ADE 4.8 s | 0.520 | 0.549 | -0.029 | [-0.036, -0.022] | -0.014 -0.032 -0.042 | sig. | DIV_F:14,10,26 |
| Deep ensemble + RFT − det. + RFT | S3 closed loop | 3 | closed loop | ADE 8 s | 0.986 | 1.048 | -0.061 | [-0.078, -0.044] | -0.007 -0.082 -0.095 | sig. | DIV_F:54,50,66 |
| Deep ensemble + RFT − det. + RFT | S3 closed loop | 3 | closed loop | ADE 12 s | 1.615 | 1.713 | -0.098 | [-0.131, -0.063] | +0.031 -0.180 -0.145 | n.s. | DIV_F:94,90,106 |
| Deep ensemble + RFT − det. + RFT | S3 closed loop | 3 | closed loop | contact <0.2 m @8 s (%) | 8.1 | 11.0 | -2.9 pts | [-3.6, -2.1] | n/a | CI excl. 0 | DIV_F:56,52,68 |
| Mixture of experts, closed loop | S3 | – | closed loop | – | n/a | n/a | n/a | n/a | n/a | not run (no closed-loop MoE rollouts exist) | DIV_R (closed-loop families: det, ens, MH, CVAE only) |
| Deep ensemble + RFT − CVAE 0.03 + RFT (no oversampling) | S4 (S3 models) | 3 | closed loop | ADE 4.8 s | 0.520 ± 0.009 | 0.507 ± 0.017 | +0.013 | per-seed only: [+0.000, +0.018] [+0.016, +0.036] [-0.007, +0.014] | +0.009 +0.026 +0.003 | n.s. | FIN_S:46,95,142;43,92,139; FIN_P:417 |
| Deep ensemble + RFT − CVAE 0.03 + RFT (no oversampling) | S4 (S3 models) | 3 | closed loop | ADE 8 s | 0.984 ± 0.023 | 0.973 ± 0.056 | +0.011 | per-seed only: [-0.014, +0.031] [+0.043, +0.086] [-0.074, -0.006] | +0.008 +0.066 -0.042 | n.s. | FIN_S:46,95,142;43,92,139; FIN_P:418 |
| Deep ensemble + RFT − CVAE 0.03 + RFT (no oversampling) | S4 (S3 models) | 3 | closed loop | ADE 12 s | 1.606 ± 0.044 | 1.598 ± 0.154 | +0.008 | per-seed only: [-0.026, +0.064] [+0.116, +0.195] [-0.219, -0.058] | +0.015 +0.155 -0.146 | n.s. | FIN_S:46,95,142;43,92,139; FIN_P:419 |
| A+RFT + CV blend − A+RFT | S4 | 3 | closed loop | ADE 4.8 s | 0.480 ± 0.004 | 0.496 ± 0.007 | -0.016 | per-seed only: [-0.021, -0.011] [-0.018, -0.008] [-0.025, -0.015] | -0.016 -0.013 -0.020 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;56,103,150; FIN_P:22 |
| A+RFT + CV blend − A+RFT | S4 | 3 | closed loop | ADE 8 s | 0.867 ± 0.005 | 0.882 ± 0.008 | -0.015 | per-seed only: [-0.026, -0.004] [-0.019, -0.001] [-0.033, -0.013] | -0.014 -0.010 -0.022 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;56,103,150; FIN_P:23 |
| A+RFT + CV blend − A+RFT | S4 | 3 | closed loop | ADE 12 s | 1.351 ± 0.011 | 1.347 ± 0.009 | +0.005 | per-seed only: [-0.017, +0.035] [-0.013, +0.030] [-0.029, +0.015] | +0.010 +0.010 -0.006 | n.s. | FIN_S:8,63,110;56,103,150; FIN_P:24 |
| A+RFT + CV blend − A+RFT | S4 | 3 | closed loop | contact <0.2 m @8 s (%) | 10.8 ± 0.8 | 7.1 ± 0.8 | +3.7 pts | per-seed only: [+2.4, +4.4] [+2.2, +4.9] [+2.3, +5.6] | +3.5 +3.5 +4.1 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;56,103,150; FIN_P:25 |
| A+RFT + CV blend − A+RFT | S4 | 3 | closed loop | contact <0.4 m @8 s (%) | 23.2 ± 0.8 | 18.0 ± 1.2 | +5.2 pts | per-seed only: [+4.3, +6.8] [+3.4, +6.1] [+3.1, +6.9] | +5.6 +4.8 +5.1 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;56,103,150; FIN_P:26 |
| B+RFT + CV blend − B+RFT | S4 | 3 | closed loop | ADE 4.8 s | 0.470 ± 0.002 | 0.493 ± 0.002 | -0.023 | per-seed only: [-0.029, -0.008] [-0.038, -0.016] [-0.035, -0.012] | -0.019 -0.028 -0.024 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;51,99,146; FIN_P:92 |
| B+RFT + CV blend − B+RFT | S4 | 3 | closed loop | ADE 8 s | 0.876 ± 0.004 | 0.959 ± 0.005 | -0.084 | per-seed only: [-0.108, -0.044] [-0.125, -0.057] [-0.119, -0.046] | -0.076 -0.093 -0.082 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;51,99,146; FIN_P:93 |
| B+RFT + CV blend − B+RFT | S4 | 3 | closed loop | ADE 12 s | 1.397 ± 0.006 | 1.607 ± 0.023 | -0.209 | per-seed only: [-0.252, -0.124] [-0.305, -0.170] [-0.278, -0.114] | -0.190 -0.242 -0.196 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;51,99,146; FIN_P:94 |
| B+RFT + CV blend − B+RFT | S4 | 3 | closed loop | contact <0.2 m @8 s (%) | 12.8 ± 0.6 | 9.3 ± 0.1 | +3.5 pts | per-seed only: [+1.7, +3.9] [+1.8, +5.2] [+2.2, +5.6] | +2.8 +3.7 +4.0 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;51,99,146; FIN_P:95 |
| B+RFT + CV blend − B+RFT | S4 | 3 | closed loop | contact <0.4 m @8 s (%) | 26.5 ± 0.2 | 22.8 ± 0.1 | +3.6 pts | per-seed only: [+1.6, +5.3] [+1.8, +5.3] [+2.0, +5.4] | +3.5 +3.7 +3.8 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;51,99,146; FIN_P:96 |
| A+RFT + CV blend − CV | S4 | 3 | closed loop | ADE 4.8 s | 0.480 ± 0.004 | 0.497 | -0.017 | per-seed only: [-0.029, -0.013] [-0.025, -0.009] [-0.020, -0.004] | -0.021 -0.017 -0.012 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;2,57,104; FIN_P:12 |
| A+RFT + CV blend − CV | S4 | 3 | closed loop | ADE 8 s | 0.867 ± 0.005 | 0.907 | -0.040 | per-seed only: [-0.057, -0.033] [-0.046, -0.025] [-0.050, -0.026] | -0.046 -0.036 -0.039 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;2,57,104; FIN_P:13 |
| A+RFT + CV blend − CV | S4 | 3 | closed loop | ADE 12 s | 1.351 ± 0.011 | 1.428 | -0.076 | per-seed only: [-0.104, -0.055] [-0.082, -0.043] [-0.107, -0.055] | -0.081 -0.063 -0.084 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;2,57,104; FIN_P:14 |
| A+RFT + CV blend − CV | S4 | 3 | closed loop | contact <0.2 m @8 s (%) | 10.8 ± 0.8 | 14.6 | -3.8 pts | per-seed only: [-5.8, -3.1] [-4.7, -1.2] [-5.5, -2.0] | -4.6 -3.0 -3.9 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;2,57,104; FIN_P:15 |
| A+RFT + CV blend − CV | S4 | 3 | closed loop | contact <0.4 m @8 s (%) | 23.2 ± 0.8 | 29.3 | -6.1 pts | per-seed only: [-8.4, -4.9] [-6.9, -3.5] [-8.7, -4.7] | -6.6 -5.1 -6.6 | sig. (CI excl. 0 in each seed) | FIN_S:8,63,110;2,57,104; FIN_P:16 |
| B+RFT + CV blend − CV | S4 | 3 | closed loop | ADE 4.8 s | 0.470 ± 0.002 | 0.497 | -0.027 | per-seed only: [-0.033, -0.018] [-0.037, -0.022] [-0.034, -0.018] | -0.025 -0.029 -0.026 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;2,57,104; FIN_P:82 |
| B+RFT + CV blend − CV | S4 | 3 | closed loop | ADE 8 s | 0.876 ± 0.004 | 0.907 | -0.032 | per-seed only: [-0.039, -0.017] [-0.050, -0.022] [-0.044, -0.016] | -0.028 -0.036 -0.031 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;2,57,104; FIN_P:83 |
| B+RFT + CV blend − CV | S4 | 3 | closed loop | ADE 12 s | 1.397 ± 0.006 | 1.428 | -0.030 | per-seed only: [-0.042, -0.004] [-0.058, -0.013] [-0.054, -0.009] | -0.023 -0.036 -0.032 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;2,57,104; FIN_P:84 |
| B+RFT + CV blend − CV | S4 | 3 | closed loop | contact <0.2 m @8 s (%) | 12.8 ± 0.6 | 14.6 | -1.8 pts | per-seed only: [-3.8, -1.4] [-3.2, -0.1] [-2.9, +0.0] | -2.6 -1.6 -1.4 | n.s. | FIN_S:6,61,108;2,57,104; FIN_P:85 |
| B+RFT + CV blend − CV | S4 | 3 | closed loop | contact <0.4 m @8 s (%) | 26.5 ± 0.2 | 29.3 | -2.8 pts | per-seed only: [-4.6, -1.5] [-4.4, -1.2] [-3.8, -1.1] | -3.0 -2.9 -2.6 | sig. (CI excl. 0 in each seed) | FIN_S:6,61,108;2,57,104; FIN_P:86 |
| CV blend, open loop | – | – | open loop | – | n/a | n/a | n/a | n/a | n/a | not applicable (closed-loop executor only) | – |
| Per-agent diffusion − CVAE (STEPS-only base) | STEPS-only base (cvae_kl01_finetune lineage), zero-shot on ETH/UCY | 1 | open loop | ss ADE 4.8 s | 0.882 | 0.611 | +0.271 | [+0.229, +0.313] [computed] | n=1 | CI excl. 0 (n=1) | DIFF_P:2 |
| Per-agent diffusion − CVAE (STEPS-only base) | STEPS-only base (cvae_kl01_finetune lineage), zero-shot on ETH/UCY | 1 | open loop | ss FDE 4.8 s | 1.830 | 1.269 | +0.561 | [+0.481, +0.644] [computed] | n=1 | CI excl. 0 (n=1) | DIFF_P:2 |
| Joint diffusion − CVAE (STEPS-only base) | STEPS-only base (cvae_kl01_finetune lineage), zero-shot on ETH/UCY | 1 | open loop | ss ADE 4.8 s | 0.821 | 0.611 | +0.210 | [+0.181, +0.236] [computed] | n=1 | CI excl. 0 (n=1) | DIFF_P:3 |
| Joint diffusion − CVAE (STEPS-only base) | STEPS-only base (cvae_kl01_finetune lineage), zero-shot on ETH/UCY | 1 | open loop | ss FDE 4.8 s | 1.672 | 1.269 | +0.403 | [+0.345, +0.454] [computed] | n=1 | CI excl. 0 (n=1) | DIFF_P:3 |
| Per-agent diffusion vs CVAE (STEPS-only base) | STEPS-only base, closed loop (ethucy_2026-11-16_improved), 1 model × 5 rollouts | 1 | closed loop | ADE 4.8 s [abs. 95% CI] | 1.380 [1.289, 1.475] | 0.659 [0.617, 0.706] | +0.721 | paired CI n/a (source pairs only vs CV); absolute CIs do not overlap | n=1 | worse (n=1, non-overlapping abs. CIs) | IMPR_AGG:2883,2835 |
| Per-agent diffusion vs CVAE (STEPS-only base) | STEPS-only base, closed loop (ethucy_2026-11-16_improved), 1 model × 5 rollouts | 1 | closed loop | ADE 8 s [abs. 95% CI] | 2.484 [2.304, 2.669] | 1.155 [1.058, 1.259] | +1.330 | paired CI n/a (source pairs only vs CV); absolute CIs do not overlap | n=1 | worse (n=1, non-overlapping abs. CIs) | IMPR_AGG:3891,3843 |
| Per-agent diffusion vs CVAE (STEPS-only base) | STEPS-only base, closed loop (ethucy_2026-11-16_improved), 1 model × 5 rollouts | 1 | closed loop | ADE 12 s [abs. 95% CI] | 4.008 [3.671, 4.335] | 1.660 [1.499, 1.846] | +2.348 | paired CI n/a (source pairs only vs CV); absolute CIs do not overlap | n=1 | worse (n=1, non-overlapping abs. CIs) | IMPR_AGG:4899,4851 |
| Joint diffusion vs CVAE (STEPS-only base) | STEPS-only base, closed loop (ethucy_2026-11-16_improved), 1 model × 5 rollouts | 1 | closed loop | ADE 4.8 s [abs. 95% CI] | 1.263 [1.189, 1.338] | 0.659 [0.617, 0.706] | +0.604 | paired CI n/a (source pairs only vs CV); absolute CIs do not overlap | n=1 | worse (n=1, non-overlapping abs. CIs) | IMPR_AGG:2979,2835 |
| Joint diffusion vs CVAE (STEPS-only base) | STEPS-only base, closed loop (ethucy_2026-11-16_improved), 1 model × 5 rollouts | 1 | closed loop | ADE 8 s [abs. 95% CI] | 2.110 [1.981, 2.247] | 1.155 [1.058, 1.259] | +0.955 | paired CI n/a (source pairs only vs CV); absolute CIs do not overlap | n=1 | worse (n=1, non-overlapping abs. CIs) | IMPR_AGG:3987,3843 |
| Joint diffusion vs CVAE (STEPS-only base) | STEPS-only base, closed loop (ethucy_2026-11-16_improved), 1 model × 5 rollouts | 1 | closed loop | ADE 12 s [abs. 95% CI] | 2.978 [2.799, 3.163] | 1.660 [1.499, 1.846] | +1.318 | paired CI n/a (source pairs only vs CV); absolute CIs do not overlap | n=1 | worse (n=1, non-overlapping abs. CIs) | IMPR_AGG:4995,4851 |

Δ = a − b. Studies as in Table 1 (S1 ladder, S2 protocol, S3 diversity, S4 stars_final); the diffusion rows use a fourth,
older base (STEPS-only STARS-MA, `cvae_kl01_finetune` lineage, n = 1), so they are comparable only with their own
STEPS-only CVAE row. Open-loop Δ of the closed-loop rows' Δ in S3 closed loop is Δ of the pooled point estimates
with the pooled paired CI from `family.csv`; per-seed differences from its 3-decimal per-seed values.
S2 per-seed differences for A'/A and B'/B are in `two_stage.md` (A' − A ss ADE 4.8 s: −0.011, −0.021, +0.004 → n.s. by
the claim rule although the pooled CI excludes 0; 1.2 s: −0.005, −0.005, −0.002 → sig.; KDE NLL 3/3 lower).
KDE NLL in S2 uses +1e-8 m² jitter. [computed] = CI computed here from saved predictions with `protocol.paired`.
Diffusion closed-loop rows: the source has paired CIs only against CV, so only absolute CIs are given.

---

## Table 2: open loop vs published forecasters (ETH/UCY LOSO, official checkpoints)

`tables/table2_published_open_loop.{md,tex}`. STREAM (ours) is protocol B, which has **4 pretraining seeds (42, 1, 2, 3)**.
STREAM zero-shot is protocol A (4 seeds; no ETH/UCY data at all).

| Method | n | 1-sample ADE [95% CI] | 1-sample FDE [95% CI] | minADE20 [CI] | minFDE20 [CI] | scene best-of-20 ADE [CI] | scene best-of-20 FDE [CI] | contact <0.2 m (%) [CI] | contact <0.4 m (%) [CI] | col. <0.2 m, groups incl. (%) | Sources |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Social-GAN (official ckpt) | 1 | 0.863 [0.824, 0.897] | 1.794 [1.710, 1.869] | 0.360 [0.327, 0.388] | 0.641 [0.579, 0.698] | 0.481 [0.444, 0.522] | 0.920 [0.846, 0.999] | 5.5 [4.6, 6.5] | 12.7 [10.8, 15.5] | 10.2 | PROT_CI:6; PROT_P:24 |
| Trajectron++ (official ckpt, observed-only inputs) | 1 | 0.733 [0.689, 0.783] | 1.580 [1.467, 1.706] | 0.343 [0.311, 0.386] | 0.606 [0.525, 0.714] | 0.463 [0.434, 0.498] | 0.905 [0.834, 0.989] | 5.5 [4.7, 6.1] | 12.8 [11.4, 14.2] | 10.3 | PROT_CI:5; PROT_P:26 |
| AgentFormer (official ckpt) | 1 | 1.051 [0.996, 1.103] | 2.343 [2.224, 2.464] | 0.233 [0.216, 0.249] | 0.393 [0.356, 0.424] | 0.384 [0.364, 0.405] | 0.749 [0.706, 0.791] | 5.5 [4.5, 6.4] | 12.7 [10.8, 14.6] | 7.4 | PROT_CI:4; PROT_P:4 |
| SocialVAE (official ckpt) | 1 | 0.656 [0.606, 0.705] | 1.419 [1.289, 1.533] | 0.251 [0.230, 0.278] | 0.442 [0.385, 0.512] | 0.382 [0.358, 0.406] | 0.762 [0.697, 0.828] | 5.4 [4.7, 6.1] | 13.0 [11.5, 14.4] | 9.7 | PROT_CI:2; PROT_P:25 |
| MoFlow (official ckpt) | 1 | 0.985 [0.947, 1.019] | 2.094 [2.012, 2.169] | 0.217 [0.200, 0.233] | 0.341 [0.308, 0.374] | 0.385 [0.366, 0.405] | 0.724 [0.677, 0.771] | 4.9 [4.2, 5.5] | 11.8 [10.2, 13.1] | 7.6 | PROT_CI:3; PROT_P:23 |
| Constant velocity | 1 | 0.534 [0.489, 0.592] | 1.148 [1.019, 1.296] | 0.534 [0.489, 0.592] | 1.148 [1.019, 1.296] | 0.539 [0.504, 0.583] | 1.152 [1.059, 1.265] | 4.5 [3.7, 5.3] | 11.2 [9.2, 12.8] | 6.9 | PROT_CI:7; PROT_P:5 |
| STREAM (ours) = protocol B: A + LOSO fine-tune, 4 seeds | 4 | 0.574 [0.524, 0.645] (seed sd 0.006) | 1.221 [1.091, 1.393] (seed sd 0.010) | 0.241 [0.213, 0.284] (seed sd 0.004) | 0.451 [0.377, 0.560] (seed sd 0.011) | 0.340 [0.312, 0.371] (seed sd 0.005) | 0.678 [0.607, 0.758] (seed sd 0.012) | 4.1 [3.5, 4.6] | 10.2 [8.9, 11.4] | 5.5 ± 0.1 | PROT_CI:11; PROT_P:6 |
| STREAM zero-shot = protocol A (no ETH/UCY data), 4 seeds | 4 | 0.581 [0.523, 0.660] (seed sd 0.008) | 1.201 [1.058, 1.383] (seed sd 0.012) | 0.255 [0.228, 0.295] (seed sd 0.003) | 0.477 [0.411, 0.574] (seed sd 0.011) | 0.344 [0.317, 0.376] (seed sd 0.001) | 0.676 [0.611, 0.752] (seed sd 0.007) | 3.9 [3.3, 4.4] | 9.9 [8.5, 11.2] | 5.0 ± 0.2 | PROT_CI:8; PROT_P:14 |
| Ground truth (recorded futures) | – | – | – | – | – | – | – | 0.2 [computed] | 3.3 [computed] | 0.5 | GT_C:7; PROT_P:22 |
| **Paired differences (row − baseline), 95% CI; columns in order: 1-sample ADE, 1-sample FDE, minADE20, minFDE20, scene ADE, scene FDE, contact <0.2 (pts), contact <0.4 (pts); * = CI excludes 0** | | | | | | | | | | | |
| STREAM (B) − SocialVAE |  | -0.082 [-0.110, -0.050]* | -0.197 [-0.264, -0.119]* | -0.009 [-0.021, +0.009] | +0.008 [-0.024, +0.059] | -0.042 [-0.055, -0.030]* | -0.084 [-0.117, -0.049]* | -1.3 [-1.8, -1.0]* | -2.7 [-3.4, -2.2]* |  | PROT_CIP:2 |
| STREAM (B) − MoFlow |  | -0.411 [-0.457, -0.357]* | -0.873 [-0.964, -0.746]* | +0.024 [-0.002, +0.059] | +0.110 [+0.054, +0.204]* | -0.045 [-0.075, -0.016]* | -0.046 [-0.109, +0.028] | -0.8 [-1.1, -0.5]* | -1.5 [-2.0, -1.0]* |  | PROT_CIP:3 |
| STREAM (B) − AgentFormer |  | -0.477 [-0.542, -0.407]* | -1.122 [-1.273, -0.938]* | +0.008 [-0.015, +0.041] | +0.057 [-0.005, +0.154] | -0.044 [-0.069, -0.018]* | -0.071 [-0.135, -0.004]* | -1.4 [-2.0, -0.9]* | -2.4 [-3.8, -1.6]* |  | PROT_CIP:4 |
| STREAM (B) − Trajectron++ |  | -0.159 [-0.185, -0.128]* | -0.358 [-0.408, -0.298]* | -0.102 [-0.116, -0.086]* | -0.155 [-0.180, -0.122]* | -0.124 [-0.143, -0.103]* | -0.227 [-0.264, -0.182]* | -1.4 [-1.6, -1.1]* | -2.6 [-3.1, -2.0]* |  | PROT_CIP:5 |
| STREAM (B) − Social-GAN |  | -0.289 [-0.336, -0.231]* | -0.573 [-0.673, -0.431]* | -0.119 [-0.158, -0.075]* | -0.191 [-0.276, -0.080]* | -0.141 [-0.195, -0.096]* | -0.242 [-0.351, -0.137]* | -1.4 [-2.3, -0.9]* | -2.4 [-5.1, -1.1]* |  | PROT_CIP:6 |
| STREAM (B) − CV |  | +0.040 [+0.023, +0.062]* | +0.074 [+0.037, +0.124]* | -0.293 [-0.315, -0.267]* | -0.697 [-0.757, -0.630]* | -0.200 [-0.216, -0.183]* | -0.474 [-0.517, -0.433]* | -0.4 [-0.8, +0.0] | -0.9 [-1.6, +0.0] |  | PROT_CIP:7 |
| STREAM zero-shot (A) − SocialVAE |  | -0.075 [-0.104, -0.037]* | -0.218 [-0.286, -0.128]* | +0.004 [-0.008, +0.020] | +0.035 [-0.002, +0.079] | -0.038 [-0.051, -0.024]* | -0.086 [-0.124, -0.048]* | -1.5 [-1.8, -1.3]* | -3.1 [-3.7, -2.5]* |  | PROT_CIP:50 |
| STREAM zero-shot (A) − MoFlow |  | -0.405 [-0.451, -0.343]* | -0.894 [-0.991, -0.759]* | +0.038 [+0.013, +0.069]* | +0.137 [+0.080, +0.220]* | -0.041 [-0.069, -0.011]* | -0.048 [-0.110, +0.024] | -1.0 [-1.3, -0.6]* | -1.8 [-2.4, -1.3]* |  | PROT_CIP:51 |
| STREAM zero-shot (A) − AgentFormer |  | -0.470 [-0.536, -0.394]* | -1.143 [-1.294, -0.948]* | +0.022 [-0.000, +0.052] | +0.084 [+0.025, +0.168]* | -0.040 [-0.063, -0.016]* | -0.073 [-0.126, -0.014]* | -1.6 [-2.1, -1.1]* | -2.7 [-4.0, -2.0]* |  | PROT_CIP:52 |
| STREAM zero-shot (A) − Trajectron++ |  | -0.153 [-0.181, -0.115]* | -0.379 [-0.434, -0.307]* | -0.089 [-0.102, -0.073]* | -0.129 [-0.163, -0.089]* | -0.119 [-0.136, -0.101]* | -0.228 [-0.264, -0.191]* | -1.6 [-1.8, -1.3]* | -2.9 [-3.4, -2.4]* |  | PROT_CIP:53 |
| STREAM zero-shot (A) − Social-GAN |  | -0.283 [-0.332, -0.216]* | -0.593 [-0.700, -0.439]* | -0.105 [-0.143, -0.065]* | -0.164 [-0.250, -0.062]* | -0.137 [-0.187, -0.093]* | -0.243 [-0.349, -0.145]* | -1.6 [-2.3, -1.1]* | -2.8 [-5.3, -1.5]* |  | PROT_CIP:54 |
| STREAM zero-shot (A) − CV |  | +0.047 [+0.027, +0.074]* | +0.053 [+0.014, +0.107]* | -0.279 [-0.304, -0.253]* | -0.670 [-0.743, -0.588]* | -0.195 [-0.210, -0.180]* | -0.476 [-0.519, -0.437]* | -0.6 [-1.1, -0.1]* | -1.2 [-1.9, -0.2]* |  | PROT_CIP:55 |

**Setting.** ETH/UCY leave-one-scene-out with the standard Social-GAN/SocialVAE `test` files (scored agents 364 / 1197 /
24334 / 2356 / 5910), 8 observed / 12 predicted steps at 0.4 s (4.8 s horizon), K = 20 samples, 5-fold (scene) mean.
Baselines: one released official checkpoint per fold (n = 1); Trajectron++ run with observed-only inputs (its published
numbers use future-leaking preprocessing; `forecasting_2026-11-19_ethucy_protocol/report.md`). STREAM = protocol B
(STARS-MA pretrained on STEPS, PTDPES, MADRAS, Grand Central, then LOSO fine-tuned per fold), 4 pretraining seeds
(42, 1, 2, 3); zero-shot A = the same pretrained models without any ETH/UCY data. For seed-replicated rows the CI is over
test windows of the per-agent mean over seeds; seed sd listed separately.

**Metrics.** 1-sample ADE/FDE = error of one random sample, averaged over the 20 draws. minADE20/minFDE20 = per-agent best
of 20. Scene best-of-20 = minJointADE/FDE: one sample index for all agents of a window, the best window-mean of 20.
**Contact (Table-2 definition, `protocol.per_agent`):** per (scored agent, sample): closest approach to any other scored
agent of the same window in the same sample over the 12 predicted steps (4.8 s) < 0.2 / < 0.4 m; pairs that walk as an
observed group are **excluded**; agents alone in their window skipped; rate = share of (agent, sample) pairs, i.e. a
**per-agent** rate (not per pair). **"col. <0.2 m, groups incl."** = the agreed-protocol collision metric (`primary.csv`,
same but groups **not** excluded), mean ± sd over seeds. GT rows [computed] here with `protocol.per_agent` on the recorded
futures (= 0.2% / 3.3%, matching the benchmark headline); GT groups-incl. from `primary.csv`.

**Paired CIs** (`ci_paired.csv`, 95% block bootstrap, 2000 reps, blocks of 50 windows, 4-seed STREAM rows): see the
second table; * = CI excludes 0. Note: `two_stage_paired.csv` gives B − SocialVAE ss ADE −0.079 [−0.107, −0.048] with
seeds 1–3; the 4-seed value here is from `ci_paired.csv`.

### Closed-loop 20 s contact claim ("46–72% for rolled-out forecasters vs 33% for real pedestrians")

`tables/table2b_closed_loop_20s_contacts.{md,tex}`.

| Method | agents in collision ≤0.4 m @20 s (%) | @8 s (%) | ADE 20 s (m) | scored agents @20 s | Source lines |
|---|---|---|---|---|---|
| Ground truth (recorded) | 33.1 | 26.7 | – | 438 | BENCH_CL:16,13 |
| Constant velocity | 30.8 | 37.4 | 2.537 | 438 | BENCH_CL:11,8 |
| SocialVAE (official) @1.6 s | 46.8 | 45.5 | 2.731 | 438 | BENCH_CL:31,28 |
| Trajectron++ (official, observed-only) @1.6 s | 46.2 | 46.5 | 3.948 | 438 | BENCH_CL:71,68 |
| AgentFormer (official) @1.6 s | 66.0 | 48.9 | 3.886 | 438 | BENCH_CL:6,3 |
| MoFlow (official) @1.6 s | 50.0 | 47.6 | 5.144 | 438 | BENCH_CL:21,18 |
| Social-GAN (official) @1.6 s | 71.7 | 59.0 | 4.161 | 438 | BENCH_CL:26,23 |
| STARS no-ETH/UCY (older, 5 ds incl. ATC) @1.6 s | 26.8 | 32.1 | 2.626 | 438 | BENCH_CL:46,43 |
| STARS no-ETH/UCY, native 0.4 s loop | 24.9 | 29.4 | 2.833 | 438 | BENCH_CL:56,53 |
| STARS LOO (open-loop FT only) @1.6 s | 32.1 | 34.3 | 2.808 | 438 | BENCH_CL:36,33 |
| STARS LOO, native | 42.5 | 44.0 | 5.447 | 438 | BENCH_CL:41,38 |
| STARS pooled, native [LEAK: hotel/univ/zara1] | 28.3 | 33.2 | 2.390 | 438 | BENCH_CL:61,58 |
| STARS STEPS-only, native | 24.0 | 33.5 | 2.555 | 438 | BENCH_CL:66,63 |
| STARS no-ETH/UCY + oracle goal †, native | 18.5 | 26.9 | 1.773 | 438 | BENCH_CL:51,48 |

**Check of "46–72% for rolled-out forecasters vs 33% for real pedestrians".** At 20 s the five official published
forecasters range from **46.2% (Trajectron++) to 71.7% (Social-GAN)**; ground truth 33.1%
(`closed_loop_metrics.csv`, rows above). So "46–72%" is correct after rounding (46.2 → 46, 71.7 → 72) **only for the five
published baselines** (SocialVAE 46.8, Trajectron++ 46.2, AgentFormer 66.0, MoFlow 50.0, Social-GAN 71.7); CV is 30.8%; the (older) non-privileged STARS rows
24.0–42.5% (STARS + oracle goal† 18.5%). The phrase originates in `stars-final/docs/results/forecasting_benchmark/README.md:104`.

**Definition** (`simplenavsim.realism.metrics.collisions`, `forecast_bench/report.py:257`): an agent is "in collision"
if its centre comes within **≤ 0.4 m (= 2 × 0.2 m body radius)** of any other *scored, simulated* agent at the same step,
at any step up to the horizon; **observed walking groups are NOT excluded**; rate = agents in collision / scored agents
(**per agent**), micro-averaged over the 5 scenes and the rollout seeds. Scored agents at 20 s = those whose recorded track
covers 20 s (438), so the population differs per horizon.

**Limitations.** Separate harness (`forecast_bench/closed_loop.py`, not the realism simulator of Table 1); windows every
10 s; **2 rollout seeds × 1 sample**, one checkpoint per method and fold (n = 1); **no CIs, no paired tests**; receding
horizon @1.6 s (predict 12 steps, execute 4) for all published methods — a protocol of ours, not theirs; groups not
excluded, so the real rate (33.1%) includes walking groups; the STARS rows are older models (5 training datasets
including ATC; LOO = open-loop fine-tune only), not STREAM A/B/RFT; the report's "MoFlow pending" sentence is stale
(MoFlow rows exist). Not comparable with Table 1 contacts (different radius semantics, group handling, windows).

---

## Method and dataset facts (prose verification)

### Per-agent node motion features (STREAM encoder)

Source: `stars-final/src/baselines/stars_ma_graph.py`: `node_features` lines 105–114; the module docstring (lines 10–20);
`NODE_FEATURE_NAMES` (line 34); `build_graph` (lines 164–200).
- There are **7 features per observed step** (8 steps at 0.4 s): `[x, y, vx, vy, speed, cos(Δθ), sin(Δθ)]`.
- **Frame:** each agent's own **local frame**, the same for all of its steps. The origin is the agent's **last observed
  position** (`origin = xy[-1]`). The x axis points along its **last observed heading** (`heading = theta[-1]`).
  The features therefore do not depend on the scene frame.
- `x, y`: the observed positions minus the origin, rotated by −heading (`rotate(xy − origin, −heading)`).
- `vx, vy`: the finite difference of the local positions divided by `dt` (m/s; dt = 0.4 s on ETH/UCY and on the 2.5 Hz
  training data). **Step 0 has velocity 0.**
- `speed`: ‖(vx, vy)‖.
- `cos(Δθ), sin(Δθ)`: Δθ = the heading at each step minus the last heading.
- **Heading θ:** the direction of travel (`headings_from_motion(..., backfill=True)`, lines 74–97). Each step takes the
  angle of the last non-zero displacement (|dx| + |dy| > 1e-8). Steps before an agent's first movement take that first
  movement's direction (STARS's original rule uses the scene x axis there). An agent that never moves has θ = 0.
- **Missing steps** are first filled by linear interpolation per agent, held constant at the ends (`fill_observed`,
  lines 45–71). The validity mask is passed separately (`valid_mask`).
- **Nodes** are agents visible at the last observed step and seen at least `MIN_HISTORY_POINTS` = 2 times
  (`stars_data.py:24`; `select_agents`).
- **Edges** (separate from the node features) carry STARS's 8-channel SE(2) features. The graph is kNN-24 within 10 m
  at the last observed step (`knn: 24`, `radius: 10.0` in `ep_pre4_s1/config.json`).
- The A/B runs use the node features: `encoder_recipe.use_node_features: true`.
- The "− node motion features" ablation (S3 `nf_*`) uses the E3nf encoder: edge-only SSL with the same schedule,
  per `stars_diversity` README line 176.

### Goal definition: training vs closed-loop evaluation

**STREAM itself (A, B, A', B', +RFT, all hybrids) reads no goal.**
- `decoder_recipe.goal: false` and `goals: false` in `stars-ethucy-protocol/experiments/stars_ma/runs/ep_pre4_s1/config.json`.
- The default is `"goal": False` (`stars_ma_model.py:63`).
- The hybrid executors read no oracle goal either (`hybrid.py:4–5`).

Only the **goal-conditioned STARS†** row (`cvae_noethucy_goal`; older model, 5 datasets including ATC, seed 42, n = 1)
uses a goal.

**Goal during training** (`stars_ma_batch.py:49–51, 149–175`; `train_stars_ma.py:199–203, 377–380`):
- A node's goal is **the last observed position of that node's track in the whole (continuous) recording**
  (`recording_track_ends`), **not the window end**.
- It is expressed in the scene frame, with columns `x, y, valid, step offset after the last observed step`.
- `goal_features` (`stars_ma_model.py:78–87`) feeds the decoder four values:
  - (dx, dy) = goal minus current position, in the agent's local frame, divided by 10 m (`GOAL_SCALE`);
  - the distance;
  - a valid flag.
- `--goal-beyond-horizon` would mark goals reached within the 12-step horizon as invalid, removing a leak: such a
  goal equals a supervised future position. **It was not set for `cvae_noethucy_goal`:**
  - its `config.json` has `"goal_beyond_horizon": null`;
  - its log shows `"goal_valid": 1.0`.

  That model therefore also trained on goals that lie inside the forecast window.

**Goal in closed-loop evaluation** (`simplenavsim/realism/data.py:1–16, 59–73, 115`):
- `Window.goal` = **the last recorded position of each cohort track in the recording** (`recording.tracks[i][1][-1]`).
- An agent is **scored** at horizon H only if all 8 history steps exist, its track is continuous through t0 + H, and
  **the track continues past t0 + H** (`end_step > t0 + H`). The oracle goal therefore always lies beyond every scored
  position.
- **Who reads it:**
  - SFM† and ORCA† (oracle goal; privileged);
  - the goal-conditioned STARS†.
- **Who does not:**
  - "SFM/ORCA, CV goal" use the non-privileged goal `obs_last + v_last × 12 s` (`hybrid.py:164–168`);
  - CV, STREAM and every hybrid read no goal.

### Soft-ORCA execution filter: exact parameters

Sources: `stars-final/src/simplenavsim/realism/hybrid.py:84–112`; `sim.py:67, 70, 168, 346–353`;
`pedestrians/orca.py:42–53`; `results/stars_final_2026-11-24/calibration/calibration.json` (`orca`, `hybrid.orcas`,
`soft_grid`); `stars_final README.md:119–143`.

| Parameter | Value | Source |
|---|---|---|
| Spec | `{"kind": "orca", "subgoal": 1, "radius": 0.15, "gap": 0.4}` | calibration.json `hybrid.orcas` |
| ORCA agent radius | **0.15 m** (pairwise 0.30 m). The hard filter uses 0.2 m (pairwise 0.4 m), from the calibrated `orca.radius`. | calibration.json; `sim.calibrated` |
| Time horizon | **5.0 s** (calibrated `orca.time_horizon`) | calibration.json `orca` |
| Neighbour distance | **5.0 m** (calibrated; overrides `ORCA_PUBLISHED`'s 10 m) | calibration.json `orca`; `sim.py:168, 352–353` |
| Max neighbours | 10 | `ORCA_PUBLISHED` (`sim.py:168`) |
| Preferred velocity | `subgoal = 1`: STARS's proposed next step / 0.4 s | `hybrid.py:40–43, 99` |
| Max speed | corrected agents: max(1.3 × mean observed speed (≥ 0.5 m/s), ‖preferred velocity‖), i.e. no speed governor below the STARS step's speed. Uncorrected agents execute the STARS step unchanged. | `hybrid.py:94, 101, 106`; `orca.py:48` |
| "Soft" (gap) | the gap is **0.4 m**. At each 0.4 s step, each agent's proposed next position is `pos + pref·0.4 s`. An agent is **ORCA-corrected only if its proposed position comes within 0.4 m of another agent's proposed position** (decided once per step). Every other agent ("free") has its velocity overwritten by its preferred velocity at every substep. ORCA is still solved for all agents, so free agents act as moving neighbours for the corrected ones. | `hybrid.py:101–110` |
| Substeps | **4 × 0.1 s** per 0.4 s step | `sim.py:70` |
| Obstacles | none (`obstacles=False`) | `sim.py:168` |
| Order with CV blend | `blendos` = CV blend (w = 0.75) first, then the soft filter on the blended step | calibration.json `hybrid.blendos` |

**Tuning** (`ethucy_benchmark.py:214–267`; `calibration.json soft_grid`):
- **Recordings:** the ETH/UCY *calibration* recordings only, **crowds_zara03, arxiepiskopi1 and uni_examples**
  (152 windows). These are never a test scene, but they are ETH/UCY data.
- **Base:** STARS A, seed 1, with rollout seeds 0–1.
- **Grid:** r ∈ {0.05, 0.075, 0.1, 0.125, 0.15, 0.2} × gap ∈ {none, 0.4, 0.6, 1.0}.
- **Rule** (fixed before the run):
  1. a combination is admissible if its micro ADE at 8 s is at most 0.01 m above the hard filter's;
  2. among those, the smallest |contact rate < 0.4 m − recorded rate| wins;
  3. combinations within 1 point of that are ranked by the W1 of the NN distance.
- **Chosen r = 0.15, gap = 0.4.** On the calibration recordings: ADE 8 s 1.216; contacts < 0.2 / < 0.4 m 0% / 7.7%, against
  5.1% recorded < 0.4 m; W1 NN 0.213.
- The SFM/ORCA physics constants come from the same 3 recordings (objective: micro ADE at 8 s):
  - SFM: `ped_strength` 1.0, `ped_range` 0.2, `tau` 1.0;
  - ORCA: `time_horizon` 5.0, `neighbor_dist` 5.0, `radius` 0.2.
- These SFM/ORCA values are identical in `stars-hybrid/results/stars_hybrid_2026-11-23/calibration/calibration.json`,
  checked with `diff` (the stars_hybrid file lacks only `orcas`/`blendos`).
- **Docstring caveat:** `hybrid.py:14–15` says the uncorrected agents are "speed-capped as in ORCA". The code (lines
  106 and 110) executes their preferred velocity unchanged. The README (line 123) agrees with the code: "no speed governor".

### Dataset summary: STEPS, PTDPES, MADRAS, Grand Central (pretraining data of A/B)

All four are stored at **2.5 Hz** canonical (`docs/data_pipeline.md:7–8`).
- **STARS-MA training windows** of A (seed 1, `ep_pre4_s1/training.log` line 4): **175,538** in total. Validation:
  19,622 windows over the same 4 datasets.
- These are STARS-MA "unique" scene windows, far fewer than the dense per-target forecast windows of the split manifests.

| | STEPS | PTDPES | MADRAS | Grand Central |
|---|---|---|---|---|
| Setting (repo docs) | one fixed indoor atrium (own recordings; tracker exports) | 39 public squares (scene_id = physical square) | 1 scene (TopView + 3 LargeView products) | 1 scene, Grand Central Station NYC main concourse |
| Source frame rate | ~20 Hz tracker (every 8th frame kept) | 2 Hz published CSVs (linearly resampled within segments to 2.5 Hz) | TopView 30 Hz, LargeView 10 Hz | 25 Hz video, manual annotation, linear interpolation every 10 frames |
| Recording duration (h) | 31.870 converted (`steps_paper_stats.json`); 32.8 h in the raw release (197 recordings, 2,358,311 frames; `docs/steps_release.md`) | 184.889 | 0.439 | 1.333 |
| Raw trajectories (distinct track ids) | 25,997 (16,844 usable ≥ 20 samples) | 344,056 (203,230 usable) | 7,010 (5,003 usable) | 17,862 (13,867 usable). OpenTraj lists 12,684 peds; our converter splits tracks at gaps > 20 frames. |
| Total trajectory duration (h) | n/a in summary | 2909.115 | 30.089 | 95.105 |
| Split strategy | grouped by scene_sequence (seed 42) | grouped by scene_sequence | grouped by scene_sequence | **temporal 40 / 10 / 50 %** (`src/datasets_preprocessing/grand_central/splits.json`) |
| Scene sequences train / val / test | 157 / 20 / 20 | 264 / 59 / 59 | 10 / 1 / 1 | 1 recording, split in time |
| Tracks train / val / test | 20,517 / 2,770 / 2,710 | 250,295 / 47,023 / 46,738 | 6,060 / 673 / 277 | 17,862 (grouped manifest: all train) |
| Dense forecast windows train / val / test (manifest) | 2,830,340 / 399,613 / 298,117 | 11,005,582 / 1,820,777 / 1,862,312 | 150,908 / 4,342 / 3,292 | 195,598 / 71,259 / 304,768 (temporal) |
| STARS-MA train windows used by A | 76,675 | 90,972 | 3,110 | 4,781 |
| Citation / URL in repo | none (own dataset; `docs/steps_release.md`) | https://www.nature.com/articles/s41597-026-06686-6 (`PTDPES/source.json` `article`) | https://doi.org/10.5281/zenodo.13830435 (`madras/README.md`) | archive https://www.dropbox.com/s/7y90xsxq0l0yv8d/cvpr2015_pedestrianWalkingPathDataset.rar (`grand_central/source.json`); paper Yi, Li & Wang, CVPR 2015 (BibTeX from OpenTraj, in `refs.bib`) |

Sources:
- the split manifests `datasets/{steps,PTDPES,madras}/split_manifests/grouped-seed42.md`;
- `datasets/grand_central/split_manifests/{grouped,temporal}-seed42.json|md`;
- `paper/stats/{steps,ptdpes,madras,grand_central}_paper_stats.json` (hours, raw/usable trajectories);
- `paper/stats/opentraj_dataset_summary.csv` (total trajectory duration; STEPS not in it);
- `src/datasets_preprocessing/*/README.md` and `source.json`.

**Not verified:**
- the "prior work" behind Grand Central's 40/10/50 split: `splits.json` says "the citation for 'prior work' is still to be supplied";
- the PTDPES and MADRAS paper BibTeX: only the URL/DOI is in the repo, so no BibTeX was added;
- any STEPS publication.

### BibTeX

`refs.bib` holds these entries, each copied verbatim from the official repo README (local checkout, source line range in
a comment above each entry):
- MoFlow (CVPR 2025): `references/moflow/README.md:259–266`;
- SocialVAE: README lines 14–22, with the leading 4-space indentation removed;
- AgentFormer: README lines 88–93;
- Social-GAN: README lines 26–32;
- Grand Central: `opentraj/datasets/GC/ReadMe.md:56–62`.

**Trajectron++:** the repo README (@1031c7b) has no BibTeX. The entry was fetched from https://arxiv.org/bibtex/2001.03093.
It is an arXiv `@misc` entry, and no conference-version entry was verified.

---

## Not available / caveats

1. **The ladder (S1) had no paired CIs.** They are [computed] here from the saved ladder predictions with
   `protocol.paired`. Under the claim rule (pooled CI excludes 0 and the seeds agree):
   - L5 − L4 −0.050 [−0.056, −0.042]: significant in each seed;
   - L4 − L3 significant;
   - L0 − CV +0.046 [+0.026, +0.066]: significant, so original STARS is worse than CV;
   - L1 − L0, L5 − L5 scratch and L6 − L5: n.s.

   The prelim package's "seed-std" verdicts for these rungs are now superseded by paired CIs.
2. **S4 (stars_final) has per-seed CIs only, no pooled CI.** Its Δ is the mean of the three per-seed differences.
   The "95% CI of Δ" column therefore points to the per-seed CIs.
3. **Row 4 (pretraining vs scratch):** the seeds are not matched (B 1–3 vs scratch 0–2), so the CI pools seeds and no
   per-seed check is possible.
4. **Row 6b (CVAE vs deterministic, closed loop):** only KL 0.03 + RFT was run in closed loop, and KL 0.08 was not.
   - The closed-loop rows use 4× least-colliding oversampling.
   - Per-seed differences are recomputed from the 3-decimal per-seed values.
   - There is no closed-loop contact < 0.4 m with groups excluded for the S3 families; only "agents in collision"
     (≤ 0.4 m, groups included) and contact < 0.2 m exist in `family.csv`.
5. **Mean-speed drift (row 7)** has no CI in any source.
6. **The open-loop effect of RFT** exists only for seed 1 (`ethucy_protocol` README lines 57–58). It is not in Table 1.
7. **No MoE closed loop. No CV-blend open loop** (the blend is an executor only).
8. **Diffusion:** older STEPS-only base, n = 1.
   - Open-loop paired CI vs its CVAE base: [computed].
   - Closed loop: the source has paired CIs only vs CV, so only absolute CIs are given.
9. **Table 2 contacts:** the per-(agent, sample) definition at 4.8 s, groups excluded, with GT [computed]. They differ from:
   - Table 1's closed-loop contacts (per agent at 8 s, simulated);
   - Table 2b's ≤ 0.4 m "agents in collision" (groups included).

   Do not compare across tables. Collision radius semantics: Table 2 uses strict < 0.2 / 0.4 m centre distance;
   Table 2b uses ≤ 0.4 m.
10. **Table 2 baselines** are one official checkpoint per fold, so they have no seed sd. MoFlow's released checkpoints
    reproduce slightly worse than its paper on univ / zara1 (benchmark report).
11. **The 20 s contact claim** comes from a separate harness:
    - 2 rollout seeds, n = 1, no CIs;
    - receding horizon at 1.6 s;
    - groups not excluded;
    - older STARS rows.

    The range 46.2–71.7% covers the 5 published baselines only.
12. **The executor/physics parameters** were tuned on ETH/UCY calibration recordings, which are not test scenes. The
    "zero-shot" A + executor rows therefore used 152 ETH/UCY calibration windows for tuning.
13. **KDE NLL jitter differs:** 1e-8 in S2 and 1e-6 in S3/S1. NLL is used only within a study.
14. **Not compiled:** no LaTeX is installed. The tables need `\usepackage{booktabs}`. The long Table 1 / appendix `.tex`
    files truncate the row labels; the `.md` files are the complete versions.
15. **Concurrent runs:** `results/paper_runs_2026-11-27/`, by another agent, was not read or touched. Any new runs
    there may supersede gaps 4–7.
