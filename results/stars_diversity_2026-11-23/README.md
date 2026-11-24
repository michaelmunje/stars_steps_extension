# How should STARS produce diverse samples? Sampling approaches on ETH/UCY leave-one-scene-out (open loop)

Branch `stars-diversity` (from `ethucy-protocol`, with `stars-ablation` merged), 2026-11-19 to 11-23.

**Status of this page:** the first open-loop comparison. Closed loop is not run yet; it is proposed below with a
compute estimate. Bagged ensemble and the no-node-feature base are still running and are not in the tables yet.

![single-sample ADE vs diversity and calibration](ade_vs_diversity.png)

## Question and answer

**Question.** On the same base, which sampling mechanism gives diverse samples at the smallest cost in
single-sample accuracy? The base is original STARS plus the clear wins.

**Answer, from the open-loop data so far.** No approach gets diversity for free. The approaches sit on one trade-off
curve, and the CIs separate them clearly:

| approach | single-sample ADE@4.8 vs deterministic base | spread @4.8 s | KDE NLL @4.8 s |
|---|---|---|---|
| Deep ensemble M=5 | **no significant difference** (−0.001 m [−0.007, +0.003]) | 0.15 m | 10.8 (poorly calibrated) |
| Mixture of experts | +0.006 m (1 seed so far) | 0.13 m | 12.9 |
| Multi-hypothesis K=6 | +0.054 m [+0.044, +0.067] | 0.40 m | 6.4 |
| CVAE KL 0.08 (B') | +0.114 m [+0.106, +0.121] | 0.74 m | 3.4 |
| CVAE KL 0.03 | +0.158 m [+0.151, +0.164] | 0.85 m | **1.8** (closest to the baselines' 1.0–1.5) |

- **Diversity at no accuracy cost: the deep ensemble.** It is the only approach with no significant single-sample
  ADE/FDE cost. It also gives:
  - a better most-likely prediction (the ensemble mean): −0.013 m [−0.016, −0.010];
  - fewer collisions: −0.6 points [−0.9, −0.2].

  Its diversity is small, though: a spread of 0.15 m, and a KDE NLL of 10.8 because the 20 samples are too narrow.
- **Calibrated diversity: the CVAE at low KL.** Only the CVAE gives samples as wide as the errors. KL 0.03 has the
  best NLL (1.8, against 3.4 at KL 0.08). The cost is large: +0.16 m single-sample ADE against the deterministic base.
- **In between: the multi-hypothesis head.**
  - Against the CVAE (KL 0.08) it gives up calibration (NLL +3.0) to gain accuracy (single-sample ADE −0.059 m).
  - Against the ensemble it is less accurate (+0.054 m) but more diverse (spread 0.40 vs 0.15 m).
- **Mixture of experts.** Only seed 3 is in so far. It is about as accurate as the ensemble but less diverse.
  - The gate is close to uniform: on held-out pretraining windows it is barely better than uniform over the experts
    (expected ADE 0.419 vs 0.421).
  - Refitting the gate on the fold's val split makes it pick one expert (spread 0) and makes it worse.
  - Per-dataset experts therefore do not add the diversity the idea assumed.

**Base confirmation.** The deterministic GRU base is more accurate than every sampling approach and than constant
velocity: 0.463 vs CV 0.534 at 4.8 s, and 0.109 vs 0.111 at 1.2 s.
- STARS's linear head with the same fine-tuned encoder is level on ADE (0.463, seed 1) and slightly better on FDE
  (0.964 vs 0.974).
- With one seed, **no significant difference** can be claimed yet. Seeds 2 and 3 were held back for budget.

(Tables, CIs and per-scene values: below and in `tables.md` / `paired.csv`.)

## Setup

- **Benchmark and metrics:** the agreed protocol. ETH/UCY LOSO with the standard Social-GAN / SocialVAE files,
  8 obs / 12 pred at 0.4 s; scored agents are those present in all 20 frames.
- **Metrics,** at 1.2 / 2.4 / 3.6 / 4.8 s (`src/forecast_bench/diversity_report.py`):
  - single-sample ADE/FDE (mean over the K = 20 draws), the primary metric;
  - most-likely ADE/FDE;
  - KDE NLL (`ablation_report.kde_nll`: Scott bandwidth, +1e-6 m² on the diagonal, clip −20);
  - collision rate at 0.2 m;
  - sample spread: per agent, the RMS distance of the 20 samples to their mean at 4.8 s, median over agents, mean
    over scenes;
  - minADE20, for the published-methods comparison only.
- **Uncertainty:** mean ± std over 3 seeds (for ensembles, 3 realisations with disjoint members). Paired 95%
  block-bootstrap CIs use blocks of 50 window starts, 2000 reps; per-seed differences are listed next to them.
- **NLL code:** the NLL values use the ablation code. B' therefore reads 3.39 (no oversampling) here, against 3.74 in
  `ethucy_protocol`, whose KDE regulariser is 1e-8.
- **Inference:** all sampled rows use least-colliding selection: 4 × 20 joint draws, keeping the 20 with the fewest
  non-group close pairs per scene. Rows without it are listed as sensitivity rows.
- **Shared base pipeline** for every new model:
  - SSL encoder `E3_s{1,2,3}_long` (branch `stars-ablation`);
  - **stage A:** supervised training on the 4 big datasets (STEPS, PTDPES, Madras, Grand Central train splits;
    `configs/stars_ma/four_no_ethucy.yaml`) with the encoder fine-tuned at 0.1 × LR. This is A''s recipe (decoder
    512, dropout 0.0633, LR 3e-4 cosine, 24-NN / 10 m) with these deviations:
    - **20 epochs instead of A''s 60**, for budget;
    - KL warm-up of 4 epochs;
    - selection on the macro validation single-sample ADE;
  - **LOSO:** per fold, B''s chosen `loso_ts_s<k>` configuration as a FIXED config (LR, encoder-LR multiplier,
    10/30 epochs, patience 8). There is no re-sweep. The epoch is selected on the fold's val single-sample ADE.
    Member seed s uses SSL encoder and config k = ((s−1) mod 3) + 1.
- **Schedule control:** CVAE KL 0.08 trained with the 20-epoch schedule (seed 1) is close to the reused 60-epoch B'
  (0.586 vs 0.576 ± 0.007 single-sample ADE; NLL 3.80 vs 3.44 ± 0.32). The shorter schedule costs the CVAE about
  0.01 m, which does not change any ranking above.

### Variants (only the sampling mechanism differs)

| # | variant | how a sample is drawn | runs |
|---|---|---|---|
| 0 | deterministic GRU (base) | – (K = 1) | `det_s1..3` |
| 0 | linear head (STARS probe on [z_i, mean z_neighbours, history_i]), fine-tuned encoder | – | `lin_s1` |
| 1 | deep ensemble M = 5 | per agent, a member drawn uniformly; the member's prediction for that agent (members predict the whole scene) | `det_s{5r−4..5r}`, r = 1, 2, 3 |
| 2 | bagged ensemble M = 5 | as 1; each member's stage A on its own random 65% of the training windows | `bag_s1..5` (running) |
| 3 | mixture of experts | per agent, an expert drawn from the gate's softmax | experts `moe<dataset>_s<s>`, gate `gates/moe_s<s>.pt` |
| 4 | multi-hypothesis head, K = 6 | per agent, a mode drawn by its predicted probability | `mh_s1..3` |
| 5 | CVAE KL 0.08 / 0.03 | prior latent sample | B' `ep_loso_ts_s*` (reused), `cvae03_s1..3`, control `cvae08_s1` |

- **Mixture of experts:**
  - **Experts:** the shared stage-A model `det_s<s>`, fine-tuned (all weights, LR 1e-4) on one pretraining dataset:
    5 epochs for STEPS and PTDPES, 20 for Madras and Grand Central (selected on that dataset's val split). Each expert
    is then LOSO fine-tuned per fold like any model.
  - **Gate:** an MLP (128-128) on the shared model's per-agent decoder context plus its scene mean. It is trained with
    cross-entropy to each agent's best expert on the 4 datasets' val windows, using the pre-LOSO experts, and kept
    for ETH/UCY.
  - **Sensitivity rows:** gate refit per fold on the fold's val split with the LOSO experts; uniform over the experts;
    one expert per scene.
- **Multi-hypothesis head:**
  - a shared GRU decoder with a one-hot mode input, ahead of the social round;
  - a mode-probability MLP on the agent context;
  - loss: relaxed winner-takes-all (1 − ε on each agent's best mode by ADE, ε / 5 on the others, ε = 0.05) plus the
    cross-entropy of the mode logits to the best mode (weight 1);
  - the most-likely prediction is the most probable mode.
- **Ensembles and the mixture of experts:**
  - the most-likely prediction is the uniform ensemble's mean (ensembles) or the gate's argmax expert (mixture of
    experts);
  - sensitivity rows draw one member per scene.

## Tables

### Open loop at 4.8 s (5-scene mean, mean ± std over seeds / ensemble realisations)

| row | seeds | single-sample ADE | single-sample FDE | most-likely ADE | KDE NLL | collisions @0.2 m | sample spread (m) | minADE20 |
|---|---|---|---|---|---|---|---|---|
| Deterministic GRU (base) | 3 | 0.463 ± 0.005 | 0.974 ± 0.011 | 0.463 ± 0.005 | – | 0.050 ± 0.001 | 0.000 ± 0.000 | 0.463 ± 0.005 |
| CVAE KL 0.08 (B', 60 ep) | 3 | 0.576 ± 0.007 | 1.225 ± 0.015 | 0.462 ± 0.005 | 3.44 ± 0.32 | 0.037 ± 0.001 | 0.738 ± 0.030 | 0.239 ± 0.003 |
| CVAE KL 0.08 (20 ep) | 1 | 0.586 | 1.238 | 0.482 | 3.80 | 0.039 | 0.683 | 0.258 |
| CVAE KL 0.03 | 3 | 0.620 ± 0.004 | 1.313 ± 0.013 | 0.480 ± 0.002 | 1.83 ± 0.44 | 0.052 ± 0.002 | 0.846 ± 0.029 | 0.242 ± 0.005 |
| Multi-hypothesis K=6 | 3 | 0.517 ± 0.002 | 1.092 ± 0.007 | 0.486 ± 0.006 | 6.43 ± 0.21 | 0.043 ± 0.001 | 0.396 ± 0.021 | 0.297 ± 0.003 |
| Deep ensemble M=5 | 3 | 0.461 ± 0.001 | 0.969 ± 0.004 | 0.450 ± 0.002 | 10.75 ± 0.22 | 0.044 ± 0.001 | 0.147 ± 0.004 | 0.375 ± 0.003 |
| Mixture of experts (4 datasets) | 1 | 0.469 | 0.985 | 0.466 | 12.89 | 0.045 | 0.125 | 0.396 |
| Linear head (STARS probe), fine-tuned encoder | 1 | 0.463 | 0.964 | 0.463 | – | 0.042 | 0.000 | 0.463 |
| Deep ensemble, no oversampling | 3 | 0.462 ± 0.001 | 0.971 ± 0.003 | 0.450 ± 0.002 | 10.68 ± 0.22 | 0.051 ± 0.002 | 0.150 ± 0.004 | 0.375 ± 0.003 |
| Deep ensemble, one member per scene | 3 | 0.462 ± 0.001 | 0.970 ± 0.005 | 0.450 ± 0.002 | 13.44 ± 0.15 | 0.041 ± 0.001 | 0.100 ± 0.002 | 0.397 ± 0.004 |
| Deep ensemble M=3 | 3 | 0.464 ± 0.002 | 0.976 ± 0.006 | – | 13.57 ± 0.10 | 0.043 ± 0.002 | 0.125 ± 0.003 | 0.396 ± 0.005 |
| Multi-hypothesis, no oversampling | 3 | 0.518 ± 0.002 | 1.094 ± 0.007 | 0.486 ± 0.006 | 6.32 ± 0.21 | 0.055 ± 0.001 | 0.406 ± 0.021 | 0.292 ± 0.002 |
| CVAE KL 0.08 (B'), no oversampling | 3 | 0.580 ± 0.007 | 1.234 ± 0.016 | 0.462 ± 0.005 | 3.39 ± 0.32 | 0.055 ± 0.001 | 0.757 ± 0.033 | 0.239 ± 0.002 |
| CVAE KL 0.03, no oversampling | 3 | 0.623 ± 0.004 | 1.319 ± 0.013 | 0.480 ± 0.002 | 1.82 ± 0.43 | 0.073 ± 0.002 | 0.856 ± 0.026 | 0.243 ± 0.005 |
| MoE, no oversampling | 1 | 0.469 | 0.985 | 0.466 | 12.80 | 0.049 | 0.128 | 0.396 |
| MoE, gate refit on the fold's val split | 1 | 0.473 | 0.996 | 0.473 | 18.50 | 0.055 | 0.000 | 0.460 |
| MoE, uniform over experts | 1 | 0.469 | 0.985 | – | 12.50 | 0.044 | 0.135 | 0.395 |
| MoE, one expert per scene | 1 | 0.470 | 0.988 | 0.466 | 14.76 | 0.046 | 0.077 | 0.417 |
| Constant velocity | 1 | 0.534 | 1.148 | 0.534 | – | 0.069 | 0.000 | 0.534 |

### Single-sample ADE / FDE per horizon (m)

| row | 1.2 s | 2.4 s | 3.6 s | 4.8 s |
|---|---|---|---|---|
| Deterministic GRU (base) | 0.109 ± 0.001 / 0.165 ± 0.002 | 0.209 ± 0.002 / 0.387 ± 0.005 | 0.328 ± 0.004 / 0.661 ± 0.008 | 0.463 ± 0.005 / 0.974 ± 0.011 |
| CVAE KL 0.08 (B', 60 ep) | 0.118 ± 0.001 / 0.187 ± 0.001 | 0.246 ± 0.002 / 0.479 ± 0.005 | 0.403 ± 0.004 / 0.840 ± 0.010 | 0.576 ± 0.007 / 1.225 ± 0.015 |
| CVAE KL 0.08 (20 ep) | 0.123 / 0.196 | 0.254 / 0.490 | 0.412 / 0.851 | 0.586 / 1.238 |
| CVAE KL 0.03 | 0.127 ± 0.002 / 0.204 ± 0.003 | 0.266 ± 0.003 / 0.518 ± 0.003 | 0.435 ± 0.002 / 0.904 ± 0.008 | 0.620 ± 0.004 / 1.313 ± 0.013 |
| Multi-hypothesis K=6 | 0.116 ± 0.000 / 0.180 ± 0.001 | 0.230 ± 0.000 / 0.432 ± 0.001 | 0.365 ± 0.001 / 0.743 ± 0.003 | 0.517 ± 0.002 / 1.092 ± 0.007 |
| Deep ensemble M=5 | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.209 ± 0.001 / 0.387 ± 0.001 | 0.328 ± 0.001 / 0.658 ± 0.002 | 0.461 ± 0.001 / 0.969 ± 0.004 |
| Mixture of experts (4 datasets) | 0.111 / 0.169 | 0.212 / 0.392 | 0.333 / 0.669 | 0.469 / 0.985 |
| Linear head (STARS probe), fine-tuned encoder | 0.111 / 0.172 | 0.214 / 0.392 | 0.331 / 0.659 | 0.463 / 0.964 |
| Deep ensemble, no oversampling | 0.109 ± 0.000 / 0.166 ± 0.000 | 0.209 ± 0.000 / 0.387 ± 0.001 | 0.328 ± 0.001 / 0.659 ± 0.002 | 0.462 ± 0.001 / 0.971 ± 0.003 |
| Deep ensemble, one member per scene | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.210 ± 0.000 / 0.387 ± 0.000 | 0.328 ± 0.000 / 0.659 ± 0.002 | 0.462 ± 0.001 / 0.970 ± 0.005 |
| Deep ensemble M=3 | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.209 ± 0.001 / 0.388 ± 0.002 | 0.329 ± 0.002 / 0.662 ± 0.004 | 0.464 ± 0.002 / 0.976 ± 0.006 |
| Multi-hypothesis, no oversampling | 0.116 ± 0.000 / 0.180 ± 0.001 | 0.230 ± 0.000 / 0.433 ± 0.001 | 0.365 ± 0.001 / 0.744 ± 0.003 | 0.518 ± 0.002 / 1.094 ± 0.007 |
| CVAE KL 0.08 (B'), no oversampling | 0.118 ± 0.001 / 0.188 ± 0.002 | 0.248 ± 0.002 / 0.482 ± 0.006 | 0.406 ± 0.005 / 0.846 ± 0.011 | 0.580 ± 0.007 / 1.234 ± 0.016 |
| CVAE KL 0.03, no oversampling | 0.127 ± 0.003 / 0.204 ± 0.004 | 0.268 ± 0.003 / 0.520 ± 0.004 | 0.437 ± 0.003 / 0.908 ± 0.008 | 0.623 ± 0.004 / 1.319 ± 0.013 |
| MoE, no oversampling | 0.111 / 0.169 | 0.212 / 0.392 | 0.333 / 0.669 | 0.469 / 0.985 |
| MoE, gate refit on the fold's val split | 0.111 / 0.169 | 0.213 / 0.395 | 0.335 / 0.676 | 0.473 / 0.996 |
| MoE, uniform over experts | 0.112 / 0.169 | 0.213 / 0.393 | 0.333 / 0.669 | 0.469 / 0.985 |
| MoE, one expert per scene | 0.112 / 0.169 | 0.213 / 0.393 | 0.334 / 0.671 | 0.470 / 0.988 |
| Constant velocity | 0.111 / 0.178 | 0.230 / 0.442 | 0.372 / 0.770 | 0.534 / 1.148 |

### KDE NLL and collisions @0.2 m per horizon

| row | NLL 1.2 / 2.4 / 3.6 / 4.8 s | collisions 1.2 / 2.4 / 3.6 / 4.8 s |
|---|---|---|
| Deterministic GRU (base) | – / – / – / – | 0.005 / 0.016 / 0.036 / 0.050 |
| CVAE KL 0.08 (B', 60 ep) | 2.99 / 2.88 / 3.05 / 3.44 | 0.005 / 0.018 / 0.029 / 0.037 |
| CVAE KL 0.08 (20 ep) | 3.16 / 3.18 / 3.42 / 3.80 | 0.007 / 0.020 / 0.032 / 0.039 |
| CVAE KL 0.03 | 0.81 / 1.01 / 1.40 / 1.83 | 0.007 / 0.027 / 0.043 / 0.052 |
| Multi-hypothesis K=6 | 6.01 / 6.06 / 6.19 / 6.43 | 0.005 / 0.018 / 0.031 / 0.043 |
| Deep ensemble M=5 | 6.33 / 8.76 / 9.98 / 10.75 | 0.005 / 0.017 / 0.032 / 0.044 |
| Mixture of experts (4 datasets) | 9.25 / 11.24 / 12.25 / 12.89 | 0.004 / 0.017 / 0.032 / 0.045 |
| Linear head (STARS probe), fine-tuned encoder | – / – / – / – | 0.006 / 0.017 / 0.032 / 0.042 |
| Deep ensemble, no oversampling | 6.24 / 8.67 / 9.90 / 10.68 | 0.005 / 0.018 / 0.035 / 0.051 |
| Deep ensemble, one member per scene | 9.60 / 11.70 / 12.78 / 13.44 | 0.005 / 0.016 / 0.030 / 0.041 |
| Deep ensemble M=3 | 9.53 / 11.69 / 12.84 / 13.57 | 0.005 / 0.017 / 0.031 / 0.043 |
| Multi-hypothesis, no oversampling | 5.90 / 5.95 / 6.09 / 6.32 | 0.006 / 0.020 / 0.038 / 0.055 |
| CVAE KL 0.08 (B'), no oversampling | 2.93 / 2.83 / 3.01 / 3.39 | 0.006 / 0.022 / 0.041 / 0.055 |
| CVAE KL 0.03, no oversampling | 0.79 / 0.99 / 1.39 / 1.82 | 0.008 / 0.034 / 0.057 / 0.073 |
| MoE, no oversampling | 9.14 / 11.15 / 12.16 / 12.80 | 0.004 / 0.016 / 0.034 / 0.049 |
| MoE, gate refit on the fold's val split | 16.36 / 17.56 / 18.16 / 18.50 | 0.006 / 0.018 / 0.039 / 0.055 |
| MoE, uniform over experts | 8.85 / 10.83 / 11.85 / 12.50 | 0.005 / 0.017 / 0.032 / 0.044 |
| MoE, one expert per scene | 11.55 / 13.31 / 14.20 / 14.76 | 0.004 / 0.015 / 0.034 / 0.046 |
| Constant velocity | – / – / – / – | 0.009 / 0.028 / 0.050 / 0.069 |

Per-scene values and every paired difference (all variants vs the deterministic base and vs CVAE KL 0.08, all horizons; `*` = CI excludes 0): [`tables.md`](tables.md), `paired.csv`; raw: `per_fold_seed.csv`, `summary.csv`.

## Proposed next step: closed loop (not run; needs approval of the budget)

- **Variants:** the deterministic base, the deep ensemble, the multi-hypothesis head and CVAE KL 0.03. These are the
  end points and the middle of the trade-off; CVAE KL 0.08 B' + RFT already exists as seed 1.
- **Each one:** RFT per fold on the fold's 4 training scenes (`runs/stars_diversity/rft.sh`; B + RFT recipe), then
  the realism simulator. Each window uses the checkpoint that never saw its scene, with 5 rollout seeds and 4×
  oversampling.
- **Sampling in closed loop:** the simulator uses the same mixture / mode sampling. Each agent's member or mode is
  the inverse CDF of its current distribution at u = Φ(ε), with ε the simulator's AR(1) intent noise (ρ = 0.8).
  This is already implemented in `simplenavsim/realism/sim.py` and works with `mix:` checkpoint specs.
- **Reported:** ADE at 4.8 / 8 / 12 s, contacts, realism W1 (speed, acceleration, turning, NN distance), and the
  rollout diversity (mean pairwise endpoint distance between the 5 rollouts of a window).
- **Estimate:** 7 RFT models (base, 5 ensemble members, multi-hypothesis) plus CVAE KL 0.03, at about 0.15 GPU-h
  each, and about 1 GPU-h per method of simulation (549 windows × 5 seeds). That is about 5–6 GPU-hours.

## Compute

Up to this page: 19 thirty-minute 4-GPU debug jobs, 6.7 node-hours = **26.8 GPU-hours** (`sacct`, includes the smoke test, the
requeue overhead and idle tails). Throughput: two runs per GPU did not raise throughput (276 s vs 135 s per stage-A epoch),
so a 20-epoch deterministic stage A costs ~0.75 GPU-h and a multi-hypothesis one ~1.1 GPU-h. Still queued (unattended):
MoE seeds 1-2 (PTDPES expert, LOSO, gates, predictions; ~1.5 GPU-h), bagged ensemble (5 members, ~3 GPU-h), E3nf
SSL encoder + no-node-feature base, seed 1 (~2.4 GPU-h): ~7 GPU-h, about 34 in total before the closed loop.

## Commands

```bash
bash runs/stars_diversity/enqueue.sh                      # every request with its dependencies (runs/stars_diversity/queue)
nohup bash runs/stars_diversity/keeper.sh 2 &             # keeps <= 2 30-min debug nodes (8 workers, 2 per GPU)
# what the queue runs, e.g.:
bash runs/stars_diversity/stagea.sh det_s1 1 1 --decoder deterministic
bash runs/stars_diversity/stagea.sh mh_s1 1 1 --decoder multihyp --modes 6
bash runs/stars_diversity/stagea.sh cvae03_s1 1 1 --decoder cvae --cvae-latent-dim 64 --kl-weight 0.03
bash runs/stars_diversity/expert.sh steps 1 5 && bash runs/stars_diversity/gate.sh 1 pretrain
bash runs/stars_diversity/loso.sh det_s1 1                # fixed B' configs, then div_det_s1 predictions
bash runs/stars_diversity/predict.sh mix_ens_s1_os4 mix_ens_s1_mode mix_moe_s1_os4
python -m forecast_bench.diversity_report --out results/stars_diversity_2026-11-23
```
