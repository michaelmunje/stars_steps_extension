# How should STARS produce diverse samples? Sampling approaches on ETH/UCY leave-one-scene-out

Branch `stars-diversity` (from `ethucy-protocol`, with `stars-ablation` merged). Runs 2026-11-19 to 11-24.

![single-sample ADE vs diversity and calibration](ade_vs_diversity.png)

## Question

On one fixed base, which sampling mechanism gives diverse samples at the smallest cost in single-sample accuracy?
- The base is original STARS plus the clear wins: the SSL encoder, fine-tuned; supervised pretraining on the
  4 big datasets; LOSO; least-colliding selection; RFT in closed loop.
- The base itself is also confirmed: GRU vs linear head, and node features vs none.

Every row has 3 seeds unless it is marked otherwise. Conclusions use only differences whose 95% CI excludes 0 and
whose sign agrees across the seeds.

## Conclusions

### 1. Open loop: diversity costs single-sample accuracy in proportion to how wide the samples are

Paired differences vs the deterministic base at 4.8 s, with 95% block-bootstrap CIs. The seed column lists the
seed-matched differences.

| approach (3 seeds) | single-sample ADE@4.8 | seeds | sample spread @4.8 (m) | KDE NLL @4.8 |
|---|---|---|---|---|
| Deep ensemble M=5 | −0.001 [−0.007, +0.003], **no significant difference** | −0.006 +0.005 −0.002 | 0.15 | 10.8 |
| Mixture of experts | +0.005 [+0.001, +0.007] | +0.002 +0.008 +0.004 | 0.12 | 13.4 |
| Multi-hypothesis K=6 | +0.054 [+0.044, +0.067] | +0.049 +0.060 +0.054 | 0.40 | 6.4 |
| CVAE KL 0.08 (B') | +0.114 [+0.106, +0.121] | +0.116 +0.113 +0.111 | 0.74 | 3.4 |
| CVAE KL 0.03 | +0.158 [+0.151, +0.164] | +0.152 +0.161 +0.160 | 0.85 | **1.8** |

- **Diversity at no accuracy cost: the deep ensemble.** It is the only approach with no significant single-sample
  ADE/FDE cost at any horizon. It also improves two things, consistently in all 3 seeds:
  - the most-likely prediction (the member mean): −0.013 m [−0.016, −0.010];
  - collisions: −0.6 points [−0.9, −0.2].

  But its diversity is small: a spread of 0.15 m, against 0.74 m for the CVAE, and a KDE NLL of 10.8. The samples
  are far narrower than the errors.
- **Calibrated diversity: the CVAE at low KL.** Only the CVAE produces samples as wide as the errors.
  - KL 0.03 has the best NLL: 1.8, against 3.4 at KL 0.08 (−1.6 [−1.8, −1.4]). The published baselines are at
    1.0–1.5.
  - It costs +0.16 m single-sample ADE against the deterministic base, and +0.044 against KL 0.08.
- **In between: the multi-hypothesis head (K = 6).**
  - Against the CVAE (KL 0.08): more accurate (single-sample ADE −0.059 [−0.066, −0.050]), less calibrated
    (NLL +3.0).
  - Against the ensemble: less accurate (+0.054 m), more diverse (spread 0.40 vs 0.15 m).
- **The mixture of experts adds nothing over the ensemble.** Against the deep ensemble it is slightly worse in
  single-sample ADE (+0.006 [+0.003, +0.009]), less diverse (mean spread −0.05 m) and worse calibrated (NLL +2.7),
  in all 3 seeds. Its gate is close to uniform:
  - on the pretraining val windows it picks the best expert for 37% of agents, and its expected ADE is 0.419 vs
    0.421 for uniform weights (seed 3);
  - the uniform-weights row is equal to the gated row on test;
  - refitting the gate on the fold's val split collapses it onto one expert (spread 0, single-sample ADE +0.008 vs
    the base).

  Per-dataset experts fine-tuned from one shared model, then LOSO-tuned on the same ETH/UCY data, differ too little
  to give diversity.
- **Bagging (65% subsets; 1 realisation of 5 members, marked 1 seed) behaves like the deep ensemble:**
  - single-sample ADE vs base: −0.002 [−0.007, +0.002];
  - spread 0.14 m (median), against 0.15 m;
  - KDE NLL 11.3, against 10.8.

  Training on data subsets does not add diversity beyond what different seeds give.

### 2. Closed loop: every sampled variant beats the deterministic model, and the order changes

Setup: realism simulator, 549 windows, per-scene LOSO + RFT checkpoints. Each family has 3 model seeds × 5 rollout
seeds with 4× oversampling. CIs are paired 20-s-block bootstraps.

| family (3 model seeds) | ADE 4.8 s | ADE 8 s | ADE 12 s | contact < 0.2 m (8 s) | rollout diversity at 8 s |
|---|---|---|---|---|---|
| Deterministic GRU + RFT | 0.549 | 1.048 | 1.713 | 11.0% | 0 |
| Deep ensemble M=5 + RFT | 0.520 | 0.986 | 1.615 | **8.1%** | **0.72 m** |
| Multi-hypothesis K=6 + RFT | 0.535 | 1.016 | 1.649 | 11.9% | 0.46 m |
| CVAE KL 0.03 + RFT | **0.506** | **0.973** | **1.600** | 10.4% | 0.58 m |
| Constant velocity | 0.497 | 0.907 | 1.428 | 14.6% | – |

**Deterministic vs sampled.** The deterministic model is the worst STARS closed-loop row, although it is the best in
open loop. The sampled ones beat it at 4.8 and 8 s, consistently in all 3 seeds:
- CVAE KL 0.03: −0.042 [−0.051, −0.034] at 4.8 s; −0.075 [−0.092, −0.057] at 8 s;
- deep ensemble: −0.029 [−0.036, −0.022] at 4.8 s; −0.061 [−0.078, −0.044] at 8 s.

At 12 s the pooled CIs exclude 0 but the seeds disagree (CVAE: +0.004, −0.338, −0.004), so no claim is made there.

**Ensemble vs CVAE KL 0.03.**
- ADE at 4.8 s: the ensemble is behind, +0.013 [+0.006, +0.021], in 3/3 seeds.
- ADE at 8 and 12 s: no significant difference.
- Contacts: the ensemble has the fewest of all STARS rows. Vs CVAE 0.03 it is −2.3 points [−3.0, −1.5] (3/3
  seeds). Vs the deterministic model the pooled CI is −2.9 points, but seed 3 is +0.2.
- The ensemble's rollouts are the most diverse in closed loop (0.72 m at 8 s). In the simulator the member is chosen
  with the AR(1) intent noise, so agents switch members over a rollout. Open-loop spread does not predict
  closed-loop rollout diversity.

**Multi-hypothesis.** It is not consistently better than the deterministic model (per seed at 8 s: −0.071, −0.076,
+0.054). It is behind the CVAE KL 0.03 at 4.8 s in pooled CIs, but the seeds disagree (−0.012, +0.035, +0.062).

**Against CV and the earlier B + RFT row.**
- All STARS rows stay behind constant velocity on closed-loop ADE, with fewer contacts.
- The earlier B + RFT row (CVAE KL 0.08, 60-epoch stage A, seed 1, `ethucy_protocol` run) had 0.489 / 0.953 / 1.587.
  It is not paired with this run, so it is not compared formally.

**Realism W1 at 8 s.** All four families are close: speed 0.519–0.534 m/s vs ground truth 0.466, and W1 speed
0.07–0.09. The deterministic model and the ensemble have the lowest NN-distance W1 (0.036, 0.034); the
multi-hypothesis head has the highest (0.057).

### 3. Base confirmation (3 seeds each)

- **GRU vs STARS's linear head** (fine-tuned encoder; seeds 1, 2, 3): **no significant difference**. Single-sample
  ADE@4.8 +0.006 [−0.000, +0.011] (per seed −0.003, +0.014, +0.007), FDE +0.001, collisions −0.3 points (CI covers
  0). By the user's rule, the original STARS head is therefore not displaced by the GRU. The GRU stays necessary only where the sampling mechanism lives in the decoder (CVAE, multi-hypothesis); a deep ensemble works with either head.
- **Node motion features vs none (E3nf encoder):** **clear evidence for node features** in this end-to-end setting. The model without them is worse at every horizon, in all 3 seeds: single-sample ADE@4.8 +0.018 [+0.011, +0.024] (per seed +0.014, +0.021, +0.017), FDE@4.8 +0.028 [+0.018, +0.040], and +0.007 [+0.005, +0.009] at 1.2 s. Collisions: no significant difference. Keep the node motion features. (The ablation ladder's L1 probe, with a frozen encoder and linear head, saw no difference; once the encoder is fine-tuned, they help.)
- **The deterministic base is more accurate than constant velocity in open loop** at every horizon: 0.463 vs 0.534
  at 4.8 s, and 0.109 vs 0.111 at 1.2 s.

### Recommendation (evidence only)

- **For a simulator that needs diverse rollouts at the least accuracy cost: the deep ensemble (M = 5).**
  - Open loop: no single-sample accuracy cost, a better most-likely prediction, fewer collisions.
  - Closed loop: better ADE than the deterministic model at 4.8 and 8 s, the fewest contacts, and the most rollout
    diversity.
  - The price is 5× the training and inference compute. Its open-loop samples are too narrow to be calibrated.
- **If calibrated open-loop distributions matter (NLL): the CVAE with a low KL weight (0.03).** It costs about
  0.16 m single-sample ADE in open loop, but it is the best STARS row in closed loop at 4.8 s.
- **Not supported by the evidence:**
  - a mixture of per-dataset experts with a learnt gate;
  - bagging on data subsets.

  Neither adds diversity or accuracy over a plain seed ensemble.

## Setup

- **Benchmark and metrics:** the agreed protocol. ETH/UCY LOSO with the standard Social-GAN / SocialVAE files,
  8 obs / 12 pred at 0.4 s; scored agents are those present in all 20 frames.
- **Metrics,** at 1.2 / 2.4 / 3.6 / 4.8 s (`src/forecast_bench/diversity_report.py`):
  - single-sample ADE/FDE (mean over the K = 20 draws), the primary metric;
  - most-likely ADE/FDE;
  - KDE NLL (`ablation_report.kde_nll`: Scott bandwidth, +1e-6 m² on the diagonal, clip −20). `ethucy_protocol`
    used 1e-8, so B' (no oversampling) reads 3.39 here vs 3.74 there;
  - collision rate at 0.2 m;
  - sample spread at 4.8 s: per agent, the RMS distance of the 20 samples to their mean; median over agents (table)
    or mean (CIs);
  - minADE20, for the published-methods comparison only.
- **Uncertainty:** mean ± std over 3 seeds (for ensembles, 3 realisations with disjoint members). Paired 95%
  block-bootstrap CIs use blocks of 50 window starts, 2000 reps. Each side is the per-agent mean over its seeds, so
  the CIs cover test-set variability. The seed-matched differences are listed beside them.
- **Inference:** sampled rows use least-colliding selection: 4 × 20 joint draws, keeping the 20 with the fewest
  non-group close pairs per scene. The tables also have rows without it.
- **Shared pipeline** for every new model:
  - SSL encoder `E3_s{1,2,3}_long`;
  - **stage A:** supervised training on STEPS, PTDPES, Madras and Grand Central (train splits) with the encoder
    fine-tuned at 0.1 × LR. This is A''s recipe (decoder 512, dropout 0.0633, LR 3e-4 cosine, 24-NN / 10 m) with
    these deviations:
    - **20 epochs instead of 60**, for budget;
    - KL warm-up of 4 epochs;
    - selection on the macro validation single-sample ADE;
  - **LOSO:** per fold, B''s chosen `loso_ts_s<k>` configuration, FIXED (no re-sweep). The epoch is selected on the
    fold's val single-sample ADE. Member seed s uses SSL encoder and config k = ((s − 1) mod 3) + 1.
- **Schedule control:** CVAE KL 0.08 with the 20-epoch schedule (seed 1, marked) scores 0.586 vs 0.576 ± 0.007 for
  the reused 60-epoch B'. That is about 0.01 m, smaller than every gap the conclusions use.
- **Closed loop:**
  - **RFT per fold** on the fold's 4 training scenes (`runs/stars_diversity/rft3.sh`; the B + RFT recipe: LR 5e-5,
    12 epochs, 12-step rollouts with curriculum, progress-matching term; selection on the fold's val 12-step
    closed-loop ADE, with epoch 0 = the input model). Every ensemble member is RFT-tuned separately.
  - **Sampling in the simulator:** the CVAE draws latents with AR(1) intent noise (ρ = 0.8). Ensemble members and
    multi-hypothesis modes are picked per agent by the inverse CDF of the current member / mode distribution at
    u = Φ(ε), with the same AR(1) noise ε.
  - **Rollout diversity:** the mean pairwise distance between the 5 rollouts' positions of each simulated agent
    (`runs/stars_diversity/cl_diversity.py`).

### Variants (only the sampling mechanism differs)

| # | variant | how a sample is drawn | runs |
|---|---|---|---|
| 0 | deterministic GRU (base) | – (K = 1) | `det_s1..3` |
| 0 | linear head (STARS probe on [z_i, mean z_neighbours, history_i]) | – | `lin_s1..3` |
| 0 | no node features (encoder E3nf: edge-only SSL, same schedule) | – | `nf_s1..3` |
| 1 | deep ensemble M = 5 | per agent, a uniformly drawn member's prediction (members predict the whole scene) | `det_s{5r−4..5r}`, r = 1..3 |
| 2 | bagged ensemble M = 5 | as 1; each member's stage A uses its own random 65% of the training windows | `bag_s1..5` (1 realisation) |
| 3 | mixture of experts | per agent, an expert drawn from the gate's softmax | experts `moe<dataset>_s<s>`, gates `gates/moe_s<s>.pt` |
| 4 | multi-hypothesis head, K = 6 | per agent, a mode drawn by its predicted probability | `mh_s1..3` |
| 5 | CVAE KL 0.08 / 0.03 | prior latent sample | B' `ep_loso_ts_s*` (reused), `cvae03_s1..3`; control `cvae08_s1` |

- **Mixture of experts:**
  - **Experts:** `det_s<s>`, fine-tuned (all weights, LR 1e-4) on one pretraining dataset: 5 epochs for STEPS and
    PTDPES, 20 for Madras and Grand Central (selected on that dataset's val split). Each expert is then LOSO-tuned
    per fold.
  - **Gate:** an MLP (128-128) on `det_s<s>`'s per-agent decoder context plus its scene mean. It is trained with
    cross-entropy to the best pre-LOSO expert on the 4 datasets' val windows, and kept for ETH/UCY.
  - **Sensitivity rows:** gate refit per fold; uniform over the experts; one expert per scene.
- **Multi-hypothesis head:**
  - a one-hot mode input to the GRU decoder, ahead of the social round;
  - a mode-probability MLP on the agent context;
  - loss: relaxed winner-takes-all (1 − ε on the best mode by ADE, ε / 5 on each other, ε = 0.05) plus the
    cross-entropy of the mode logits to the best mode;
  - the most-likely prediction is the most probable mode.
- **Ensembles:** the most-likely prediction is the member mean. A sensitivity row draws one member per scene.

## Open-loop tables

#### Open loop at 4.8 s (5-scene mean, mean ± std over seeds / ensemble realisations)

| row | seeds | single-sample ADE | single-sample FDE | most-likely ADE | KDE NLL | collisions @0.2 m | sample spread (m) | minADE20 |
|---|---|---|---|---|---|---|---|---|
| Deterministic GRU (base) | 3 | 0.463 ± 0.005 | 0.974 ± 0.011 | 0.463 ± 0.005 | – | 0.050 ± 0.001 | 0.000 ± 0.000 | 0.463 ± 0.005 |
| CVAE KL 0.08 (B', 60 ep) | 3 | 0.576 ± 0.007 | 1.225 ± 0.015 | 0.462 ± 0.005 | 3.44 ± 0.32 | 0.037 ± 0.001 | 0.738 ± 0.030 | 0.239 ± 0.003 |
| CVAE KL 0.08 (20 ep) | 1 | 0.586 | 1.238 | 0.482 | 3.80 | 0.039 | 0.683 | 0.258 |
| CVAE KL 0.03 | 3 | 0.620 ± 0.004 | 1.313 ± 0.013 | 0.480 ± 0.002 | 1.83 ± 0.44 | 0.052 ± 0.002 | 0.846 ± 0.029 | 0.242 ± 0.005 |
| Multi-hypothesis K=6 | 3 | 0.517 ± 0.002 | 1.092 ± 0.007 | 0.486 ± 0.006 | 6.43 ± 0.21 | 0.043 ± 0.001 | 0.396 ± 0.021 | 0.297 ± 0.003 |
| Deep ensemble M=5 | 3 | 0.461 ± 0.001 | 0.969 ± 0.004 | 0.450 ± 0.002 | 10.75 ± 0.22 | 0.044 ± 0.001 | 0.147 ± 0.004 | 0.375 ± 0.003 |
| Bagged ensemble M=5 (65%) | 1 | 0.461 | 0.961 | 0.449 | 11.26 | 0.045 | 0.138 | 0.379 |
| Mixture of experts (4 datasets) | 3 | 0.467 ± 0.002 | 0.983 ± 0.005 | 0.467 ± 0.001 | 13.41 ± 0.66 | 0.046 ± 0.001 | 0.115 ± 0.009 | 0.401 ± 0.005 |
| Linear head (STARS probe), fine-tuned encoder | 3 | 0.469 ± 0.005 | 0.976 ± 0.010 | 0.469 ± 0.005 | – | 0.047 ± 0.005 | 0.000 ± 0.000 | 0.469 ± 0.005 |
| No node features (E3nf) | 3 | 0.480 ± 0.002 | 1.003 ± 0.009 | 0.480 ± 0.002 | – | 0.049 ± 0.003 | 0.000 ± 0.000 | 0.480 ± 0.002 |
| Deep ensemble, no oversampling | 3 | 0.462 ± 0.001 | 0.971 ± 0.003 | 0.450 ± 0.002 | 10.68 ± 0.22 | 0.051 ± 0.002 | 0.150 ± 0.004 | 0.375 ± 0.003 |
| Deep ensemble, one member per scene | 3 | 0.462 ± 0.001 | 0.970 ± 0.005 | 0.450 ± 0.002 | 13.44 ± 0.15 | 0.041 ± 0.001 | 0.100 ± 0.002 | 0.397 ± 0.004 |
| Deep ensemble M=3 | 3 | 0.464 ± 0.002 | 0.976 ± 0.006 | – | 13.57 ± 0.10 | 0.043 ± 0.002 | 0.125 ± 0.003 | 0.396 ± 0.005 |
| Multi-hypothesis, no oversampling | 3 | 0.518 ± 0.002 | 1.094 ± 0.007 | 0.486 ± 0.006 | 6.32 ± 0.21 | 0.055 ± 0.001 | 0.406 ± 0.021 | 0.292 ± 0.002 |
| CVAE KL 0.08 (B'), no oversampling | 3 | 0.580 ± 0.007 | 1.234 ± 0.016 | 0.462 ± 0.005 | 3.39 ± 0.32 | 0.055 ± 0.001 | 0.757 ± 0.033 | 0.239 ± 0.002 |
| CVAE KL 0.03, no oversampling | 3 | 0.623 ± 0.004 | 1.319 ± 0.013 | 0.480 ± 0.002 | 1.82 ± 0.43 | 0.073 ± 0.002 | 0.856 ± 0.026 | 0.243 ± 0.005 |
| MoE, no oversampling | 3 | 0.468 ± 0.002 | 0.984 ± 0.004 | 0.467 ± 0.001 | 13.34 ± 0.67 | 0.050 ± 0.001 | 0.117 ± 0.009 | 0.401 ± 0.005 |
| MoE, gate refit on the fold's val split | 3 | 0.471 ± 0.005 | 0.992 ± 0.012 | 0.471 ± 0.004 | 18.34 ± 0.15 | 0.052 ± 0.003 | 0.000 ± 0.000 | 0.458 ± 0.005 |
| MoE, uniform over experts | 3 | 0.468 ± 0.003 | 0.985 ± 0.007 | – | 13.13 ± 0.73 | 0.045 ± 0.001 | 0.122 ± 0.011 | 0.401 ± 0.005 |
| MoE, one expert per scene | 3 | 0.468 ± 0.004 | 0.983 ± 0.008 | 0.467 ± 0.001 | 15.18 ± 0.52 | 0.045 ± 0.001 | 0.066 ± 0.010 | 0.421 ± 0.004 |
| Constant velocity | 1 | 0.534 | 1.148 | 0.534 | – | 0.069 | 0.000 | 0.534 |

#### Single-sample ADE / FDE per horizon (m)

| row | 1.2 s | 2.4 s | 3.6 s | 4.8 s |
|---|---|---|---|---|
| Deterministic GRU (base) | 0.109 ± 0.001 / 0.165 ± 0.002 | 0.209 ± 0.002 / 0.387 ± 0.005 | 0.328 ± 0.004 / 0.661 ± 0.008 | 0.463 ± 0.005 / 0.974 ± 0.011 |
| CVAE KL 0.08 (B', 60 ep) | 0.118 ± 0.001 / 0.187 ± 0.001 | 0.246 ± 0.002 / 0.479 ± 0.005 | 0.403 ± 0.004 / 0.840 ± 0.010 | 0.576 ± 0.007 / 1.225 ± 0.015 |
| CVAE KL 0.08 (20 ep) | 0.123 / 0.196 | 0.254 / 0.490 | 0.412 / 0.851 | 0.586 / 1.238 |
| CVAE KL 0.03 | 0.127 ± 0.002 / 0.204 ± 0.003 | 0.266 ± 0.003 / 0.518 ± 0.003 | 0.435 ± 0.002 / 0.904 ± 0.008 | 0.620 ± 0.004 / 1.313 ± 0.013 |
| Multi-hypothesis K=6 | 0.116 ± 0.000 / 0.180 ± 0.001 | 0.230 ± 0.000 / 0.432 ± 0.001 | 0.365 ± 0.001 / 0.743 ± 0.003 | 0.517 ± 0.002 / 1.092 ± 0.007 |
| Deep ensemble M=5 | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.209 ± 0.001 / 0.387 ± 0.001 | 0.328 ± 0.001 / 0.658 ± 0.002 | 0.461 ± 0.001 / 0.969 ± 0.004 |
| Bagged ensemble M=5 (65%) | 0.111 / 0.168 | 0.211 / 0.388 | 0.329 / 0.657 | 0.461 / 0.961 |
| Mixture of experts (4 datasets) | 0.110 ± 0.001 / 0.167 ± 0.001 | 0.211 ± 0.001 / 0.391 ± 0.002 | 0.331 ± 0.002 / 0.667 ± 0.003 | 0.467 ± 0.002 / 0.983 ± 0.005 |
| Linear head (STARS probe), fine-tuned encoder | 0.111 ± 0.000 / 0.172 ± 0.000 | 0.215 ± 0.001 / 0.397 ± 0.004 | 0.335 ± 0.003 / 0.668 ± 0.008 | 0.469 ± 0.005 / 0.976 ± 0.010 |
| No node features (E3nf) | 0.116 ± 0.001 / 0.176 ± 0.002 | 0.221 ± 0.001 / 0.405 ± 0.002 | 0.343 ± 0.001 / 0.682 ± 0.003 | 0.480 ± 0.002 / 1.003 ± 0.009 |
| Deep ensemble, no oversampling | 0.109 ± 0.000 / 0.166 ± 0.000 | 0.209 ± 0.000 / 0.387 ± 0.001 | 0.328 ± 0.001 / 0.659 ± 0.002 | 0.462 ± 0.001 / 0.971 ± 0.003 |
| Deep ensemble, one member per scene | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.210 ± 0.000 / 0.387 ± 0.000 | 0.328 ± 0.000 / 0.659 ± 0.002 | 0.462 ± 0.001 / 0.970 ± 0.005 |
| Deep ensemble M=3 | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.209 ± 0.001 / 0.388 ± 0.002 | 0.329 ± 0.002 / 0.662 ± 0.004 | 0.464 ± 0.002 / 0.976 ± 0.006 |
| Multi-hypothesis, no oversampling | 0.116 ± 0.000 / 0.180 ± 0.001 | 0.230 ± 0.000 / 0.433 ± 0.001 | 0.365 ± 0.001 / 0.744 ± 0.003 | 0.518 ± 0.002 / 1.094 ± 0.007 |
| CVAE KL 0.08 (B'), no oversampling | 0.118 ± 0.001 / 0.188 ± 0.002 | 0.248 ± 0.002 / 0.482 ± 0.006 | 0.406 ± 0.005 / 0.846 ± 0.011 | 0.580 ± 0.007 / 1.234 ± 0.016 |
| CVAE KL 0.03, no oversampling | 0.127 ± 0.003 / 0.204 ± 0.004 | 0.268 ± 0.003 / 0.520 ± 0.004 | 0.437 ± 0.003 / 0.908 ± 0.008 | 0.623 ± 0.004 / 1.319 ± 0.013 |
| MoE, no oversampling | 0.110 ± 0.001 / 0.167 ± 0.001 | 0.211 ± 0.001 / 0.391 ± 0.002 | 0.332 ± 0.001 / 0.668 ± 0.003 | 0.468 ± 0.002 / 0.984 ± 0.004 |
| MoE, gate refit on the fold's val split | 0.110 ± 0.001 / 0.168 ± 0.001 | 0.212 ± 0.001 / 0.394 ± 0.003 | 0.333 ± 0.003 / 0.673 ± 0.007 | 0.471 ± 0.005 / 0.992 ± 0.012 |
| MoE, uniform over experts | 0.110 ± 0.001 / 0.168 ± 0.002 | 0.212 ± 0.001 / 0.392 ± 0.002 | 0.332 ± 0.002 / 0.669 ± 0.005 | 0.468 ± 0.003 / 0.985 ± 0.007 |
| MoE, one expert per scene | 0.110 ± 0.001 / 0.168 ± 0.001 | 0.212 ± 0.001 / 0.392 ± 0.003 | 0.332 ± 0.003 / 0.668 ± 0.006 | 0.468 ± 0.004 / 0.983 ± 0.008 |
| Constant velocity | 0.111 / 0.178 | 0.230 / 0.442 | 0.372 / 0.770 | 0.534 / 1.148 |

#### KDE NLL and collisions @0.2 m per horizon

| row | NLL 1.2 / 2.4 / 3.6 / 4.8 s | collisions 1.2 / 2.4 / 3.6 / 4.8 s |
|---|---|---|
| Deterministic GRU (base) | – / – / – / – | 0.005 / 0.016 / 0.036 / 0.050 |
| CVAE KL 0.08 (B', 60 ep) | 2.99 / 2.88 / 3.05 / 3.44 | 0.005 / 0.018 / 0.029 / 0.037 |
| CVAE KL 0.08 (20 ep) | 3.16 / 3.18 / 3.42 / 3.80 | 0.007 / 0.020 / 0.032 / 0.039 |
| CVAE KL 0.03 | 0.81 / 1.01 / 1.40 / 1.83 | 0.007 / 0.027 / 0.043 / 0.052 |
| Multi-hypothesis K=6 | 6.01 / 6.06 / 6.19 / 6.43 | 0.005 / 0.018 / 0.031 / 0.043 |
| Deep ensemble M=5 | 6.33 / 8.76 / 9.98 / 10.75 | 0.005 / 0.017 / 0.032 / 0.044 |
| Bagged ensemble M=5 (65%) | 6.57 / 9.07 / 10.41 / 11.26 | 0.005 / 0.018 / 0.033 / 0.045 |
| Mixture of experts (4 datasets) | 9.75 / 11.78 / 12.77 / 13.41 | 0.005 / 0.017 / 0.032 / 0.046 |
| Linear head (STARS probe), fine-tuned encoder | – / – / – / – | 0.007 / 0.019 / 0.034 / 0.047 |
| No node features (E3nf) | – / – / – / – | 0.005 / 0.018 / 0.033 / 0.049 |
| Deep ensemble, no oversampling | 6.24 / 8.67 / 9.90 / 10.68 | 0.005 / 0.018 / 0.035 / 0.051 |
| Deep ensemble, one member per scene | 9.60 / 11.70 / 12.78 / 13.44 | 0.005 / 0.016 / 0.030 / 0.041 |
| Deep ensemble M=3 | 9.53 / 11.69 / 12.84 / 13.57 | 0.005 / 0.017 / 0.031 / 0.043 |
| Multi-hypothesis, no oversampling | 5.90 / 5.95 / 6.09 / 6.32 | 0.006 / 0.020 / 0.038 / 0.055 |
| CVAE KL 0.08 (B'), no oversampling | 2.93 / 2.83 / 3.01 / 3.39 | 0.006 / 0.022 / 0.041 / 0.055 |
| CVAE KL 0.03, no oversampling | 0.79 / 0.99 / 1.39 / 1.82 | 0.008 / 0.034 / 0.057 / 0.073 |
| MoE, no oversampling | 9.68 / 11.71 / 12.70 / 13.34 | 0.005 / 0.017 / 0.034 / 0.050 |
| MoE, gate refit on the fold's val split | 16.03 / 17.31 / 17.95 / 18.34 | 0.006 / 0.017 / 0.036 / 0.052 |
| MoE, uniform over experts | 9.44 / 11.48 / 12.47 / 13.13 | 0.005 / 0.017 / 0.032 / 0.045 |
| MoE, one expert per scene | 11.94 / 13.74 / 14.61 / 15.18 | 0.005 / 0.016 / 0.032 / 0.045 |
| Constant velocity | – / – / – / – | 0.009 / 0.028 / 0.050 / 0.069 |

Per-scene values and every paired difference (all variants vs the deterministic base and vs CVAE KL 0.08, all
horizons; `*` = CI excludes 0) are in [`tables.md`](tables.md) and `paired.csv`. The raw data are in
`per_fold_seed.csv` and `summary.csv`.

## Closed-loop tables

#### Closed loop per sampling family (3 model seeds x 5 rollout seeds; 95% block-bootstrap CI)

| family | ADE 4.8 s | ADE 8 s | ADE 12 s | FDE 12 s | contact < 0.2 m (8 s) | agents in collision (8 s) | ADE 8 s per model seed |
|---|---|---|---|---|---|---|---|
| Deterministic GRU + RFT | 0.549 [0.519, 0.578] | 1.048 [0.976, 1.118] | 1.713 [1.573, 1.841] | 3.83 | 11.0% | 31.0% | 1.020 1.059 1.063 |
| Deep ensemble M=5 + RFT | 0.520 [0.489, 0.551] | 0.986 [0.915, 1.059] | 1.615 [1.486, 1.733] | 3.67 | 8.1% | 27.3% | 1.013 0.977 0.968 |
| Multi-hypothesis K=6 + RFT | 0.535 [0.504, 0.564] | 1.016 [0.936, 1.092] | 1.649 [1.498, 1.778] | 3.70 | 11.9% | 34.2% | 0.949 0.983 1.117 |
| CVAE KL 0.03 + RFT | 0.506 [0.478, 0.535] | 0.973 [0.901, 1.045] | 1.600 [1.461, 1.722] | 3.67 | 10.4% | 31.0% | 1.001 0.910 1.007 |
| Constant velocity | 0.497 [0.463, 0.536] | 0.907 [0.835, 0.987] | 1.428 [1.308, 1.553] | 3.27 | 14.6% | 38.4% | 0.907 |

#### Paired differences (a - b), 95% block-bootstrap CI (* = excludes 0)

| a - b | ADE 4.8 s | ADE 8 s | ADE 12 s | contact < 0.2 m (8 s) |
|---|---|---|---|---|
| CVAE KL 0.03 + RFT − Deterministic GRU + RFT | -0.042 [-0.051, -0.034] * | -0.075 [-0.092, -0.057] * | -0.113 [-0.148, -0.079] * | -0.006 [-0.014, 0.002] |
| Deep ensemble M=5 + RFT − CVAE KL 0.03 + RFT | 0.013 [0.006, 0.021] * | 0.014 [-0.005, 0.035] | 0.015 [-0.023, 0.058] | -0.023 [-0.030, -0.015] * |
| Deep ensemble M=5 + RFT − Deterministic GRU + RFT | -0.029 [-0.036, -0.022] * | -0.061 [-0.078, -0.044] * | -0.098 [-0.131, -0.063] * | -0.029 [-0.036, -0.021] * |
| Multi-hypothesis K=6 + RFT − CVAE KL 0.03 + RFT | 0.029 [0.023, 0.034] * | 0.044 [0.027, 0.061] * | 0.049 [0.012, 0.083] * | 0.015 [0.008, 0.023] * |
| Multi-hypothesis K=6 + RFT − Deterministic GRU + RFT | -0.014 [-0.021, -0.007] * | -0.031 [-0.052, -0.014] * | -0.063 [-0.112, -0.022] * | 0.010 [-0.002, 0.021] |

#### Realism at 8 s (Wasserstein-1 to the recorded distributions; mean ± std over model seeds)

| family | mean speed (GT 0.466 m/s) | W1 speed | W1 accel | W1 turning (deg/s) | W1 NN distance |
|---|---|---|---|---|---|
| Deterministic GRU + RFT | 0.534 ± 0.015 | 0.085 ± 0.005 | 0.136 ± 0.004 | 9.191 ± 0.485 | 0.036 ± 0.013 |
| Deep ensemble M=5 + RFT | 0.524 ± 0.013 | 0.074 ± 0.016 | 0.137 ± 0.003 | 9.046 ± 0.035 | 0.034 ± 0.002 |
| Multi-hypothesis K=6 + RFT | 0.524 ± 0.043 | 0.069 ± 0.041 | 0.133 ± 0.011 | 9.759 ± 0.149 | 0.057 ± 0.009 |
| CVAE KL 0.03 + RFT | 0.519 ± 0.045 | 0.087 ± 0.025 | 0.143 ± 0.003 | 10.149 ± 0.415 | 0.048 ± 0.005 |
| Constant velocity | 0.481 | 0.017 | 0.171 | 13.167 | 0.146 |

Rollout diversity (mean pairwise distance between the 5 rollouts; `closed_loop/rollout_diversity.md`):

| family | rollout diversity at 4.8 s (m) | rollout diversity at 8 s (m) | rollout diversity at 12 s (m) |
|---|---|---|---|
| stars_div_cvae03 (3 model seeds) | 0.285 ± 0.006 | 0.582 ± 0.008 | 1.024 ± 0.031 |
| stars_div_det (3 model seeds) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| stars_div_ens (3 model seeds) | 0.372 ± 0.008 | 0.720 ± 0.020 | 1.220 ± 0.031 |
| stars_div_mh (3 model seeds) | 0.220 ± 0.021 | 0.455 ± 0.048 | 0.816 ± 0.086 |

Files: `closed_loop/family.md`, `closed_loop/metrics/{family,aggregate,per_scene,kinematics,paired,runtime}.csv`,
and `closed_loop/report.md` (per model seed). The trajectories are not committed.

## Compute

**53.1 GPU-hours** in total (43 thirty-minute 4-GPU jobs = 13.3 node-hours, from `sacct`; includes the smoke test, requeue overhead, idle tails and two out-of-memory rounds of RFT before it was made one-fold-at-a-time). 26.8 GPU-h up to the first open-loop table, 26.3 GPU-h after it (closed loop with RFT of 21 models, linear head seeds 2-3, bagging, E3nf SSL encoders and no-node-feature bases). Per unit: stage A (20 epochs) ~0.75 GPU-h deterministic / ~1.1 multi-hypothesis; LOSO ~0.1 GPU-h per model; RFT ~0.2 GPU-h per model; closed loop ~3 min (single model) to ~15 min (ensemble) of one GPU per model seed x 5 rollouts. The Horizon debug partition was retired during the run (2026-11-24); the last jobs ran on partition `gpu` (`--exclusive`, same 30-minute jobs).

## Commands

```bash
bash runs/stars_diversity/enqueue.sh                      # requests + dependencies (runs/stars_diversity/queue)
nohup bash runs/stars_diversity/keeper.sh 2 &             # <= 2 30-min debug nodes, one worker per GPU
bash runs/stars_diversity/stagea.sh det_s1 1 1 --decoder deterministic      # stage A (also: --decoder multihyp / linear / cvae)
ENC=experiments/stars_ablation/ssl/E3nf_s1_long/checkpoints/best.pt bash runs/stars_diversity/stagea.sh nf_s1 1 1 --decoder deterministic
bash runs/stars_diversity/ssl_nf.sh 1                     # E3nf SSL encoder (15 + 25 epochs)
bash runs/stars_diversity/expert.sh steps 1 5 && bash runs/stars_diversity/gate.sh 1 pretrain
bash runs/stars_diversity/loso.sh det_s1 1                # fixed B' configs, then div_det_s1 predictions
bash runs/stars_diversity/rft3.sh det_s1                  # per-fold RFT -> detrft_s1
bash runs/stars_diversity/predict.sh mix_ens_s1_os4 mix_ens_s1_mode mix_moe_s1_os4
python -m forecast_bench.diversity_report --out results/stars_diversity_2026-11-23
bash runs/stars_diversity/cl_part.sh stars_div_ens_m1 && bash runs/stars_diversity/cl_final.sh
python runs/stars_diversity/cl_family.py results/stars_diversity_2026-11-23/closed_loop
```
