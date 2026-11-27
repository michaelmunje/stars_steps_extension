# Table 2. Open-loop ETH/UCY LOSO vs published forecasters (official checkpoints)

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
