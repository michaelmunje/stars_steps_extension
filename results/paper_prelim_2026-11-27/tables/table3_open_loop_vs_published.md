# Table 3. Open-loop ETH/UCY LOSO forecasting vs published methods

| Method | training data (held-out scene never seen) | n | single-sample ADE/FDE 4.8 s | most-likely ADE/FDE 4.8 s | KDE NLL 4.8 s | collisions <0.2 m (%) | minADE20/minFDE20 | source |
|---|---|---|---|---|---|---|---|---|
| Constant velocity | – | 1 | 0.534 / 1.148 | 0.534 / 1.148 | – | 6.9 | 0.534 / 1.148 | PROT_P:5; PROT_CI:7 |
| Social-GAN (official ckpt) | LOSO (official) | 1 | 0.863 / 1.794 | – | 3.32 | 10.2 | 0.360 / 0.641 | PROT_P:24; PROT_CI:6 |
| Trajectron++ (official ckpt, observed-only inputs) | LOSO (official) | 1 | 0.733 / 1.580 | – | 3.22 | 10.3 | 0.343 / 0.606 | PROT_P:26; PROT_CI:5 |
| AgentFormer (official ckpt) | LOSO (official) | 1 | 1.051 / 2.343 | – | 1.23 | 7.4 | 0.233 / 0.393 | PROT_P:4; PROT_CI:4 |
| MoFlow (official ckpt) | LOSO (official) | 1 | 0.985 / 2.094 | – | 1.05 | 7.6 | 0.217 / 0.341 | PROT_P:23; PROT_CI:3 |
| SocialVAE (official ckpt) | LOSO (official) | 1 | 0.656 / 1.419 | – | 1.46 | 9.7 | 0.251 / 0.442 | PROT_P:25; PROT_CI:2 |
| STARS LOSO from scratch | LOSO only | 3 | 0.649±0.009 / 1.374±0.020 | 0.515±0.004 / 1.071±0.015 | 2.62±0.05 | 8.3±0.4 | 0.275 / 0.492 | PROT_P:12; PROT_CI:14 |
| STARS A, zero-shot | 4 non-ETH/UCY datasets | 4 | 0.581±0.008 / 1.201±0.012 | 0.467±0.002 / 0.979±0.006 | 5.76±0.30 | 5.0±0.2 | 0.255 / 0.477 | PROT_P:14; PROT_CI:8 |
| STARS B, A + LOSO fine-tune | 4 datasets + LOSO | 4 | 0.574±0.006 / 1.221±0.010 | 0.455±0.001 / 0.960±0.005 | 4.16±0.70 | 5.5±0.1 | 0.241 / 0.451 | PROT_P:6; PROT_CI:11 |
| STARS B', two-stage (SSL enc.) + LOSO | 4 datasets + LOSO | 3 | 0.580±0.007 / 1.234±0.016 | 0.462±0.005 / 0.974±0.009 | 3.74±0.30 | 5.5±0.1 | 0.239 / 0.439 | PROT_P:10; PROT_CI:17 |
| STARS A + RFT | 4 datasets | 1 | 0.568 / 1.174 | 0.477 / 0.997 | 7.15 | 4.8 | 0.268 / 0.517 | PROT_P:16; PROT_CI:18 |
| STARS B + RFT | 4 datasets + LOSO | 1 | 0.552 / 1.175 | 0.456 / 0.964 | 5.57 | 5.5 | 0.255 / 0.486 | PROT_P:8; PROT_CI:19 |
| STARS goal-cond. † (oracle goal) | 5 non-ETH/UCY datasets incl. ATC | 1 | 0.42/0.77 | – | – | – | 0.22/0.34 | BENCH_R:126 |
| [LEAK] STARS improved (7 datasets) | **includes hotel, univ, zara1** | 1 | 0.550 / 1.147 | – | – | – | 0.232 / 0.425 | PROT_CI:22 |

**Setting.** Standard ETH/UCY leave-one-scene-out (Social-GAN / SocialVAE `test` files; 364 / 1197 / 24334 / 2356 / 5910
scored agents), 8 observed / 12 predicted steps at 0.4 s, K = 20, 5-fold mean; mean ± sd over n training seeds
(A, B: seeds 42, 1, 2, 3; B': 1-3; scratch: 0-2). Official baselines are one released checkpoint per fold (n = 1).
Single-sample ADE/FDE = error of one random sample averaged over the 20 draws (primary); most-likely = CVAE prior mean.
KDE NLL: Gaussian KDE (Scott), clip −20, jitter 1e-8 (`ethucy_protocol` setting). Collisions: share of
(agent, sample) pairs within 0.2 m of another scored agent's same-sample prediction (ground truth 0.5%).
**minADE20/minFDE20 (best of 20 per agent) is the published-methods metric only.** Trajectron++ uses observed-only
inputs: its published numbers rely on future-leaking features (see `forecasting_2026-11-19_ethucy_protocol/report.md`).
† oracle goal (privileged); values from the benchmark report (2 decimals; single-sample = mean over the 20 samples).
[LEAK] trained on hotel/univ/zara1 (and students003 for selection): not a valid held-out result, shown only to mark it.
RFT rows are seed 1 only (open loop of RFT seeds 2-3 was never run).

**Paired CIs (B vs others, 4.8 s, `two_stage_paired.csv`, seeds 1-3 pooled):** B − SocialVAE single-sample ADE −0.079
[−0.107, −0.048]; B − CV +0.043 [+0.026, +0.064] (CV is better); B − scratch −0.072 [−0.094, −0.043]. Best-of-20
(`ci_paired.csv`): B − SocialVAE −0.009 [−0.021, +0.009], − AgentFormer +0.008 [−0.015, +0.041], − MoFlow +0.024
[−0.002, +0.059] (all n.s.).
