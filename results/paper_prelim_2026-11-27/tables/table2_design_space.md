# Table 2 (P2). Architecture / training design space (one change at a time)

| Decision | Comparison (a − b) | Setting | n | Metric | Value (a − b, or a vs b) | 95% CI | Per-seed | Verdict | Source |
|---|---|---|---|---|---|---|---|---|---|
| Encoder: fine-tuned vs frozen | L5 fine-tuned − L4 frozen (GRU head, ETH/UCY-only decoder) | open loop, LOSO | 3 | ss ADE 4.8 s | 0.518 ± 0.002 vs 0.568 ± 0.005 | no paired CI | seed-std separation | better (seed-std criterion only) | ABL_R:59 |
| Encoder: fine-tuned vs frozen | A' frozen SSL encoder − A | open loop, zero-shot | 1 | ss ADE 4.8 s | +0.050 | [+0.043, +0.056] | 1 seed | worse (n=1) | PROT_TSMD:65 |
| SSL pretraining (two-stage) vs end-to-end | A' (SSL init) − A | open loop, zero-shot | 3 | ss ADE 4.8 s | -0.009 | [-0.014, -0.004] | -0.011, -0.021, +0.004 | n.s. (seeds disagree) | PROT_TSMD:48 |
| SSL pretraining (two-stage) vs end-to-end | A' − A | open loop, zero-shot | 3 | ss ADE 1.2 s | -0.004 m | [-0.005, -0.003] | -0.005, -0.005, -0.002 | better (small, 1.2 s only) | PROT_TSMD:45 |
| SSL pretraining (two-stage) vs end-to-end | A' − A | open loop, zero-shot | 3 | KDE NLL 4.8 s | -0.67 nats | [-0.88, -0.46] | 3/3 seeds lower | better (still ≫ baselines) | PROT_TSMD:51 |
| SSL pretraining (two-stage) vs end-to-end | B' − B (after LOSO) | open loop, LOSO | 3 | most-likely ADE 4.8 s | +0.007 | [+0.000, +0.014] | 3/3 seeds worse | n.s. on ss ADE; slightly worse ML | PROT_TSMD:58 |
| SSL pretraining vs scratch (ETH/UCY-only decoder) | L5 − L5 from scratch | open loop, LOSO | 3 | ss ADE 4.8 s | 0.518 ± 0.002 vs 0.515 ± 0.013 | no paired CI | – | n.s. (seed-std) | ABL_R:60 |
| Supervised multi-dataset pretraining vs scratch | B − LOSO from scratch | open loop, LOSO | 3 vs 3 | ss ADE 4.8 s | -0.072 | [-0.094, -0.043] | seeds not matched | better (pooled CI; per-seed sign not in source) | PROT_TSMD:70 |
| LOSO fine-tuning on ETH/UCY (no RFT) | B − A | open loop | 3 | ss ADE 4.8 s / ML ADE | n.s. / -0.011 | ML: [-0.020, -0.004] | ML: 3/3 seeds | n.s. (ss); better ML | PROT_TSMD:74 |
| LOSO fine-tuning on ETH/UCY (no RFT) | B vs A | closed loop | 3 | ADE 4.8 s (unpaired means) | 0.685±0.048 vs 0.553±0.006 | not paired | – | worse (closed-loop speed-up) | FINAL_T:23 |
| Head: STARS linear vs GRU | linear − GRU (fine-tuned encoder) | open loop, LOSO | 3 | ss ADE 4.8 s | +0.006 | [-0.000, +0.011] | -0.003, +0.014, +0.007 | n.s. -> keep original linear head | DIV_R:109 |
| Head: STARS linear vs GRU | L4 GRU − L3 linear (frozen encoder) | open loop, LOSO | 3 | ss ADE 4.8 / 1.2 s | 0.568 vs 0.589 / 0.142 vs 0.129 | no paired CI | – | better at 4.8 s, worse at 1.2 s (seed-std) | ABL_R:172 |
| Node motion features | none − with | open loop, LOSO | 3 | ss ADE 4.8 s | +0.018 | [+0.011, +0.024] | +0.014, +0.021, +0.017 | kept (removing them is worse) | DIV_R:111 |
| Graph: native rate, kNN-24 graph; multi-agent head (L2, L3) | L2/L3 vs L1 | open loop, LOSO, frozen | 3 | ss ADE 4.8 s | 0.591 ± 0.003 / 0.589 ± 0.004 | no paired CI | – | n.s. (kept for cost) | ABL_R:57 |
| Decoder: CVAE (KL 0.5) vs deterministic | L6 − L5 | open loop, LOSO | 3 | ss ADE 4.8 s | 0.523 ± 0.010 vs 0.518 ± 0.002 | no paired CI | – | n.s.; NLL 10.6 (poorly calibrated) | ABL_R:61 |
| Decoder: CVAE KL 0.03 vs deterministic | CVAE 0.03 − det. | open loop, LOSO | 3 | ss ADE 4.8 s | +0.158 | [+0.151, +0.164] | +0.152 +0.161 +0.160 | worse open loop; best NLL (1.83) | DIV_R:30 |
| Decoder: CVAE KL 0.03 vs deterministic | CVAE 0.03 + RFT − det. + RFT | closed loop | 3 | ADE 4.8 / 8 s | -0.042 / -0.075 | [-0.051, -0.034] / [-0.092, -0.057] | 3/3 seeds | better in closed loop | DIV_R:80 |
| Decoder: CVAE KL 0.08 vs deterministic | CVAE 0.08 (B') − det. | open loop, LOSO | 3 | ss ADE 4.8 s | +0.114 | [+0.106, +0.121] | +0.116 +0.113 +0.111 | worse | DIV_R:29 |
| Decoder: multi-hypothesis K=6 | MH − det. | open loop, LOSO | 3 | ss ADE 4.8 s | +0.054 | [+0.044, +0.067] | +0.049 +0.060 +0.054 | worse open loop; closed loop n.s. vs det. | DIV_R:28 |
| Decoder: deep ensemble M=5 | ensemble − det. | open loop, LOSO | 3 | ss ADE 4.8 s | -0.001 | [-0.007, +0.003] | -0.006 +0.005 -0.002 | n.s. (diversity at no accuracy cost) | DIV_R:26 |
| Decoder: deep ensemble M=5 | ensemble + RFT − det. + RFT | closed loop | 3 | ADE 4.8 / 8 s | -0.029 / -0.061 | [-0.036, -0.022] / [-0.078, -0.044] | 3/3 seeds | better; most rollout diversity (0.72 m) | DIV_R:81 |
| Decoder: deep ensemble M=5 | ensemble + RFT − CVAE 0.03 + RFT | closed loop | 3 | ADE 4.8 s / contact <0.2 | +0.013 / -2.3 pts | [+0.006, +0.021] / [-3.0, -1.5] | 3/3 seeds | slightly worse ADE, fewer contacts | DIV_R:86 |
| Decoder: mixture of experts (per dataset) | MoE − det. | open loop, LOSO | 3 | ss ADE 4.8 s | +0.005 | [+0.001, +0.007] | +0.002 +0.008 +0.004 | worse (gate ~uniform); not kept | DIV_R:27 |
| Decoder: bagged ensemble | bagging − det. | open loop, LOSO | 1 | ss ADE 4.8 s | -0.002 | [-0.007, +0.002] | 1 realisation | n.s. (n=1) | DIV_R:59 |
| Decoder: diffusion (per-agent / joint), STEPS-only base | diffusion vs CVAE, both STEPS-only | closed loop | 1 | ADE 4.8 s [CI] | 1.380 [1.289, 1.475] / 1.263 [1.189, 1.338] vs 0.659 [0.617, 0.706] | non-overlapping | n=1 | worse (n=1, different base) | IMPR_REP:71 |
| Decoder: diffusion (per-agent / joint), STEPS-only base | open loop, ETH/UCY | open loop | 1 | ss ADE/FDE 4.8 s | 0.88/1.83 / 0.82/1.67 vs 0.61/1.27 | no CI | n=1 | worse (n=1) | BENCH_R:134 |
| Inference: least-colliding selection (4x) | L7 − L6 | open loop, LOSO | 3 | collisions 4.8 s | 0.057 ± 0.004 vs 0.059 ± 0.003 | no paired CI | – | n.s. | ABL_R:62 |
| Inference: least-colliding selection (4x) | A (no oversampling) − A 4x | closed loop | 3 | ADE / contacts <0.2, <0.4 | n.s. / +2.0, +4.1 pts | per-seed CIs | 3/3 seeds | fewer contacts, same ADE | HYB_R:147 |
| Closed-loop stabilisation: RFT | A+RFT − A | closed loop | 3 | ADE 4.8 / 8 / 12 s | -0.056 / -0.106 / -0.132 | CI excl. 0 per seed | 3/3 seeds | kept | FINAL_T:70 |
| Closed-loop stabilisation: RFT | B+RFT − B | closed loop | 3 | ADE 4.8 / 8 / 12 s | -0.192 / -0.493 / -0.944 | CI excl. 0 per seed | 3/3 seeds | kept (removes B's speed-up) | FINAL_T:84 |
| Closed-loop stabilisation: RFT | B+RFT vs B | open loop | 1 | ss ADE 4.8 s | 0.552 vs 0.574±0.006 | no CI | seed 1 only | untested (n=1) | PROT_R:58 |
| Executor: CV blend (w=0.75) | A+RFT+blend − A+RFT | closed loop | 3 | ADE 4.8/8/12 s; contacts <0.2/<0.4 | -0.016 / -0.015 / n.s.; +3.7 / +5.2 pts | CI excl. 0 per seed | 3/3 seeds | better ADE at 4.8-8 s, more contacts | FINAL_T:73 |
| Executor: hard ORCA filter | A+RFT+ORCA − A+RFT | closed loop | 3 | ADE 4.8/8/12 s; contacts <0.2/<0.4 | +0.015 / +0.020 / n.s.; -7.1 / -17.7 pts | CI excl. 0 per seed | 3/3 seeds | worse ADE; over-avoids (0.3% <0.4 m vs 15.6% real) | FINAL_T:76 |
| Executor: soft ORCA filter (r 0.15 m, gap 0.4 m) | A+RFT+soft − A+RFT | closed loop | 3 | ADE 4.8/8/12 s; contacts <0.2/<0.4 | n.s. / n.s. / n.s.; -7.1 / n.s. | CI per seed | 3/3 seeds | kept: same ADE, 16.9% <0.4 m vs 15.6% real | FINAL_T:79 |
| Executor: learned intent + SFM / SFM filter | A+intent+SFM − A | closed loop | 3 | ADE 4.8/8/12 s | +0.061 / +0.101 / +0.108 | CI excl. 0 per seed | 3/3 seeds | worse ADE; real-like <0.2 m contacts | HYB_R:133 |
| Executor: learned intent + ORCA | A+intent+ORCA − A | closed loop | 3 | ADE 4.8/8/12 s | +0.047 / +0.044 / n.s. | CI excl. 0 per seed | 3/3 seeds | worse ADE | HYB_R:132 |
| Input: oracle goal † (privileged) | goal-cond. − same model w/o goal | closed loop | 1 | ADE 4.8/8/12 s | -0.07 / -0.16 / -0.35 | CIs exclude 0 | n=1 | better, but needs the track end | NOETH_R:58 |

**Verdict rule.** A difference is claimed only when its paired 95% block-bootstrap CI excludes 0 **and** the per-seed
differences agree in sign (closed-loop rows from `stars_final` / `stars_hybrid`: the CI excludes 0 in each seed).
"n.s." = no significant difference. Rows marked "seed-std criterion" come from the ablation ladder
(`stars_ablation_2026-11-18`), which has **no paired CIs**: it calls a difference real only when it exceeds both rungs'
seed sd. Those verdicts are provisional under the agreed rule. n = 1 rows are marked and carry no claim.

**Bases differ between studies** (see `../inconsistencies.md`): the ladder trains the decoder on ETH/UCY LOSO data only;
the protocol study (A, A', B, B') pretrains on 4 datasets for 60 epochs (CVAE KL 0.0799, LOSO configs selected on
val minADE20); the diversity study uses B' with a 20-epoch stage A, fixed LOSO configs and selection on val
single-sample ADE; diffusion rows use the older STEPS-only base. Compare deltas within a study, not across studies.
KDE NLL in the diversity study uses jitter 1e-6 (protocol: 1e-8; B' reads 3.39 vs 3.74).
