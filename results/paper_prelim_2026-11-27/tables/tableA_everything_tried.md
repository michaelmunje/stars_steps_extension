# Appendix table. Everything tried (one line each)

| Study | What was tried | Key result (as printed) | n | Status | Source |
|---|---|---|---|---|---|
| Ladder L0-L7 | original STARS: frozen SSL encoder + linear probe | 0.580 ± 0.008 ss ADE 4.8 s (CV 0.534) | 3 | worse than CV | ABL_R:54 |
| Ladder | + node motion features (frozen) | 0.585 ± 0.005 | 3 | n.s. (seed-std) | ABL_R:55 |
| Ladder | + native rate / kNN graph | 0.591 ± 0.003 | 3 | n.s. (cost) | ABL_R:56 |
| Ladder | + multi-agent head | 0.589 ± 0.004 | 3 | n.s. | ABL_R:57 |
| Ladder | + GRU decoder (frozen) | 0.568 ± 0.005 | 3 | better at 4.8 s (seed-std) | ABL_R:58 |
| Ladder | + fine-tuned encoder | 0.518 ± 0.002 | 3 | better (seed-std) | ABL_R:59 |
| Ladder | L5 from scratch (no SSL) | 0.515 ± 0.013 | 3 | = L5 (no SSL gain) | ABL_R:60 |
| Ladder | + CVAE KL 0.5 | 0.523 ± 0.010, NLL 10.632 | 3 | n.s. vs L5 | ABL_R:61 |
| Ladder | + least-colliding selection | 0.523 ± 0.010, col 0.057 | 3 | n.s. | ABL_R:62 |
| Ladder | SSL 15 vs 40 epochs | L0 0.587 ± 0.008 vs 0.580 ± 0.008 | 3 | n.s. | ABL_R:63 |
| Ladder | CVAE KL sweep 0.03-1.0 (seed 1) | ss ADE 0.606 -> 0.517, NLL 2.86 -> 10.20 | 1 | trade-off | ABL_R:144 |
| Protocol | A zero-shot (4 datasets) | 0.581±0.008 ss ADE 4.8 s | 4 | base | PROT_R:55 |
| Protocol | B LOSO | 0.574±0.006 | 4 | base | PROT_R:56 |
| Protocol | LOSO from scratch | 0.649±0.009 | 3 | worse than B | PROT_R:59 |
| Protocol | two-stage A' / B' | A' 0.572 ± 0.009, B' 0.580 ± 0.007 | 3 | n.s. at 4.8 s | PROT_TSMD:104 |
| Protocol | A' frozen SSL encoder | 0.625 / 1.288 | 1 | worse (n=1) | PROT_TSMD:105 |
| Protocol | 4x least-colliding sample selection (open loop) | A col 5.0% -> 3.4%, accuracy within 0.006 m | 4 | fewer collisions (no paired CI quoted) | PROT_R:72 |
| Diversity | deep ensemble M=5 / M=3 | M=5 0.461 ± 0.001; M=3 0.464 ± 0.002 | 3 | n.s. vs det. | DIV_R:216 |
| Diversity | MoE gate variants (refit, uniform, per scene) | 0.471 / 0.468 / 0.468 | 3 | worse than det. | DIV_R:221 |
| Diversity | bagging 65% | 0.461 | 1 | n.s. (n=1) | DIV_R:210 |
| Diversity | multi-hypothesis K=6 | 0.517 ± 0.002 | 3 | worse open loop | DIV_R:208 |
| Diversity | CVAE KL 0.03 / 0.08 | 0.620 ± 0.004 / 0.576 ± 0.007; NLL 1.83 / 3.44 | 3 | calibrated but less accurate | DIV_R:207 |
| Diversity | 20 vs 60 epoch stage A (schedule control) | 0.586 vs 0.576 ± 0.007 | 1 | ~0.01 m | DIV_R:158 |
| Hybrid | intent + SFM / SFM filter on A | 1.090±0.007 / 1.073±0.004 ADE 8 s | 3 | worse ADE | HYB_R:83 |
| Hybrid | intent + ORCA (mode intent) on A | 0.903±0.008 ADE 8 s | 3 | = CV, = STARS mode | HYB_R:86 |
| Hybrid | physics executors on B | B + ORCA filter 1.182±0.041 vs B 1.452±0.132 at 8 s | 3 | fixes B's speed-up | HYB_R:94 |
| Hybrid | blend gate (CV only for straight paths) | calib. ADE 8 s 1.153 vs 1.128 (no gate) | 1 | not used | HYB_R:48 |
| Final | soft ORCA grid r x gap (calibration recordings) | chosen r 0.15, gap 0.4: ADE 8 s 1.216, <0.4 m 7.7% (rec. 5.1%) | 1 | chosen by pre-registered rule | FINAL_R:141 |
| Final | ensemble + blend + soft ORCA | 0.479±0.001 / 0.879±0.004 / 1.397±0.013 | 3 | = B+RFT+blend+soft; 5x compute | FINAL_T:40 |
| Final | RFT + learned intent + SFM/ORCA, SFM filter on RFT | e.g. A+RFT + intent + ORCA 0.568 / 0.988 / 1.443 | 1 | n=1 only | FINAL_T:45 |
| Improve (LEAK) | [LEAK] collision-aware decoder (refine + hinge) | closed-loop ADE 8 s 1.043 vs 0.989; contacts <0.2 m 0.08% vs 8.17% | 1 | fewer contacts, worse ADE; trained on test scenes | IMPR_REP:29 |
| Improve (LEAK) | [LEAK] stars_improved (7 datasets) closed loop | 0.989 ADE 8 s | 1 | trained on hotel/univ/zara1 | IMPR_REP:27 |
| Rollout-FT (LEAK) | [LEAK] stars_improved + RFT (6 epochs) | 0.443 / 0.809 / 1.263 (one rollout) vs CV 0.497 / 0.907 / 1.428 | 1 | beats CV but base trained on test scenes + ATC: NOT usable | RFT_R:10 |
| Improve | sampling temperature 0.5 (old pooled model, val) | ss ADE 0.485, minADE 0.307 | 1 | trades minADE and speed | IMP15_R:79 |
| Improve | collision hinge, refinement rounds, KL/latent/LR screen (val, 15 ep) | best collision-aware: ss ADE 0.564, pairs <0.4 m 0.11% | 1 | screening only | IMP15_R:74 |
| Goal (†) | goal adapter at inference / goal-conditioned STARS | goal-cond. 0.486 / 0.870 / 1.282 (README); adapter 0.481 / 0.837 / 1.220 | 1 | privileged | NOETH_R:54 |
| Benchmark | STARS STEPS-only (open loop ETH/UCY) | ss 0.61/1.27, min 0.27/0.49 | 1 | zero-shot, older base | BENCH_R:123 |
| Benchmark | STARS LOO first attempt (5-dataset pretrain incl. ATC, 15-ep LOO) | ss 0.55/1.17, min 0.25/0.46 | 1 | superseded by B | BENCH_R:122 |

Values are copied from the cited line (open loop: single-sample ADE at 4.8 s on ETH/UCY LOSO unless stated; closed loop:
ETH/UCY realism simulator). [LEAK] = the model trained on ETH/UCY test scenes; never use as a held-out result.
