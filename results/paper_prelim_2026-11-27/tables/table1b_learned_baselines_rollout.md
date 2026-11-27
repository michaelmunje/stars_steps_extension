# Table 1b (P1, secondary). Learned forecasters rolled out in closed loop to 20 s (separate harness, n = 1)

| Method | ADE 4.8 s | ADE 8 s | ADE 12 s | ADE 20 s | agents in collision <0.4 m @8 s | mean speed @8 s (m/s) | source lines |
|---|---|---|---|---|---|---|---|
| Ground truth | – | – | – | – | 0.267 | 0.456 | BENCH_CL:12-16 |
| Constant velocity | 0.50 | 0.94 | 1.47 | 2.54 | 0.374 | 0.477 | BENCH_CL:7-11 |
| SocialVAE (official ckpt) @1.6 s | 0.65 | 1.17 | 1.74 | 2.73 | 0.455 | 0.437 | BENCH_CL:27-31 |
| Trajectron++ (official, observed-only) @1.6 s | 0.68 | 1.29 | 2.11 | 3.95 | 0.465 | 0.554 | BENCH_CL:67-71 |
| AgentFormer (official ckpt) @1.6 s | 0.76 | 1.37 | 2.20 | 3.89 | 0.489 | 0.510 | BENCH_CL:2-6 |
| MoFlow (official ckpt) @1.6 s | 0.96 | 1.85 | 3.04 | 5.14 | 0.476 | 0.779 | BENCH_CL:17-21 |
| Social-GAN (official ckpt) @1.6 s | 1.11 | 1.96 | 2.86 | 4.16 | 0.590 | 0.646 | BENCH_CL:22-26 |
| STARS no-ETH/UCY (5 ds incl. ATC) @1.6 s | 0.55 | 0.99 | 1.55 | 2.63 | 0.321 | 0.456 | BENCH_CL:42-46 |
| STARS no-ETH/UCY, native 0.4 s loop | 0.56 | 1.07 | 1.66 | 2.83 | 0.294 | 0.493 | BENCH_CL:52-56 |
| STARS LOO (open-loop FT only) @1.6 s | 0.55 | 1.03 | 1.63 | 2.81 | 0.343 | 0.490 | BENCH_CL:32-36 |
| STARS LOO, native 0.4 s loop | 0.75 | 1.63 | 2.86 | 5.45 | 0.440 | 0.714 | BENCH_CL:37-41 |
| STARS no-ETH/UCY + goal †, native | 0.49 | 0.88 | 1.29 | 1.77 | 0.269 | 0.359 | BENCH_CL:47-51 |

**Different harness from Table 1** (`forecast_bench/closed_loop.py`, `forecasting_2026-11-19_ethucy_protocol`): windows every
10 s, 2 rollout seeds × 1 sample, n = 1 checkpoint per method, no CIs; "@1.6 s" = receding horizon (predict 12 steps,
execute 4 = 1.6 s, repeat), "native" = STARS' own 0.4 s loop. Its CV row (0.50/0.94/1.47) differs from Table 1's
(0.497/0.907/1.428), so values are **not comparable across the two tables**; compare within a column only (the scored
population changes with horizon). The STARS rows here are the *older* models (`cvae_noethucy_*`, 5 training datasets
including ATC; `stars_loo` = that model fine-tuned 30 epochs per fold with the open-loop loss only), not A/B/RFT.
The report text of this run says MoFlow's closed loop was "still running (pending row)", but the CSV contains
MoFlow rows (stale sentence). Collision = agent within 0.4 m of another scored agent (groups *not* excluded; a
different definition from Table 1's contacts). All official baselines are leak-free LOSO checkpoints.
Point estimates only: no paired CI, no seed check -> no significance claims from this table.
