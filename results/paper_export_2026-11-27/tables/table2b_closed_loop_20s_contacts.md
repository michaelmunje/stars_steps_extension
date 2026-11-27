# Table 2b. Closed-loop 20 s collision check (secondary harness, n = 1, no CIs)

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
