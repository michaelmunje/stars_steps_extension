# Table 4 (P1-indoor stand-in). Open-loop in-domain accuracy on our indoor/other datasets

| Method | STEPS ss ADE/FDE | PTDPES ss ADE/FDE | Grand Central ss ADE/FDE | STEPS pred. pairs <0.2 / <0.4 m (%) | source lines |
|---|---|---|---|---|---|
| Ground truth (contacts only) | – | – | – | 1.0 / 5.8 | BENCH_M:202,185,151 |
| Constant velocity | 0.262 / 0.491 | 0.849 / 1.593 | 0.675 / 1.364 | 4.8 / 13.8 | BENCH_M:203,186,152 |
| SocialVAE (STEPS-trained) | 0.225 / 0.450 | 0.917 / 1.768 | 1.122 / 2.370 | 3.7 / 11.4 | BENCH_M:205,188,154 |
| MoFlow (STEPS-trained) | 1.295 / 2.657 | 1.514 / 2.976 | 1.070 / 2.210 | 12.1 / 28.7 | BENCH_M:204,187,153 |
| STARS STEPS-only | 0.127 / 0.231 | 0.706 / 1.325 | 0.823 / 1.695 | 1.2 / 5.6 | BENCH_M:216,199,165 |
| STARS pooled w/o ETH/UCY (5 ds incl. ATC) | 0.126 / 0.230 | 0.624 / 1.153 | 0.582 / 1.165 | 1.1 / 5.4 | BENCH_M:210,193,159 |
|   same, most-likely (prior mean) | 0.106 / 0.189 | 0.472 / 0.861 | 0.449 / 0.890 | 0.8 / 4.8 | BENCH_M:213,196,162 |
| STARS pooled w/o ETH/UCY + goal † | 0.109 / 0.185 | 0.578 / 1.022 | 0.451 / 0.802 | 1.1 / 5.5 | BENCH_M:211,194,160 |

**Open loop, in-domain test splits** of the training datasets (`forecasting_2026-11-19_ethucy_protocol/metrics.csv`,
`pooled_*` sets; scored agents / windows: STEPS 22989 / 1500, PTDPES 13866 / 500, Grand Central 21195 / 300), 8 obs /
12 pred at 0.4 s, n = 1 checkpoint each, no CIs. ss = single-sample ADE/FDE (mean over the 20 samples).
These are **not** held-out-environment results: every STARS row here was trained on the train split of the same
dataset (STEPS-trained baselines are in-domain on STEPS, zero-shot on PTDPES / Grand Central). The STARS rows are the
older pooled models (5 datasets including ATC) - the current A/B/RFT models were never evaluated on these sets.
Madras is train-only (4 test windows) and ATC is dropped, so neither is shown. Pairs = share of (agent, sample)
within 0.2 / 0.4 m of another prediction, groups not excluded. † oracle goal.
**There is no closed-loop simulation on STEPS (or any indoor dataset) in the sources; P1-indoor is a gap.**
