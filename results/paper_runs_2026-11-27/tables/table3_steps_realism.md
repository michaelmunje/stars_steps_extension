**Table 3S (B) held-out STEPS (test split): contacts within 8 s (excluding observed groups), W1 to the real distributions at 8 s (speed m/s, acceleration m/s², turning deg/s, NN distance m; STREAM: mean ± sd over 3 training seeds), goal reaching and freezing over the whole window.** Source: `results/paper_runs_2026-11-27/steps/metrics/` (stats.csv, paired.csv, kinematics_8s.csv, diversity.csv).

| # | Method | contact < 0.2 m (%) | contact < 0.4 m (%) | W1 speed | W1 accel. | W1 turning | W1 NN dist. | goal reached (%) | freezing (%) | rollout div. 8 s (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Real data | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | 0 (ref.) | 0 (ref.) | 0 (ref.) | 0 (ref.) | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | – |
| 2 | Constant velocity | 2.9 [2.3, 3.6] | 6.2 [5.4, 7.1] | 0.007 | 0.280 | 124.745 | 0.076 | 49.0 [45.2, 52.8] | 3.1 [2.6, 3.5] | – |
| 3 | SFM (CV goal) | 0.1 [0.0, 0.2] | 0.9 [0.6, 1.4] | 0.009 | 0.256 | 119.803 | 0.165 | 49.4 [45.5, 53.4] | 5.3 [4.7, 6.0] | – |
| 4 | ORCA (CV goal) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.023 | 0.269 | 123.688 | 0.050 | 48.3 [44.4, 52.4] | 6.1 [5.4, 6.9] | – |
| 5 | SFM (true goal) † | 0.0 [0.0, 0.1] | 1.0 [0.6, 1.4] | 0.024 | 0.248 | 113.806 | 0.147 | 86.3 [83.8, 88.7] | 2.4 [2.0, 2.9] | – |
| 6 | ORCA (true goal) † | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.041 | 0.266 | 121.353 | 0.033 | 88.1 [85.6, 90.5] | 2.3 [1.8, 2.7] | – |
| 7 | SocialVAE (iterative closed loop) | 2.4 [2.1, 2.7] | 5.9 [5.4, 6.4] | 0.045 | 0.179 | 100.161 | 0.042 | 47.1 [43.3, 51.3] | 4.2 [3.7, 4.8] | 1.330 |
| 8 | STREAM (goal-free) | 0.0 [0.0, 0.0] | 0.2 [0.1, 0.4] | 0.058 ± 0.001 | 0.238 ± 0.006 | 118.964 ± 0.200 | 0.009 ± 0.001 | 51.0 [47.0, 55.1] | 6.9 [6.1, 7.7] | 0.070 ± 0.003 |
| 9 | STREAM (goal-conditioned) † | 0.0 [0.0, 0.0] | 0.3 [0.1, 0.5] | 0.057 ± 0.004 | 0.216 ± 0.016 | 116.685 ± 0.551 | 0.009 ± 0.001 | 73.6 [70.4, 76.9] | 6.3 [5.6, 7.1] | 0.037 ± 0.000 |
| 10 | SocialVAE (iterative) + soft ORCA | 0.0 [0.0, 0.0] | 5.0 [4.5, 5.5] | 0.044 | 0.179 | 100.697 | 0.041 | 47.1 [43.2, 51.3] | 4.2 [3.7, 4.7] | 1.312 |
| 11 | STREAM (goal-conditioned) † without soft ORCA | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 0.058 ± 0.004 | 0.217 ± 0.016 | 116.784 ± 0.565 | 0.007 ± 0.001 | 73.7 [70.5, 77.1] | 6.3 [5.6, 7.1] | 0.036 ± 0.000 |
| abl. | STREAM-goal † without RFT (ablation) | 0.0 [0.0, 0.0] | 0.5 [0.4, 0.7] | 0.070 ± 0.006 | 0.261 ± 0.017 | 111.596 ± 0.404 | 0.008 ± 0.000 | 70.1 [66.9, 73.6] | 6.9 [6.1, 7.7] | 0.211 ± 0.011 |
