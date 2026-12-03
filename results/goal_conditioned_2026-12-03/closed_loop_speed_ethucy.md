## Closed loop, ethucy: speed variants of STREAM † (RFT only)

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.2 [0.3, 2.1] | 15.6 [11.0, 19.9] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |
| STREAM †, RFT progress weight 3 | 0.418 [0.389, 0.448] | 0.714 [0.652, 0.782] | 1.046 [0.941, 1.173] | 1.370 [1.245, 1.512] | 9.0 [6.4, 11.9] | 21.2 [16.3, 26.4] | 86.7 [84.5, 88.5] | 8.6 [6.7, 10.7] |
| STREAM †, RFT without within-horizon goals | 0.403 [0.375, 0.433] | 0.690 [0.630, 0.758] | 1.017 [0.915, 1.137] | 1.342 [1.219, 1.480] | 7.5 [5.3, 10.0] | 19.9 [14.9, 25.4] | 77.9 [75.8, 79.8] | 10.7 [8.5, 13.1] |
| STREAM goal-free without soft ORCA | 0.486 [0.453, 0.520] | 0.861 [0.792, 0.939] | 1.305 [1.191, 1.438] | 1.868 [1.713, 2.038] | 6.1 [3.7, 8.9] | 16.5 [11.8, 22.2] | 45.5 [43.4, 47.7] | 17.1 [14.1, 20.0] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_prog | stream_goal_nofilter | ADE 4.8 s | 0.013 [0.010, 0.016] | -0.001 [-0.003, 0.002] | -0.002 [-0.005, 0.001] | no |
| stream_goal_prog | stream_goal_nofilter | ADE 8 s | 0.020 [0.014, 0.025] | 0.002 [-0.003, 0.007] | -0.003 [-0.012, 0.004] | no |
| stream_goal_prog | stream_goal_nofilter | ADE 12 s | 0.033 [0.021, 0.047] | 0.008 [-0.001, 0.016] | 0.005 [-0.015, 0.021] | no |
| stream_goal_prog | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.4 [-0.3, 1.0] | 0.9 [0.1, 1.8] | 1.8 [0.9, 2.6] | no |
| stream_goal_prog | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.4 [-0.8, 1.6] | 0.7 [-0.4, 1.6] | 1.8 [0.5, 3.3] | no |
| stream_goal_prog | stream_goal_nofilter | goal reached | -0.9 [-1.6, -0.2] | 1.9 [1.4, 2.3] | 3.8 [3.0, 4.6] | no |
| stream_goal_prog | stream_goal_nofilter | freezing | -2.2 [-3.4, -1.3] | 0.1 [-0.5, 0.6] | -2.4 [-3.2, -1.7] | no |
| stream_goal_gbh | stream_goal_nofilter | ADE 4.8 s | -0.008 [-0.011, -0.006] | -0.007 [-0.011, -0.004] | -0.017 [-0.021, -0.013] | yes (-) |
| stream_goal_gbh | stream_goal_nofilter | ADE 8 s | -0.014 [-0.019, -0.008] | -0.009 [-0.016, -0.002] | -0.028 [-0.037, -0.021] | yes (-) |
| stream_goal_gbh | stream_goal_nofilter | ADE 12 s | -0.013 [-0.024, -0.001] | -0.003 [-0.018, 0.013] | -0.028 [-0.043, -0.016] | no |
| stream_goal_gbh | stream_goal_nofilter | contact < 0.2 m @ 8 s | -0.8 [-1.5, -0.1] | -0.7 [-1.5, 0.2] | 0.2 [-0.3, 0.8] | no |
| stream_goal_gbh | stream_goal_nofilter | contact < 0.4 m @ 8 s | -0.7 [-1.8, 0.2] | -0.1 [-1.2, 1.0] | -0.2 [-1.2, 0.7] | no |
| stream_goal_gbh | stream_goal_nofilter | goal reached | -8.8 [-9.9, -7.8] | -3.5 [-4.6, -2.5] | -9.2 [-10.6, -7.8] | yes (-) |
| stream_goal_gbh | stream_goal_nofilter | freezing | 2.1 [1.8, 2.5] | -0.4 [-0.9, 0.1] | 0.1 [-0.6, 0.8] | no |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| Real (replay) | 0.466 [0.426, 0.512] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 11.4 [8.7, 14.4] | - |
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |
| STREAM †, RFT progress weight 3 | 0.438 [0.399, 0.483] | 0.039 [0.030, 0.050] | 0.038 [0.030, 0.050] | 1.0 [0.6, 1.5] | 0.144 [0.137, 0.151] |
| STREAM †, RFT without within-horizon goals | 0.417 [0.379, 0.460] | 0.051 [0.039, 0.064] | 0.034 [0.028, 0.044] | 3.2 [1.8, 4.9] | 0.229 [0.217, 0.244] |
| STREAM goal-free without soft ORCA | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 0.244 [0.234, 0.254] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_prog | stream_goal_nofilter | mean_speed | 0.014 [0.012, 0.017] | 0.009 [0.008, 0.011] | 0.008 [0.004, 0.011] | yes (+) |
| stream_goal_prog | stream_goal_nofilter | w1_speed | 0.005 [-0.002, 0.007] | -0.003 [-0.007, -0.001] | -0.009 [-0.012, -0.005] | no |
| stream_goal_prog | stream_goal_nofilter | w1_nn | 0.006 [0.001, 0.010] | 0.000 [-0.003, 0.003] | 0.000 [-0.003, 0.004] | no |
| stream_goal_prog | stream_goal_nofilter | stall_pct | -0.5 [-1.1, -0.1] | -0.6 [-1.1, -0.2] | -1.8 [-2.7, -1.1] | yes (-) |
| stream_goal_prog | stream_goal_nofilter | diversity_8s | 0.026 [0.022, 0.030] | 0.001 [-0.003, 0.005] | 0.002 [-0.003, 0.006] | no |
| stream_goal_gbh | stream_goal_nofilter | mean_speed | -0.018 [-0.021, -0.015] | -0.003 [-0.006, -0.001] | -0.011 [-0.014, -0.008] | yes (-) |
| stream_goal_gbh | stream_goal_nofilter | w1_speed | 0.015 [0.009, 0.019] | 0.004 [0.001, 0.005] | 0.009 [0.006, 0.012] | yes (+) |
| stream_goal_gbh | stream_goal_nofilter | w1_nn | 0.001 [-0.004, 0.004] | -0.003 [-0.007, 0.001] | -0.003 [-0.009, 0.003] | no |
| stream_goal_gbh | stream_goal_nofilter | stall_pct | 1.4 [0.4, 2.6] | 0.9 [0.3, 1.7] | 1.3 [-0.1, 2.9] | no |
| stream_goal_gbh | stream_goal_nofilter | diversity_8s | 0.086 [0.073, 0.101] | 0.121 [0.105, 0.139] | 0.078 [0.063, 0.095] | yes (+) |
