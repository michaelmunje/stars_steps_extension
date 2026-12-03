## Closed loop, steps: speed variants of STREAM † (RFT only)

600 steps windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| STREAM-goal † without soft ORCA | 0.097 [0.090, 0.104] | 0.123 [0.113, 0.134] | 0.143 [0.130, 0.158] | 0.212 [0.190, 0.234] | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 73.7 [70.5, 77.1] | 6.3 [5.6, 7.1] |
| STREAM †, RFT progress weight 3 | 0.100 [0.093, 0.108] | 0.127 [0.117, 0.139] | 0.149 [0.135, 0.164] | 0.218 [0.197, 0.241] | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | 74.2 [70.9, 77.6] | 6.0 [5.3, 6.8] |
| STREAM †, RFT without within-horizon goals | 0.096 [0.089, 0.104] | 0.122 [0.112, 0.133] | 0.143 [0.129, 0.157] | 0.211 [0.190, 0.234] | 0.0 [0.0, 0.0] | 0.2 [0.1, 0.4] | 68.4 [64.9, 72.0] | 6.4 [5.7, 7.3] |
| STREAM goal-free without soft ORCA | 0.106 [0.098, 0.114] | 0.140 [0.127, 0.153] | 0.169 [0.152, 0.187] | 0.261 [0.235, 0.289] | 0.0 [0.0, 0.1] | 0.2 [0.1, 0.4] | 51.0 [47.1, 54.9] | 6.9 [6.1, 7.7] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_prog | stream_goal_nofilter | ADE 4.8 s | 0.004 [0.003, 0.005] | 0.001 [0.001, 0.002] | 0.006 [0.005, 0.006] | yes (+) |
| stream_goal_prog | stream_goal_nofilter | ADE 8 s | 0.006 [0.005, 0.007] | 0.001 [0.000, 0.002] | 0.006 [0.005, 0.008] | yes (+) |
| stream_goal_prog | stream_goal_nofilter | ADE 12 s | 0.009 [0.007, 0.011] | 0.001 [-0.000, 0.003] | 0.007 [0.005, 0.009] | no |
| stream_goal_prog | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.1] | 0.0 [-0.0, 0.1] | 0.1 [-0.0, 0.1] | no |
| stream_goal_prog | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.1 [-0.0, 0.2] | 0.1 [-0.0, 0.2] | 0.1 [-0.0, 0.2] | no |
| stream_goal_prog | stream_goal_nofilter | goal reached | 0.6 [0.1, 1.2] | -0.3 [-0.9, 0.4] | 1.2 [0.4, 2.1] | no |
| stream_goal_prog | stream_goal_nofilter | freezing | -0.7 [-1.0, -0.5] | -0.1 [-0.2, 0.0] | -0.2 [-0.3, -0.0] | no |
| stream_goal_gbh | stream_goal_nofilter | ADE 4.8 s | 0.001 [-0.000, 0.001] | -0.001 [-0.001, -0.000] | -0.001 [-0.002, -0.000] | no |
| stream_goal_gbh | stream_goal_nofilter | ADE 8 s | 0.001 [-0.000, 0.002] | -0.001 [-0.002, 0.001] | -0.002 [-0.003, -0.000] | no |
| stream_goal_gbh | stream_goal_nofilter | ADE 12 s | 0.001 [-0.001, 0.002] | -0.001 [-0.002, 0.001] | -0.002 [-0.003, -0.000] | no |
| stream_goal_gbh | stream_goal_nofilter | contact < 0.2 m @ 8 s | -0.0 [-0.1, 0.0] | -0.1 [-0.2, 0.0] | -0.1 [-0.2, 0.0] | no |
| stream_goal_gbh | stream_goal_nofilter | contact < 0.4 m @ 8 s | -0.1 [-0.2, 0.0] | 0.0 [-0.1, 0.1] | -0.1 [-0.2, -0.0] | no |
| stream_goal_gbh | stream_goal_nofilter | goal reached | -4.6 [-6.1, -3.1] | -5.3 [-6.7, -3.9] | -6.1 [-8.2, -4.0] | yes (-) |
| stream_goal_gbh | stream_goal_nofilter | freezing | 0.1 [-0.0, 0.2] | 0.2 [0.1, 0.3] | 0.1 [-0.0, 0.2] | no |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| Real (replay) | 0.092 [0.087, 0.097] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 27.4 [23.1, 32.1] | - |
| STREAM-goal † without soft ORCA | 0.039 [0.035, 0.043] | 0.055 [0.052, 0.058] | 0.007 [0.006, 0.012] | 33.8 [28.6, 39.7] | 0.036 [0.033, 0.040] |
| STREAM †, RFT progress weight 3 | 0.043 [0.039, 0.047] | 0.052 [0.049, 0.055] | 0.008 [0.007, 0.013] | 30.3 [25.3, 35.7] | 0.045 [0.041, 0.049] |
| STREAM †, RFT without within-horizon goals | 0.034 [0.030, 0.039] | 0.058 [0.055, 0.061] | 0.008 [0.007, 0.013] | 36.8 [31.8, 42.3] | 0.048 [0.044, 0.053] |
| STREAM goal-free without soft ORCA | 0.036 [0.032, 0.041] | 0.056 [0.052, 0.059] | 0.008 [0.007, 0.013] | 38.2 [32.9, 43.4] | 0.069 [0.062, 0.076] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_prog | stream_goal_nofilter | mean_speed | 0.017 [0.017, 0.017] | 0.004 [0.004, 0.005] | -0.009 [-0.009, -0.008] | no |
| stream_goal_prog | stream_goal_nofilter | w1_speed | -0.011 [-0.012, -0.011] | -0.003 [-0.003, -0.002] | 0.004 [0.004, 0.005] | no |
| stream_goal_prog | stream_goal_nofilter | w1_nn | 0.002 [-0.000, 0.003] | -0.000 [-0.001, 0.001] | 0.002 [0.000, 0.004] | no |
| stream_goal_prog | stream_goal_nofilter | stall_pct | -5.3 [-7.5, -3.3] | -1.7 [-3.2, -0.4] | -3.7 [-6.1, -1.3] | yes (-) |
| stream_goal_prog | stream_goal_nofilter | diversity_8s | 0.013 [0.011, 0.016] | 0.002 [-0.000, 0.003] | 0.013 [0.011, 0.014] | no |
| stream_goal_gbh | stream_goal_nofilter | mean_speed | 0.000 [-0.000, 0.000] | -0.001 [-0.001, -0.001] | -0.013 [-0.013, -0.012] | no |
| stream_goal_gbh | stream_goal_nofilter | w1_speed | -0.000 [-0.000, 0.000] | 0.001 [0.000, 0.001] | 0.008 [0.008, 0.009] | no |
| stream_goal_gbh | stream_goal_nofilter | w1_nn | 0.002 [0.000, 0.003] | -0.001 [-0.002, 0.001] | 0.000 [-0.001, 0.002] | no |
| stream_goal_gbh | stream_goal_nofilter | stall_pct | 3.0 [1.4, 4.6] | 1.7 [-0.5, 3.9] | 4.2 [1.9, 6.4] | no |
| stream_goal_gbh | stream_goal_nofilter | diversity_8s | 0.013 [0.010, 0.016] | 0.015 [0.012, 0.018] | 0.009 [0.006, 0.012] | yes (+) |
