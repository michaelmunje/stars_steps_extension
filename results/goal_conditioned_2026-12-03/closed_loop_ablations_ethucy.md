## Closed loop, ethucy: one-change ablations of STREAM †

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |
| STREAM † without SSL init (end-to-end encoder) | 0.439 [0.409, 0.471] | 0.746 [0.682, 0.815] | 1.090 [0.986, 1.212] | 1.431 [1.311, 1.571] | 9.2 [6.5, 12.1] | 21.6 [16.5, 27.1] | 85.5 [83.5, 87.1] | 12.4 [10.4, 14.5] |
| STREAM † without node motion features (edge-only SSL encoder) | 0.431 [0.402, 0.461] | 0.727 [0.666, 0.795] | 1.057 [0.959, 1.176] | 1.408 [1.290, 1.549] | 8.0 [5.0, 11.2] | 20.2 [15.1, 25.9] | 77.4 [74.7, 80.2] | 14.9 [12.2, 17.4] |
| STREAM † with a deterministic decoder (no CVAE) | 0.412 [0.384, 0.443] | 0.706 [0.648, 0.771] | 1.034 [0.936, 1.150] | 1.360 [1.246, 1.488] | 11.1 [7.9, 14.7] | 23.6 [18.8, 29.1] | 85.2 [83.1, 87.3] | 11.6 [9.3, 14.0] |
| STREAM † with the SSL encoder frozen | 0.434 [0.405, 0.466] | 0.741 [0.682, 0.809] | 1.074 [0.976, 1.193] | 1.419 [1.304, 1.554] | 13.4 [9.7, 17.5] | 27.6 [21.9, 33.3] | 82.7 [80.4, 84.9] | 13.6 [11.1, 16.3] |
| STREAM † without RFT (no filter) | 0.518 [0.488, 0.550] | 0.983 [0.909, 1.064] | 1.547 [1.415, 1.696] | 2.065 [1.901, 2.249] | 11.3 [8.6, 13.9] | 27.0 [21.6, 31.8] | 80.5 [78.8, 82.3] | 13.6 [11.5, 15.7] |
| STREAM †, LOSO fine-tuned (B'†) + per-fold RFT | 0.499 [0.468, 0.532] | 0.930 [0.850, 1.017] | 1.442 [1.298, 1.607] | 1.796 [1.630, 1.972] | 12.2 [9.1, 15.3] | 27.8 [21.7, 33.6] | 91.1 [89.6, 92.3] | 7.0 [5.6, 8.7] |
| STREAM †, ETH/UCY only (LOSO from scratch + per-fold RFT) | 0.514 [0.482, 0.553] | 0.928 [0.850, 1.021] | 1.430 [1.294, 1.598] | 1.817 [1.664, 2.000] | 17.2 [12.7, 21.6] | 34.6 [27.7, 40.6] | 79.4 [77.5, 81.3] | 8.4 [7.3, 9.5] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nossl | stream_goal_nofilter | ADE 4.8 s | 0.019 [0.014, 0.024] | 0.018 [0.013, 0.022] | 0.038 [0.031, 0.045] | yes (+) |
| stream_goal_nossl | stream_goal_nofilter | ADE 8 s | 0.027 [0.015, 0.037] | 0.033 [0.023, 0.043] | 0.054 [0.041, 0.068] | yes (+) |
| stream_goal_nossl | stream_goal_nofilter | ADE 12 s | 0.046 [0.024, 0.067] | 0.059 [0.037, 0.079] | 0.073 [0.048, 0.099] | yes (+) |
| stream_goal_nossl | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.1 [-1.1, 1.2] | 1.8 [0.7, 3.0] | 1.8 [0.8, 2.6] | no |
| stream_goal_nossl | stream_goal_nofilter | contact < 0.4 m @ 8 s | 1.4 [0.1, 2.6] | 1.2 [-0.6, 2.8] | 1.5 [0.0, 3.0] | no |
| stream_goal_nossl | stream_goal_nofilter | goal reached | -0.3 [-1.1, 0.4] | 2.4 [1.3, 3.4] | -1.0 [-2.1, 0.0] | no |
| stream_goal_nossl | stream_goal_nofilter | freezing | 2.4 [1.8, 3.1] | 2.5 [1.4, 3.5] | 1.8 [0.5, 3.4] | yes (+) |
| stream_goal_nonf | stream_goal_nofilter | ADE 4.8 s | 0.023 [0.014, 0.034] | 0.015 [0.007, 0.024] | 0.012 [0.004, 0.020] | yes (+) |
| stream_goal_nonf | stream_goal_nofilter | ADE 8 s | 0.034 [0.015, 0.056] | 0.017 [0.003, 0.032] | 0.008 [-0.008, 0.023] | no |
| stream_goal_nonf | stream_goal_nofilter | ADE 12 s | 0.056 [0.023, 0.093] | 0.010 [-0.016, 0.036] | 0.012 [-0.015, 0.040] | no |
| stream_goal_nonf | stream_goal_nofilter | contact < 0.2 m @ 8 s | 1.0 [-0.6, 2.6] | -0.3 [-1.3, 0.7] | -0.6 [-1.3, 0.3] | no |
| stream_goal_nonf | stream_goal_nofilter | contact < 0.4 m @ 8 s | 2.4 [0.9, 3.8] | -1.4 [-2.8, 0.1] | -1.2 [-2.8, 0.2] | no |
| stream_goal_nonf | stream_goal_nofilter | goal reached | -7.3 [-8.9, -5.6] | -9.8 [-12.1, -7.6] | -5.9 [-7.4, -4.3] | yes (-) |
| stream_goal_nonf | stream_goal_nofilter | freezing | 4.8 [3.3, 6.3] | 5.7 [3.8, 7.4] | 3.9 [2.1, 5.5] | yes (+) |
| stream_goal_det | stream_goal_nofilter | ADE 4.8 s | -0.001 [-0.005, 0.003] | -0.004 [-0.009, 0.001] | 0.001 [-0.004, 0.005] | no |
| stream_goal_det | stream_goal_nofilter | ADE 8 s | -0.002 [-0.011, 0.005] | -0.002 [-0.013, 0.009] | -0.001 [-0.015, 0.011] | no |
| stream_goal_det | stream_goal_nofilter | ADE 12 s | 0.006 [-0.006, 0.018] | 0.005 [-0.017, 0.025] | -0.000 [-0.024, 0.023] | no |
| stream_goal_det | stream_goal_nofilter | contact < 0.2 m @ 8 s | 2.0 [0.5, 3.5] | 3.1 [1.8, 4.5] | 4.4 [3.0, 5.7] | yes (+) |
| stream_goal_det | stream_goal_nofilter | contact < 0.4 m @ 8 s | 2.4 [0.4, 4.2] | 3.1 [1.6, 4.5] | 4.6 [2.8, 6.2] | yes (+) |
| stream_goal_det | stream_goal_nofilter | goal reached | -4.6 [-5.6, -3.5] | 2.0 [1.0, 2.9] | 3.1 [2.2, 4.0] | no |
| stream_goal_det | stream_goal_nofilter | freezing | 5.6 [4.2, 6.9] | 1.3 [0.4, 2.2] | -2.4 [-3.6, -1.2] | no |
| stream_goal_frozen | stream_goal_nofilter | ADE 4.8 s | 0.029 [0.024, 0.035] | 0.008 [0.004, 0.013] | 0.023 [0.018, 0.027] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | ADE 8 s | 0.046 [0.034, 0.058] | 0.019 [0.010, 0.030] | 0.037 [0.028, 0.047] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | ADE 12 s | 0.061 [0.031, 0.089] | 0.020 [0.004, 0.037] | 0.047 [0.025, 0.071] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | contact < 0.2 m @ 8 s | 5.8 [3.7, 8.0] | 4.8 [3.2, 6.3] | 5.8 [4.2, 7.8] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | contact < 0.4 m @ 8 s | 8.1 [6.0, 10.3] | 6.1 [4.6, 7.5] | 7.7 [5.8, 9.5] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | goal reached | -4.6 [-5.7, -3.5] | -2.9 [-4.0, -1.8] | 0.3 [-1.0, 1.4] | no |
| stream_goal_frozen | stream_goal_nofilter | freezing | 4.1 [3.2, 5.2] | 5.0 [3.9, 6.1] | 1.4 [0.2, 2.6] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | ADE 4.8 s | 0.095 [0.083, 0.107] | 0.102 [0.088, 0.113] | 0.115 [0.101, 0.129] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | ADE 8 s | 0.247 [0.211, 0.278] | 0.272 [0.235, 0.301] | 0.309 [0.267, 0.350] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | ADE 12 s | 0.451 [0.384, 0.517] | 0.487 [0.417, 0.546] | 0.611 [0.515, 0.697] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | contact < 0.2 m @ 8 s | 2.6 [1.0, 4.2] | 3.3 [2.1, 4.5] | 4.2 [2.6, 5.7] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | contact < 0.4 m @ 8 s | 5.7 [3.7, 7.9] | 5.9 [4.1, 7.6] | 8.5 [5.7, 11.6] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | goal reached | -5.6 [-7.1, -4.1] | -2.8 [-3.6, -1.9] | -5.3 [-7.4, -3.3] | yes (-) |
| stream_goal_norft_nofilter | stream_goal_nofilter | freezing | 5.6 [4.6, 6.6] | 5.2 [4.2, 6.3] | -0.4 [-1.5, 1.0] | no |
| stream_goal_loso | stream_goal_nofilter | ADE 4.8 s | 0.072 [0.045, 0.096] | 0.088 [0.070, 0.105] | 0.096 [0.064, 0.127] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | ADE 8 s | 0.188 [0.127, 0.240] | 0.248 [0.207, 0.287] | 0.231 [0.157, 0.299] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | ADE 12 s | 0.364 [0.262, 0.459] | 0.453 [0.373, 0.522] | 0.415 [0.291, 0.529] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | contact < 0.2 m @ 8 s | 3.6 [1.7, 5.3] | 4.3 [2.7, 5.7] | 5.0 [3.1, 6.9] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | contact < 0.4 m @ 8 s | 7.2 [4.3, 9.9] | 7.0 [4.6, 8.9] | 8.5 [5.2, 11.6] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | goal reached | 4.1 [2.7, 5.4] | 5.9 [4.1, 7.5] | 8.1 [6.5, 9.7] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | freezing | -0.9 [-2.0, 0.1] | -2.1 [-3.5, -0.9] | -6.2 [-7.8, -4.4] | no |
| stream_goal_ethucyonly | stream_goal_nofilter | ADE 4.8 s | 0.148 [0.118, 0.177] | 0.078 [0.054, 0.102] | 0.075 [0.060, 0.092] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | ADE 8 s | 0.330 [0.256, 0.397] | 0.163 [0.109, 0.215] | 0.168 [0.139, 0.199] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | ADE 12 s | 0.597 [0.467, 0.714] | 0.285 [0.185, 0.374] | 0.316 [0.266, 0.366] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | contact < 0.2 m @ 8 s | 9.6 [6.3, 12.7] | 9.9 [6.7, 12.4] | 8.3 [6.0, 10.3] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | contact < 0.4 m @ 8 s | 17.1 [13.0, 21.3] | 13.1 [9.5, 16.1] | 12.7 [9.6, 15.7] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | goal reached | -2.0 [-3.3, -0.8] | -13.6 [-15.5, -12.0] | -1.2 [-3.0, 0.5] | no |
| stream_goal_ethucyonly | stream_goal_nofilter | freezing | -2.7 [-4.8, -0.8] | -4.9 [-6.8, -3.2] | 2.6 [0.5, 5.5] | no |
| stream_goal_ethucyonly | stream_goal_loso | ADE 4.8 s | 0.077 [0.059, 0.096] | -0.010 [-0.027, 0.012] | -0.021 [-0.045, 0.004] | no |
| stream_goal_ethucyonly | stream_goal_loso | ADE 8 s | 0.142 [0.098, 0.188] | -0.084 [-0.125, -0.037] | -0.064 [-0.120, -0.001] | no |
| stream_goal_ethucyonly | stream_goal_loso | ADE 12 s | 0.233 [0.152, 0.312] | -0.168 [-0.236, -0.099] | -0.099 [-0.199, 0.018] | no |
| stream_goal_ethucyonly | stream_goal_loso | contact < 0.2 m @ 8 s | 6.1 [4.0, 8.2] | 5.6 [3.3, 7.9] | 3.4 [1.4, 5.3] | yes (+) |
| stream_goal_ethucyonly | stream_goal_loso | contact < 0.4 m @ 8 s | 9.8 [7.3, 12.9] | 6.1 [3.4, 9.0] | 4.3 [1.8, 6.8] | yes (+) |
| stream_goal_ethucyonly | stream_goal_loso | goal reached | -6.1 [-7.6, -4.8] | -19.5 [-21.7, -17.0] | -9.4 [-11.6, -7.3] | yes (-) |
| stream_goal_ethucyonly | stream_goal_loso | freezing | -1.8 [-3.5, -0.3] | -2.7 [-4.1, -1.5] | 8.8 [6.4, 11.0] | no |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |
| STREAM † without SSL init (end-to-end encoder) | 0.423 [0.386, 0.465] | 0.046 [0.033, 0.061] | 0.038 [0.030, 0.055] | 3.0 [2.1, 4.0] | 0.209 [0.201, 0.218] |
| STREAM † without node motion features (edge-only SSL encoder) | 0.435 [0.395, 0.480] | 0.038 [0.029, 0.049] | 0.033 [0.026, 0.047] | 5.0 [3.3, 6.9] | 0.183 [0.176, 0.190] |
| STREAM † with a deterministic decoder (no CVAE) | 0.427 [0.388, 0.473] | 0.041 [0.030, 0.053] | 0.036 [0.030, 0.049] | 1.8 [1.1, 2.6] | 0.000 [0.000, 0.000] |
| STREAM † with the SSL encoder frozen | 0.429 [0.389, 0.473] | 0.040 [0.029, 0.053] | 0.040 [0.033, 0.054] | 3.0 [1.9, 4.3] | 0.170 [0.161, 0.179] |
| STREAM † without RFT (no filter) | 0.525 [0.486, 0.570] | 0.073 [0.063, 0.082] | 0.079 [0.062, 0.098] | 3.8 [2.9, 5.0] | 1.031 [0.971, 1.090] |
| STREAM †, LOSO fine-tuned (B'†) + per-fold RFT | 0.551 [0.507, 0.596] | 0.092 [0.073, 0.110] | 0.045 [0.035, 0.062] | 2.3 [1.5, 3.4] | 0.341 [0.320, 0.364] |
| STREAM †, ETH/UCY only (LOSO from scratch + per-fold RFT) | 0.513 [0.472, 0.558] | 0.062 [0.053, 0.072] | 0.072 [0.057, 0.091] | 7.1 [5.6, 8.5] | 0.610 [0.589, 0.633] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nossl | stream_goal_nofilter | mean_speed | -0.000 [-0.005, 0.004] | 0.001 [-0.003, 0.006] | -0.016 [-0.022, -0.011] | no |
| stream_goal_nossl | stream_goal_nofilter | w1_speed | -0.002 [-0.005, 0.003] | -0.002 [-0.008, 0.002] | 0.016 [0.011, 0.022] | no |
| stream_goal_nossl | stream_goal_nofilter | w1_nn | 0.007 [-0.001, 0.014] | 0.007 [0.001, 0.012] | -0.005 [-0.012, 0.007] | no |
| stream_goal_nossl | stream_goal_nofilter | stall_pct | 0.3 [-0.3, 0.9] | 1.0 [0.3, 1.9] | 1.7 [0.8, 2.7] | no |
| stream_goal_nossl | stream_goal_nofilter | diversity_8s | 0.037 [0.030, 0.045] | 0.045 [0.038, 0.052] | 0.142 [0.131, 0.154] | yes (+) |
| stream_goal_nonf | stream_goal_nofilter | mean_speed | 0.021 [0.012, 0.029] | -0.008 [-0.017, -0.001] | 0.010 [0.004, 0.016] | no |
| stream_goal_nonf | stream_goal_nofilter | w1_speed | -0.009 [-0.015, -0.003] | 0.008 [0.000, 0.014] | -0.008 [-0.015, -0.002] | no |
| stream_goal_nonf | stream_goal_nofilter | w1_nn | 0.003 [-0.003, 0.008] | 0.003 [-0.004, 0.009] | -0.011 [-0.015, -0.005] | no |
| stream_goal_nonf | stream_goal_nofilter | stall_pct | 1.7 [0.7, 2.9] | 4.3 [2.6, 6.2] | 3.0 [1.4, 4.8] | yes (+) |
| stream_goal_nonf | stream_goal_nofilter | diversity_8s | 0.058 [0.052, 0.066] | 0.050 [0.042, 0.057] | 0.037 [0.030, 0.043] | yes (+) |
| stream_goal_det | stream_goal_nofilter | mean_speed | -0.013 [-0.017, -0.008] | -0.000 [-0.004, 0.004] | 0.011 [0.007, 0.016] | no |
| stream_goal_det | stream_goal_nofilter | w1_speed | 0.010 [0.002, 0.014] | -0.001 [-0.005, 0.002] | -0.010 [-0.016, -0.003] | no |
| stream_goal_det | stream_goal_nofilter | w1_nn | 0.000 [-0.004, 0.005] | -0.001 [-0.007, 0.005] | 0.002 [-0.003, 0.007] | no |
| stream_goal_det | stream_goal_nofilter | stall_pct | 1.1 [0.3, 1.8] | -0.4 [-1.2, 0.3] | -1.1 [-1.7, -0.6] | no |
| stream_goal_det | stream_goal_nofilter | diversity_8s | -0.130 [-0.137, -0.123] | -0.133 [-0.141, -0.125] | -0.139 [-0.146, -0.133] | yes (-) |
| stream_goal_frozen | stream_goal_nofilter | mean_speed | 0.005 [0.000, 0.010] | -0.014 [-0.019, -0.009] | 0.013 [0.006, 0.019] | no |
| stream_goal_frozen | stream_goal_nofilter | w1_speed | 0.001 [-0.003, 0.005] | 0.011 [0.002, 0.016] | -0.015 [-0.020, -0.008] | no |
| stream_goal_frozen | stream_goal_nofilter | w1_nn | 0.010 [0.004, 0.016] | 0.003 [-0.004, 0.009] | 0.003 [-0.003, 0.010] | no |
| stream_goal_frozen | stream_goal_nofilter | stall_pct | 1.0 [0.3, 1.9] | 1.6 [0.7, 2.4] | 0.4 [-0.6, 1.4] | no |
| stream_goal_frozen | stream_goal_nofilter | diversity_8s | 0.049 [0.041, 0.056] | 0.025 [0.018, 0.031] | 0.033 [0.025, 0.040] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | mean_speed | 0.073 [0.060, 0.085] | 0.110 [0.096, 0.124] | 0.110 [0.092, 0.129] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | w1_speed | 0.012 [-0.006, 0.030] | 0.050 [0.031, 0.067] | 0.030 [0.005, 0.056] | no |
| stream_goal_norft_nofilter | stream_goal_nofilter | w1_nn | 0.043 [0.025, 0.057] | 0.040 [0.025, 0.053] | 0.048 [0.028, 0.068] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | stall_pct | 1.6 [0.9, 2.4] | 3.2 [2.4, 4.0] | 0.8 [-0.4, 1.8] | no |
| stream_goal_norft_nofilter | stream_goal_nofilter | diversity_8s | 0.856 [0.808, 0.901] | 0.858 [0.795, 0.916] | 0.975 [0.891, 1.065] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | mean_speed | 0.106 [0.082, 0.129] | 0.131 [0.112, 0.148] | 0.133 [0.106, 0.159] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | w1_speed | 0.041 [0.015, 0.060] | 0.059 [0.037, 0.078] | 0.052 [0.024, 0.078] | yes (+) |
| stream_goal_loso | stream_goal_nofilter | w1_nn | 0.014 [0.002, 0.023] | 0.008 [-0.003, 0.022] | 0.006 [-0.004, 0.017] | no |
| stream_goal_loso | stream_goal_nofilter | stall_pct | 0.8 [-0.0, 1.7] | 1.1 [0.0, 2.2] | -0.9 [-1.7, -0.1] | no |
| stream_goal_loso | stream_goal_nofilter | diversity_8s | 0.189 [0.174, 0.203] | 0.224 [0.202, 0.246] | 0.209 [0.182, 0.235] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | mean_speed | 0.143 [0.121, 0.163] | 0.060 [0.045, 0.075] | 0.051 [0.042, 0.061] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | w1_speed | 0.076 [0.051, 0.096] | 0.003 [-0.011, 0.018] | -0.020 [-0.036, 0.001] | no |
| stream_goal_ethucyonly | stream_goal_nofilter | w1_nn | 0.034 [0.019, 0.046] | 0.025 [0.011, 0.039] | 0.050 [0.034, 0.067] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | stall_pct | 2.9 [2.2, 3.9] | 7.1 [5.4, 8.9] | 5.4 [3.0, 7.9] | yes (+) |
| stream_goal_ethucyonly | stream_goal_nofilter | diversity_8s | 0.445 [0.425, 0.467] | 0.371 [0.347, 0.399] | 0.611 [0.582, 0.641] | yes (+) |
| stream_goal_ethucyonly | stream_goal_loso | mean_speed | 0.038 [0.025, 0.051] | -0.070 [-0.083, -0.058] | -0.082 [-0.111, -0.054] | no |
| stream_goal_ethucyonly | stream_goal_loso | w1_speed | 0.035 [0.024, 0.047] | -0.055 [-0.066, -0.042] | -0.072 [-0.092, -0.047] | no |
| stream_goal_ethucyonly | stream_goal_loso | w1_nn | 0.020 [0.008, 0.033] | 0.017 [0.002, 0.030] | 0.044 [0.031, 0.055] | yes (+) |
| stream_goal_ethucyonly | stream_goal_loso | stall_pct | 2.2 [1.2, 3.3] | 6.0 [3.8, 8.3] | 6.3 [4.2, 8.6] | yes (+) |
| stream_goal_ethucyonly | stream_goal_loso | diversity_8s | 0.256 [0.233, 0.282] | 0.147 [0.113, 0.187] | 0.402 [0.373, 0.432] | yes (+) |
