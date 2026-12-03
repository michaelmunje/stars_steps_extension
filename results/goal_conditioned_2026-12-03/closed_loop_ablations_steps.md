## Closed loop, steps: one-change ablations of STREAM †

600 steps windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.097 [0.090, 0.104] | 0.123 [0.113, 0.134] | 0.143 [0.130, 0.158] | 0.212 [0.190, 0.234] | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 73.7 [70.5, 77.1] | 6.3 [5.6, 7.1] |
| STREAM † without SSL init (end-to-end encoder) | 0.099 [0.092, 0.107] | 0.127 [0.116, 0.138] | 0.148 [0.134, 0.163] | 0.218 [0.197, 0.242] | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 74.9 [71.7, 78.2] | 6.0 [5.3, 6.8] |
| STREAM † without node motion features (edge-only SSL encoder) | 0.100 [0.093, 0.108] | 0.127 [0.116, 0.138] | 0.148 [0.135, 0.163] | 0.220 [0.198, 0.244] | 0.1 [0.0, 0.2] | 0.3 [0.2, 0.5] | 72.6 [69.4, 76.0] | 6.3 [5.6, 7.1] |
| STREAM † with a deterministic decoder (no CVAE) | 0.097 [0.090, 0.105] | 0.123 [0.113, 0.134] | 0.144 [0.130, 0.158] | 0.211 [0.190, 0.233] | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | 73.1 [69.8, 76.5] | 6.5 [5.7, 7.3] |
| STREAM † with the SSL encoder frozen | 0.100 [0.093, 0.108] | 0.127 [0.116, 0.138] | 0.147 [0.134, 0.162] | 0.216 [0.196, 0.239] | 0.4 [0.2, 0.6] | 1.0 [0.7, 1.3] | 73.7 [70.3, 77.0] | 6.4 [5.6, 7.1] |
| STREAM † without RFT (no filter) | 0.106 [0.098, 0.114] | 0.136 [0.124, 0.148] | 0.161 [0.146, 0.178] | 0.240 [0.217, 0.265] | 0.2 [0.1, 0.3] | 0.6 [0.4, 0.8] | 70.1 [66.9, 73.5] | 6.9 [6.1, 7.7] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nossl | stream_goal_nofilter | ADE 4.8 s | 0.001 [-0.000, 0.002] | 0.000 [-0.001, 0.001] | 0.007 [0.005, 0.008] | no |
| stream_goal_nossl | stream_goal_nofilter | ADE 8 s | 0.002 [-0.000, 0.004] | 0.001 [-0.001, 0.002] | 0.009 [0.007, 0.011] | no |
| stream_goal_nossl | stream_goal_nofilter | ADE 12 s | 0.003 [0.000, 0.006] | 0.001 [-0.001, 0.003] | 0.011 [0.008, 0.014] | no |
| stream_goal_nossl | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.0 [-0.0, 0.1] | -0.0 [-0.1, 0.1] | -0.0 [-0.1, 0.0] | no |
| stream_goal_nossl | stream_goal_nofilter | contact < 0.4 m @ 8 s | -0.0 [-0.1, 0.1] | 0.0 [-0.1, 0.1] | -0.0 [-0.1, 0.1] | no |
| stream_goal_nossl | stream_goal_nofilter | goal reached | 1.4 [0.0, 2.8] | 1.2 [-0.0, 2.5] | 1.2 [0.1, 2.4] | no |
| stream_goal_nossl | stream_goal_nofilter | freezing | -0.1 [-0.2, 0.1] | -0.4 [-0.6, -0.2] | -0.4 [-0.6, -0.2] | no |
| stream_goal_nonf | stream_goal_nofilter | ADE 4.8 s | 0.004 [0.002, 0.005] | 0.003 [0.002, 0.005] | 0.003 [0.002, 0.004] | yes (+) |
| stream_goal_nonf | stream_goal_nofilter | ADE 8 s | 0.005 [0.003, 0.008] | 0.005 [0.003, 0.007] | 0.002 [0.000, 0.004] | yes (+) |
| stream_goal_nonf | stream_goal_nofilter | ADE 12 s | 0.007 [0.004, 0.010] | 0.006 [0.003, 0.009] | 0.002 [-0.001, 0.004] | no |
| stream_goal_nonf | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.0 [-0.0, 0.1] | -0.0 [-0.1, 0.1] | 0.0 [-0.0, 0.1] | no |
| stream_goal_nonf | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.0 [-0.1, 0.1] | 0.0 [-0.1, 0.1] | 0.1 [-0.1, 0.2] | no |
| stream_goal_nonf | stream_goal_nofilter | goal reached | -0.3 [-1.3, 0.7] | -0.9 [-1.8, -0.0] | -2.0 [-3.4, -0.6] | no |
| stream_goal_nonf | stream_goal_nofilter | freezing | -0.0 [-0.2, 0.1] | 0.1 [-0.1, 0.3] | -0.0 [-0.2, 0.2] | no |
| stream_goal_det | stream_goal_nofilter | ADE 4.8 s | 0.001 [0.000, 0.003] | 0.000 [-0.001, 0.001] | -0.000 [-0.001, 0.001] | no |
| stream_goal_det | stream_goal_nofilter | ADE 8 s | 0.002 [-0.000, 0.004] | 0.000 [-0.001, 0.002] | -0.001 [-0.003, 0.001] | no |
| stream_goal_det | stream_goal_nofilter | ADE 12 s | 0.002 [-0.001, 0.005] | -0.000 [-0.003, 0.002] | -0.001 [-0.004, 0.001] | no |
| stream_goal_det | stream_goal_nofilter | contact < 0.2 m @ 8 s | -0.0 [-0.0, 0.0] | 0.0 [-0.1, 0.2] | 0.0 [-0.0, 0.1] | no |
| stream_goal_det | stream_goal_nofilter | contact < 0.4 m @ 8 s | -0.0 [-0.2, 0.1] | 0.2 [0.0, 0.3] | 0.1 [-0.0, 0.3] | no |
| stream_goal_det | stream_goal_nofilter | goal reached | -1.7 [-2.8, -0.6] | 1.0 [-0.5, 2.4] | -1.0 [-2.1, 0.0] | no |
| stream_goal_det | stream_goal_nofilter | freezing | 0.2 [0.0, 0.3] | 0.2 [-0.0, 0.4] | 0.1 [-0.0, 0.3] | no |
| stream_goal_frozen | stream_goal_nofilter | ADE 4.8 s | 0.006 [0.004, 0.007] | 0.003 [0.001, 0.004] | 0.003 [0.001, 0.004] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | ADE 8 s | 0.006 [0.004, 0.009] | 0.003 [0.001, 0.005] | 0.003 [0.001, 0.005] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | ADE 12 s | 0.008 [0.005, 0.011] | 0.002 [-0.001, 0.005] | 0.003 [0.000, 0.006] | no |
| stream_goal_frozen | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.3 [0.2, 0.5] | 0.3 [0.1, 0.6] | 0.3 [0.1, 0.5] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.7 [0.4, 1.0] | 0.6 [0.4, 1.0] | 0.6 [0.4, 1.0] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | goal reached | 0.5 [-0.7, 1.8] | -0.3 [-1.7, 1.3] | -0.4 [-1.6, 0.9] | no |
| stream_goal_frozen | stream_goal_nofilter | freezing | -0.2 [-0.4, -0.0] | 0.2 [0.1, 0.4] | 0.1 [-0.1, 0.2] | no |
| stream_goal_norft_nofilter | stream_goal_nofilter | ADE 4.8 s | 0.010 [0.008, 0.013] | 0.008 [0.006, 0.010] | 0.009 [0.006, 0.011] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | ADE 8 s | 0.015 [0.012, 0.019] | 0.011 [0.008, 0.014] | 0.013 [0.010, 0.017] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | ADE 12 s | 0.025 [0.020, 0.031] | 0.012 [0.008, 0.016] | 0.017 [0.012, 0.022] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.2 [0.1, 0.2] | 0.0 [-0.1, 0.1] | 0.1 [0.0, 0.1] | no |
| stream_goal_norft_nofilter | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.5 [0.3, 0.6] | 0.2 [0.1, 0.3] | 0.2 [0.1, 0.3] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | goal reached | -1.0 [-2.2, 0.2] | -4.8 [-6.3, -3.5] | -5.1 [-6.8, -3.4] | no |
| stream_goal_norft_nofilter | stream_goal_nofilter | freezing | 0.3 [0.1, 0.6] | 0.7 [0.5, 1.0] | 0.6 [0.4, 0.8] | yes (+) |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.039 [0.035, 0.043] | 0.055 [0.052, 0.058] | 0.007 [0.006, 0.012] | 33.8 [28.6, 39.7] | 0.036 [0.033, 0.040] |
| STREAM † without SSL init (end-to-end encoder) | 0.043 [0.039, 0.047] | 0.051 [0.048, 0.053] | 0.007 [0.006, 0.011] | 34.1 [29.0, 39.6] | 0.055 [0.050, 0.060] |
| STREAM † without node motion features (edge-only SSL encoder) | 0.044 [0.040, 0.049] | 0.050 [0.047, 0.053] | 0.008 [0.006, 0.012] | 33.2 [28.1, 38.7] | 0.045 [0.041, 0.049] |
| STREAM † with a deterministic decoder (no CVAE) | 0.032 [0.028, 0.036] | 0.060 [0.057, 0.063] | 0.010 [0.008, 0.014] | 35.3 [29.5, 41.2] | 0.000 [0.000, 0.000] |
| STREAM † with the SSL encoder frozen | 0.042 [0.038, 0.047] | 0.052 [0.048, 0.055] | 0.010 [0.008, 0.014] | 33.4 [28.0, 38.9] | 0.048 [0.044, 0.052] |
| STREAM † without RFT (no filter) | 0.030 [0.026, 0.034] | 0.062 [0.059, 0.065] | 0.006 [0.006, 0.011] | 39.5 [35.0, 44.2] | 0.210 [0.188, 0.232] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nossl | stream_goal_nofilter | mean_speed | 0.004 [0.003, 0.004] | 0.011 [0.010, 0.012] | -0.002 [-0.003, -0.002] | no |
| stream_goal_nossl | stream_goal_nofilter | w1_speed | -0.004 [-0.004, -0.003] | -0.008 [-0.009, -0.007] | -0.001 [-0.002, -0.001] | yes (-) |
| stream_goal_nossl | stream_goal_nofilter | w1_nn | 0.001 [-0.001, 0.002] | -0.000 [-0.002, 0.001] | -0.001 [-0.002, 0.002] | no |
| stream_goal_nossl | stream_goal_nofilter | stall_pct | 1.4 [-0.7, 3.8] | 0.3 [-2.1, 2.6] | -1.0 [-4.1, 1.9] | no |
| stream_goal_nossl | stream_goal_nofilter | diversity_8s | 0.005 [0.002, 0.007] | 0.010 [0.007, 0.014] | 0.043 [0.038, 0.048] | yes (+) |
| stream_goal_nonf | stream_goal_nofilter | mean_speed | 0.012 [0.011, 0.012] | 0.006 [0.005, 0.006] | -0.002 [-0.002, -0.001] | no |
| stream_goal_nonf | stream_goal_nofilter | w1_speed | -0.008 [-0.009, -0.007] | -0.006 [-0.006, -0.005] | -0.002 [-0.003, -0.001] | yes (-) |
| stream_goal_nonf | stream_goal_nofilter | w1_nn | 0.000 [-0.001, 0.001] | 0.001 [-0.000, 0.003] | -0.001 [-0.002, 0.001] | no |
| stream_goal_nonf | stream_goal_nofilter | stall_pct | -0.3 [-2.8, 2.5] | -2.0 [-4.7, 0.5] | 0.3 [-2.2, 2.8] | no |
| stream_goal_nonf | stream_goal_nofilter | diversity_8s | 0.011 [0.008, 0.013] | 0.012 [0.008, 0.015] | 0.004 [0.002, 0.007] | yes (+) |
| stream_goal_det | stream_goal_nofilter | mean_speed | -0.001 [-0.002, -0.001] | -0.006 [-0.006, -0.005] | -0.013 [-0.014, -0.013] | yes (-) |
| stream_goal_det | stream_goal_nofilter | w1_speed | 0.001 [0.001, 0.002] | 0.005 [0.005, 0.006] | 0.009 [0.008, 0.009] | yes (+) |
| stream_goal_det | stream_goal_nofilter | w1_nn | 0.003 [0.001, 0.004] | 0.002 [0.001, 0.004] | 0.002 [0.000, 0.004] | yes (+) |
| stream_goal_det | stream_goal_nofilter | stall_pct | 3.4 [0.7, 6.4] | -0.6 [-3.5, 2.2] | 1.5 [-1.4, 4.6] | no |
| stream_goal_det | stream_goal_nofilter | diversity_8s | -0.036 [-0.041, -0.032] | -0.036 [-0.040, -0.032] | -0.036 [-0.040, -0.033] | yes (-) |
| stream_goal_frozen | stream_goal_nofilter | mean_speed | 0.016 [0.015, 0.017] | -0.000 [-0.001, 0.000] | -0.006 [-0.007, -0.005] | no |
| stream_goal_frozen | stream_goal_nofilter | w1_speed | -0.011 [-0.012, -0.011] | -0.000 [-0.001, 0.000] | 0.002 [0.001, 0.002] | no |
| stream_goal_frozen | stream_goal_nofilter | w1_nn | 0.003 [0.000, 0.004] | 0.003 [0.001, 0.004] | 0.002 [0.000, 0.003] | yes (+) |
| stream_goal_frozen | stream_goal_nofilter | stall_pct | 0.7 [-2.0, 3.3] | -0.6 [-3.5, 2.4] | -1.6 [-4.4, 1.2] | no |
| stream_goal_frozen | stream_goal_nofilter | diversity_8s | 0.016 [0.014, 0.018] | 0.010 [0.008, 0.012] | 0.009 [0.006, 0.011] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | mean_speed | -0.002 [-0.003, -0.001] | -0.008 [-0.009, -0.007] | -0.017 [-0.018, -0.016] | yes (-) |
| stream_goal_norft_nofilter | stream_goal_nofilter | w1_speed | 0.002 [0.002, 0.003] | 0.008 [0.007, 0.008] | 0.012 [0.011, 0.013] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | w1_nn | -0.001 [-0.003, 0.001] | -0.001 [-0.004, 0.002] | -0.001 [-0.003, 0.001] | no |
| stream_goal_norft_nofilter | stream_goal_nofilter | stall_pct | 3.7 [0.5, 6.8] | 6.9 [4.4, 9.4] | 6.2 [3.6, 8.7] | yes (+) |
| stream_goal_norft_nofilter | stream_goal_nofilter | diversity_8s | 0.184 [0.165, 0.203] | 0.164 [0.145, 0.184] | 0.172 [0.152, 0.193] | yes (+) |
