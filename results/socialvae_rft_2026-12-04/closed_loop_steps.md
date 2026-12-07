## Closed loop, steps: SocialVAE + closed-loop RFT vs SocialVAE and STREAM

600 steps windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| SocialVAE rolled out (@4) | 0.206 [0.195, 0.219] | 0.339 [0.320, 0.359] | 0.536 [0.506, 0.566] | 0.742 [0.700, 0.785] | 2.4 [2.1, 2.7] | 5.9 [5.4, 6.4] | 47.1 [43.3, 51.3] | 4.2 [3.7, 4.8] |
| SocialVAE + closed-loop RFT (@4) | 0.105 [0.097, 0.114] | 0.138 [0.126, 0.151] | 0.166 [0.149, 0.184] | 0.257 [0.231, 0.286] | 0.2 [0.1, 0.4] | 0.9 [0.6, 1.2] | 50.4 [46.4, 54.6] | 7.2 [6.4, 8.0] |
| SocialVAE + closed-loop RFT (@1) | 0.104 [0.096, 0.113] | 0.138 [0.125, 0.150] | 0.165 [0.148, 0.183] | 0.257 [0.231, 0.286] | 0.1 [0.0, 0.2] | 0.6 [0.4, 0.8] | 50.9 [46.8, 55.2] | 7.3 [6.5, 8.1] |
| STREAM goal-free without soft ORCA | 0.106 [0.098, 0.114] | 0.140 [0.127, 0.153] | 0.169 [0.152, 0.187] | 0.261 [0.235, 0.289] | 0.0 [0.0, 0.1] | 0.2 [0.1, 0.4] | 51.0 [47.1, 54.9] | 6.9 [6.1, 7.7] |
| STREAM-goal † without soft ORCA | 0.097 [0.090, 0.104] | 0.123 [0.113, 0.134] | 0.143 [0.130, 0.158] | 0.212 [0.190, 0.234] | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 73.7 [70.5, 77.1] | 6.3 [5.6, 7.1] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| socialvae_rft | socialvae | ADE 4.8 s | -0.101 [-0.107, -0.095] | -0.101 [-0.107, -0.095] | -0.101 [-0.107, -0.095] | yes (-) |
| socialvae_rft | socialvae | ADE 8 s | -0.201 [-0.213, -0.191] | -0.201 [-0.212, -0.190] | -0.201 [-0.212, -0.190] | yes (-) |
| socialvae_rft | socialvae | ADE 12 s | -0.370 [-0.390, -0.352] | -0.370 [-0.389, -0.351] | -0.370 [-0.389, -0.351] | yes (-) |
| socialvae_rft | socialvae | contact < 0.2 m @ 8 s | -2.2 [-2.5, -1.9] | -2.2 [-2.5, -1.9] | -2.2 [-2.5, -1.9] | yes (-) |
| socialvae_rft | socialvae | contact < 0.4 m @ 8 s | -5.1 [-5.6, -4.6] | -5.0 [-5.5, -4.5] | -5.0 [-5.6, -4.5] | yes (-) |
| socialvae_rft | socialvae | goal reached | 3.2 [1.6, 4.9] | 3.4 [1.8, 5.0] | 3.2 [1.5, 5.0] | yes (+) |
| socialvae_rft | socialvae | freezing | 3.0 [2.6, 3.5] | 3.0 [2.5, 3.4] | 2.9 [2.5, 3.3] | yes (+) |
| socialvae_rft_x1 | socialvae | ADE 4.8 s | -0.102 [-0.108, -0.096] | -0.102 [-0.108, -0.096] | -0.102 [-0.108, -0.096] | yes (-) |
| socialvae_rft_x1 | socialvae | ADE 8 s | -0.202 [-0.213, -0.191] | -0.202 [-0.213, -0.191] | -0.202 [-0.213, -0.191] | yes (-) |
| socialvae_rft_x1 | socialvae | ADE 12 s | -0.371 [-0.390, -0.352] | -0.371 [-0.390, -0.351] | -0.371 [-0.390, -0.351] | yes (-) |
| socialvae_rft_x1 | socialvae | contact < 0.2 m @ 8 s | -2.3 [-2.6, -2.0] | -2.3 [-2.6, -2.0] | -2.3 [-2.6, -2.0] | yes (-) |
| socialvae_rft_x1 | socialvae | contact < 0.4 m @ 8 s | -5.3 [-5.9, -4.8] | -5.3 [-5.8, -4.8] | -5.3 [-5.8, -4.8] | yes (-) |
| socialvae_rft_x1 | socialvae | goal reached | 4.2 [2.3, 6.1] | 3.5 [1.7, 5.4] | 3.6 [1.8, 5.4] | yes (+) |
| socialvae_rft_x1 | socialvae | freezing | 3.1 [2.7, 3.6] | 3.1 [2.6, 3.5] | 3.1 [2.7, 3.5] | yes (+) |
| socialvae_rft_x1 | socialvae_rft | ADE 4.8 s | -0.001 [-0.002, -0.000] | -0.001 [-0.002, -0.000] | -0.001 [-0.002, -0.000] | yes (-) |
| socialvae_rft_x1 | socialvae_rft | ADE 8 s | -0.000 [-0.002, 0.001] | -0.000 [-0.002, 0.001] | -0.000 [-0.002, 0.001] | no |
| socialvae_rft_x1 | socialvae_rft | ADE 12 s | -0.000 [-0.003, 0.003] | -0.001 [-0.004, 0.002] | -0.001 [-0.004, 0.002] | no |
| socialvae_rft_x1 | socialvae_rft | contact < 0.2 m @ 8 s | -0.1 [-0.3, 0.0] | -0.1 [-0.3, 0.0] | -0.1 [-0.2, 0.1] | no |
| socialvae_rft_x1 | socialvae_rft | contact < 0.4 m @ 8 s | -0.3 [-0.5, -0.0] | -0.3 [-0.5, -0.1] | -0.3 [-0.5, -0.1] | yes (-) |
| socialvae_rft_x1 | socialvae_rft | goal reached | 1.0 [0.0, 1.9] | 0.2 [-0.9, 1.2] | 0.4 [-0.5, 1.3] | no |
| socialvae_rft_x1 | socialvae_rft | freezing | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | 0.2 [0.1, 0.3] | yes (+) |
| socialvae_rft | stream_nogoal_nofilter | ADE 4.8 s | 0.001 [-0.001, 0.003] | -0.000 [-0.003, 0.002] | -0.001 [-0.003, 0.001] | no |
| socialvae_rft | stream_nogoal_nofilter | ADE 8 s | 0.000 [-0.004, 0.004] | -0.002 [-0.006, 0.002] | -0.003 [-0.007, 0.002] | no |
| socialvae_rft | stream_nogoal_nofilter | ADE 12 s | 0.000 [-0.006, 0.007] | -0.006 [-0.012, 0.001] | -0.003 [-0.010, 0.004] | no |
| socialvae_rft | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | 0.2 [0.0, 0.3] | 0.2 [0.1, 0.4] | 0.2 [0.0, 0.3] | yes (+) |
| socialvae_rft | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 0.6 [0.3, 0.9] | 0.7 [0.4, 1.0] | 0.6 [0.3, 0.9] | yes (+) |
| socialvae_rft | stream_nogoal_nofilter | goal reached | -0.2 [-1.7, 1.4] | -0.9 [-2.5, 0.7] | -0.7 [-2.3, 0.9] | no |
| socialvae_rft | stream_nogoal_nofilter | freezing | 0.1 [-0.1, 0.3] | 0.6 [0.4, 0.8] | 0.3 [0.1, 0.5] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | ADE 4.8 s | -0.000 [-0.002, 0.002] | -0.001 [-0.003, 0.001] | -0.002 [-0.005, 0.000] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | ADE 8 s | -0.000 [-0.004, 0.004] | -0.002 [-0.007, 0.002] | -0.003 [-0.008, 0.002] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | ADE 12 s | -0.000 [-0.007, 0.007] | -0.007 [-0.014, 0.002] | -0.004 [-0.011, 0.003] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | 0.1 [-0.0, 0.2] | 0.1 [0.0, 0.2] | 0.1 [-0.0, 0.2] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 0.3 [0.1, 0.6] | 0.4 [0.2, 0.6] | 0.3 [0.1, 0.6] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | goal reached | 0.8 [-0.9, 2.5] | -0.7 [-2.5, 1.1] | -0.3 [-1.9, 1.5] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | freezing | 0.2 [-0.0, 0.4] | 0.7 [0.5, 0.9] | 0.5 [0.3, 0.7] | no |
| socialvae_rft | stream_goal_nofilter | ADE 4.8 s | 0.009 [0.006, 0.012] | 0.008 [0.005, 0.012] | 0.009 [0.006, 0.012] | yes (+) |
| socialvae_rft | stream_goal_nofilter | ADE 8 s | 0.016 [0.011, 0.021] | 0.015 [0.010, 0.020] | 0.015 [0.010, 0.020] | yes (+) |
| socialvae_rft | stream_goal_nofilter | ADE 12 s | 0.024 [0.015, 0.033] | 0.022 [0.013, 0.031] | 0.023 [0.014, 0.032] | yes (+) |
| socialvae_rft | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.2 [0.0, 0.3] | 0.2 [-0.0, 0.3] | 0.2 [0.0, 0.3] | no |
| socialvae_rft | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.5 [0.2, 0.8] | 0.6 [0.3, 0.9] | 0.6 [0.3, 0.9] | yes (+) |
| socialvae_rft | stream_goal_nofilter | goal reached | -23.0 [-26.2, -19.9] | -23.5 [-26.5, -20.5] | -23.5 [-26.6, -20.3] | yes (-) |
| socialvae_rft | stream_goal_nofilter | freezing | 0.9 [0.7, 1.2] | 0.9 [0.7, 1.2] | 0.7 [0.5, 1.0] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | ADE 4.8 s | 0.008 [0.005, 0.011] | 0.007 [0.004, 0.011] | 0.008 [0.005, 0.011] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | ADE 8 s | 0.015 [0.010, 0.021] | 0.014 [0.009, 0.020] | 0.014 [0.009, 0.020] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | ADE 12 s | 0.024 [0.015, 0.033] | 0.021 [0.012, 0.030] | 0.022 [0.013, 0.031] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.1 [-0.1, 0.2] | 0.0 [-0.1, 0.2] | 0.1 [-0.1, 0.2] | no |
| socialvae_rft_x1 | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.3 [0.0, 0.5] | 0.3 [0.1, 0.6] | 0.3 [0.0, 0.6] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | goal reached | -22.0 [-25.3, -18.8] | -23.3 [-26.5, -20.2] | -23.0 [-26.2, -19.8] | yes (-) |
| socialvae_rft_x1 | stream_goal_nofilter | freezing | 1.0 [0.7, 1.3] | 1.0 [0.8, 1.3] | 0.9 [0.6, 1.2] | yes (+) |
| stream_nogoal_nofilter | socialvae | ADE 4.8 s | -0.102 [-0.108, -0.096] | -0.101 [-0.107, -0.095] | -0.100 [-0.106, -0.094] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 8 s | -0.202 [-0.214, -0.190] | -0.199 [-0.210, -0.188] | -0.198 [-0.210, -0.187] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 12 s | -0.371 [-0.391, -0.351] | -0.364 [-0.383, -0.345] | -0.366 [-0.386, -0.347] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.2 m @ 8 s | -2.4 [-2.7, -2.1] | -2.4 [-2.7, -2.1] | -2.4 [-2.7, -2.1] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.4 m @ 8 s | -5.6 [-6.2, -5.1] | -5.7 [-6.2, -5.1] | -5.6 [-6.1, -5.1] | yes (-) |
| stream_nogoal_nofilter | socialvae | goal reached | 3.4 [1.6, 5.2] | 4.2 [2.4, 6.2] | 3.8 [1.9, 5.8] | yes (+) |
| stream_nogoal_nofilter | socialvae | freezing | 3.0 [2.5, 3.4] | 2.3 [2.0, 2.7] | 2.6 [2.2, 3.0] | yes (+) |
| stream_goal_nofilter | socialvae | ADE 4.8 s | -0.110 [-0.117, -0.104] | -0.109 [-0.116, -0.103] | -0.110 [-0.117, -0.103] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 8 s | -0.217 [-0.230, -0.205] | -0.216 [-0.229, -0.203] | -0.216 [-0.229, -0.203] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 12 s | -0.394 [-0.417, -0.373] | -0.391 [-0.414, -0.370] | -0.392 [-0.414, -0.371] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.2 m @ 8 s | -2.4 [-2.7, -2.1] | -2.3 [-2.6, -2.0] | -2.4 [-2.7, -2.1] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.4 m @ 8 s | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | yes (-) |
| stream_goal_nofilter | socialvae | goal reached | 26.2 [22.9, 29.4] | 26.8 [23.7, 29.9] | 26.6 [23.2, 30.1] | yes (+) |
| stream_goal_nofilter | socialvae | freezing | 2.1 [1.7, 2.5] | 2.0 [1.6, 2.4] | 2.2 [1.8, 2.6] | yes (+) |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| Real (replay) | 0.092 [0.087, 0.097] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 27.4 [23.1, 32.1] | - |
| SocialVAE rolled out (@4) | 0.045 [0.041, 0.050] | 0.047 [0.044, 0.050] | 0.013 [0.009, 0.018] | 37.7 [33.3, 42.2] | 0.378 [0.355, 0.401] |
| SocialVAE + closed-loop RFT (@4) | 0.030 [0.026, 0.035] | 0.062 [0.058, 0.065] | 0.010 [0.008, 0.015] | 41.2 [36.1, 46.3] | 0.075 [0.067, 0.083] |
| SocialVAE + closed-loop RFT (@1) | 0.031 [0.027, 0.036] | 0.061 [0.057, 0.064] | 0.011 [0.008, 0.016] | 42.0 [37.1, 47.2] | 0.042 [0.037, 0.047] |
| STREAM goal-free without soft ORCA | 0.036 [0.032, 0.041] | 0.056 [0.052, 0.059] | 0.008 [0.007, 0.013] | 38.2 [32.9, 43.4] | 0.069 [0.062, 0.076] |
| STREAM-goal † without soft ORCA | 0.039 [0.035, 0.043] | 0.055 [0.052, 0.058] | 0.007 [0.006, 0.012] | 33.8 [28.6, 39.7] | 0.036 [0.033, 0.040] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| socialvae_rft | socialvae | mean_speed | -0.015 [-0.016, -0.015] | -0.015 [-0.016, -0.014] | -0.015 [-0.016, -0.014] | yes (-) |
| socialvae_rft | socialvae | w1_speed | 0.015 [0.015, 0.016] | 0.015 [0.014, 0.016] | 0.015 [0.014, 0.016] | yes (+) |
| socialvae_rft | socialvae | w1_nn | -0.003 [-0.004, 0.001] | -0.002 [-0.004, 0.000] | -0.002 [-0.004, 0.000] | no |
| socialvae_rft | socialvae | stall_pct | 4.6 [3.0, 6.3] | 2.5 [1.1, 3.9] | 3.5 [1.9, 5.1] | yes (+) |
| socialvae_rft | socialvae | diversity_8s | -0.303 [-0.320, -0.286] | -0.304 [-0.321, -0.288] | -0.303 [-0.320, -0.287] | yes (-) |
| socialvae_rft_x1 | socialvae | mean_speed | -0.014 [-0.015, -0.013] | -0.014 [-0.015, -0.013] | -0.014 [-0.015, -0.013] | yes (-) |
| socialvae_rft_x1 | socialvae | w1_speed | 0.014 [0.013, 0.015] | 0.014 [0.013, 0.015] | 0.014 [0.013, 0.015] | yes (+) |
| socialvae_rft_x1 | socialvae | w1_nn | -0.002 [-0.004, 0.001] | -0.002 [-0.004, 0.001] | -0.002 [-0.004, 0.001] | no |
| socialvae_rft_x1 | socialvae | stall_pct | 5.3 [3.6, 7.1] | 3.7 [2.0, 5.5] | 3.9 [2.4, 5.5] | yes (+) |
| socialvae_rft_x1 | socialvae | diversity_8s | -0.335 [-0.356, -0.317] | -0.336 [-0.356, -0.317] | -0.336 [-0.356, -0.317] | yes (-) |
| socialvae_rft_x1 | socialvae_rft | mean_speed | 0.001 [0.001, 0.002] | 0.001 [0.000, 0.002] | 0.001 [0.000, 0.001] | yes (+) |
| socialvae_rft_x1 | socialvae_rft | w1_speed | -0.001 [-0.002, -0.001] | -0.001 [-0.002, -0.000] | -0.001 [-0.001, -0.000] | yes (-) |
| socialvae_rft_x1 | socialvae_rft | w1_nn | 0.000 [-0.001, 0.001] | 0.000 [-0.001, 0.001] | 0.000 [-0.001, 0.001] | no |
| socialvae_rft_x1 | socialvae_rft | stall_pct | 0.7 [-2.0, 3.5] | 1.2 [-1.3, 3.8] | 0.4 [-2.3, 3.0] | no |
| socialvae_rft_x1 | socialvae_rft | diversity_8s | -0.033 [-0.037, -0.028] | -0.032 [-0.036, -0.028] | -0.033 [-0.038, -0.029] | yes (-) |
| socialvae_rft | stream_nogoal_nofilter | mean_speed | -0.006 [-0.008, -0.005] | -0.007 [-0.008, -0.006] | -0.005 [-0.006, -0.003] | yes (-) |
| socialvae_rft | stream_nogoal_nofilter | w1_speed | 0.006 [0.005, 0.008] | 0.007 [0.006, 0.008] | 0.005 [0.003, 0.006] | yes (+) |
| socialvae_rft | stream_nogoal_nofilter | w1_nn | 0.004 [0.000, 0.005] | 0.002 [-0.001, 0.004] | 0.002 [-0.002, 0.004] | no |
| socialvae_rft | stream_nogoal_nofilter | stall_pct | -0.8 [-4.2, 2.7] | 4.3 [0.9, 7.8] | 5.5 [1.8, 9.3] | no |
| socialvae_rft | stream_nogoal_nofilter | diversity_8s | 0.003 [-0.003, 0.007] | 0.007 [0.002, 0.013] | 0.007 [0.002, 0.012] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | mean_speed | -0.005 [-0.006, -0.003] | -0.006 [-0.008, -0.004] | -0.004 [-0.005, -0.002] | yes (-) |
| socialvae_rft_x1 | stream_nogoal_nofilter | w1_speed | 0.005 [0.003, 0.006] | 0.006 [0.004, 0.008] | 0.004 [0.002, 0.005] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | w1_nn | 0.004 [0.000, 0.006] | 0.002 [-0.001, 0.004] | 0.002 [-0.001, 0.004] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | stall_pct | -0.1 [-3.6, 3.6] | 5.5 [1.4, 9.6] | 5.9 [1.6, 10.2] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | diversity_8s | -0.030 [-0.036, -0.024] | -0.025 [-0.030, -0.019] | -0.026 [-0.032, -0.021] | yes (-) |
| socialvae_rft | stream_goal_nofilter | mean_speed | -0.004 [-0.006, -0.002] | -0.006 [-0.008, -0.005] | -0.015 [-0.017, -0.014] | yes (-) |
| socialvae_rft | stream_goal_nofilter | w1_speed | 0.004 [0.002, 0.006] | 0.006 [0.004, 0.008] | 0.011 [0.009, 0.012] | yes (+) |
| socialvae_rft | stream_goal_nofilter | w1_nn | 0.004 [-0.001, 0.006] | 0.003 [-0.001, 0.006] | 0.003 [-0.001, 0.006] | no |
| socialvae_rft | stream_goal_nofilter | stall_pct | 8.8 [4.3, 13.3] | 6.3 [2.2, 10.4] | 7.1 [2.9, 11.2] | yes (+) |
| socialvae_rft | stream_goal_nofilter | diversity_8s | 0.038 [0.032, 0.045] | 0.038 [0.031, 0.045] | 0.039 [0.032, 0.045] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | mean_speed | -0.003 [-0.004, -0.001] | -0.005 [-0.007, -0.004] | -0.014 [-0.016, -0.013] | yes (-) |
| socialvae_rft_x1 | stream_goal_nofilter | w1_speed | 0.003 [0.001, 0.004] | 0.005 [0.003, 0.007] | 0.010 [0.008, 0.012] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | w1_nn | 0.004 [-0.000, 0.007] | 0.003 [-0.001, 0.007] | 0.003 [-0.000, 0.006] | no |
| socialvae_rft_x1 | stream_goal_nofilter | stall_pct | 9.4 [5.2, 13.8] | 7.5 [3.5, 11.6] | 7.5 [3.3, 11.5] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | diversity_8s | 0.006 [0.001, 0.010] | 0.006 [0.001, 0.010] | 0.005 [0.001, 0.010] | yes (+) |
| stream_nogoal_nofilter | socialvae | mean_speed | -0.009 [-0.011, -0.008] | -0.008 [-0.009, -0.007] | -0.010 [-0.012, -0.009] | yes (-) |
| stream_nogoal_nofilter | socialvae | w1_speed | 0.009 [0.008, 0.011] | 0.008 [0.007, 0.009] | 0.010 [0.009, 0.012] | yes (+) |
| stream_nogoal_nofilter | socialvae | w1_nn | -0.006 [-0.008, -0.000] | -0.004 [-0.007, 0.000] | -0.004 [-0.007, 0.001] | no |
| stream_nogoal_nofilter | socialvae | stall_pct | 5.4 [2.3, 8.4] | -1.7 [-5.0, 1.6] | -2.0 [-5.6, 1.4] | no |
| stream_nogoal_nofilter | socialvae | diversity_8s | -0.305 [-0.323, -0.289] | -0.311 [-0.330, -0.293] | -0.310 [-0.328, -0.292] | yes (-) |
| stream_goal_nofilter | socialvae | mean_speed | -0.011 [-0.013, -0.010] | -0.009 [-0.010, -0.007] | 0.000 [-0.001, 0.002] | no |
| stream_goal_nofilter | socialvae | w1_speed | 0.011 [0.010, 0.013] | 0.009 [0.007, 0.011] | 0.004 [0.003, 0.006] | yes (+) |
| stream_goal_nofilter | socialvae | w1_nn | -0.006 [-0.009, 0.000] | -0.005 [-0.009, 0.001] | -0.005 [-0.008, 0.000] | no |
| stream_goal_nofilter | socialvae | stall_pct | -4.1 [-7.9, -0.2] | -3.8 [-7.4, 0.1] | -3.6 [-7.4, 0.2] | no |
| stream_goal_nofilter | socialvae | diversity_8s | -0.341 [-0.362, -0.321] | -0.342 [-0.364, -0.321] | -0.342 [-0.364, -0.320] | yes (-) |
