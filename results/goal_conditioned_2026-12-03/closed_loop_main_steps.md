## Closed loop, steps: STREAM † (no filter) vs baselines incl. straight-to-goal †

600 steps windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.1 [0.0, 0.2] | 0.4 [0.2, 0.6] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| Constant velocity | 0.253 [0.241, 0.264] | 0.385 [0.367, 0.405] | 0.540 [0.511, 0.571] | 0.760 [0.722, 0.801] | 2.9 [2.3, 3.6] | 6.2 [5.4, 7.1] | 49.0 [45.2, 52.8] | 3.1 [2.6, 3.5] |
| SFM, CV goal | 0.261 [0.250, 0.273] | 0.365 [0.347, 0.384] | 0.465 [0.438, 0.492] | 0.651 [0.614, 0.690] | 0.1 [0.0, 0.2] | 0.9 [0.6, 1.4] | 49.4 [45.5, 53.4] | 5.3 [4.7, 6.0] |
| ORCA, CV goal | 0.217 [0.205, 0.228] | 0.309 [0.292, 0.328] | 0.399 [0.373, 0.427] | 0.578 [0.542, 0.617] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 48.3 [44.4, 52.4] | 6.1 [5.4, 6.9] |
| SocialVAE rolled out (@4) | 0.206 [0.195, 0.219] | 0.339 [0.320, 0.359] | 0.536 [0.506, 0.566] | 0.742 [0.700, 0.785] | 2.4 [2.1, 2.7] | 5.9 [5.4, 6.4] | 47.1 [43.3, 51.3] | 4.2 [3.7, 4.8] |
| SFM † | 0.219 [0.209, 0.231] | 0.290 [0.275, 0.306] | 0.349 [0.330, 0.371] | 0.468 [0.443, 0.497] | 0.0 [0.0, 0.1] | 1.0 [0.6, 1.4] | 86.3 [83.8, 88.7] | 2.4 [2.0, 2.9] |
| ORCA † | 0.177 [0.166, 0.190] | 0.236 [0.221, 0.254] | 0.289 [0.270, 0.312] | 0.395 [0.368, 0.426] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 88.1 [85.6, 90.5] | 2.3 [1.8, 2.7] |
| Straight to goal † (observed speed) | 0.184 [0.172, 0.197] | 0.243 [0.227, 0.261] | 0.294 [0.274, 0.318] | 0.401 [0.374, 0.432] | 2.0 [1.5, 2.6] | 4.5 [3.7, 5.3] | 88.3 [85.8, 90.7] | 2.2 [1.8, 2.7] |
| STREAM goal-free without soft ORCA | 0.106 [0.098, 0.114] | 0.140 [0.127, 0.153] | 0.169 [0.152, 0.187] | 0.261 [0.235, 0.289] | 0.0 [0.0, 0.1] | 0.2 [0.1, 0.4] | 51.0 [47.1, 54.9] | 6.9 [6.1, 7.7] |
| STREAM-goal † without soft ORCA | 0.097 [0.090, 0.104] | 0.123 [0.113, 0.134] | 0.143 [0.130, 0.158] | 0.212 [0.190, 0.234] | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 73.7 [70.5, 77.1] | 6.3 [5.6, 7.1] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter | cv | ADE 4.8 s | -0.157 [-0.165, -0.150] | -0.156 [-0.163, -0.148] | -0.156 [-0.164, -0.149] | yes (-) |
| stream_goal_nofilter | cv | ADE 8 s | -0.263 [-0.277, -0.250] | -0.262 [-0.275, -0.249] | -0.262 [-0.276, -0.249] | yes (-) |
| stream_goal_nofilter | cv | ADE 12 s | -0.399 [-0.420, -0.377] | -0.396 [-0.418, -0.375] | -0.397 [-0.418, -0.376] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.2 m @ 8 s | -2.9 [-3.5, -2.2] | -2.8 [-3.4, -2.2] | -2.9 [-3.5, -2.2] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.4 m @ 8 s | -5.9 [-6.8, -5.1] | -6.0 [-6.8, -5.1] | -5.9 [-6.8, -5.1] | yes (-) |
| stream_goal_nofilter | cv | goal reached | 24.3 [21.2, 27.6] | 24.9 [21.8, 28.1] | 24.7 [21.5, 28.1] | yes (+) |
| stream_goal_nofilter | cv | freezing | 3.3 [2.8, 3.8] | 3.2 [2.7, 3.7] | 3.3 [2.8, 3.9] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | ADE 4.8 s | -0.165 [-0.174, -0.157] | -0.164 [-0.173, -0.156] | -0.165 [-0.173, -0.156] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | ADE 8 s | -0.243 [-0.255, -0.231] | -0.241 [-0.254, -0.229] | -0.242 [-0.254, -0.229] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | ADE 12 s | -0.323 [-0.342, -0.305] | -0.320 [-0.339, -0.301] | -0.321 [-0.340, -0.302] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | contact < 0.2 m @ 8 s | -0.1 [-0.2, 0.1] | -0.0 [-0.2, 0.1] | -0.1 [-0.2, 0.1] | no |
| stream_goal_nofilter | sfm_cvgoal | contact < 0.4 m @ 8 s | -0.6 [-1.1, -0.3] | -0.7 [-1.1, -0.3] | -0.6 [-1.1, -0.3] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | goal reached | 23.9 [20.8, 27.1] | 24.6 [21.6, 27.6] | 24.4 [21.2, 27.6] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | freezing | 1.0 [0.6, 1.4] | 0.9 [0.5, 1.3] | 1.1 [0.7, 1.5] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | ADE 4.8 s | -0.121 [-0.127, -0.114] | -0.120 [-0.126, -0.113] | -0.120 [-0.127, -0.113] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | ADE 8 s | -0.187 [-0.199, -0.176] | -0.186 [-0.198, -0.174] | -0.186 [-0.198, -0.174] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | ADE 12 s | -0.258 [-0.277, -0.240] | -0.255 [-0.274, -0.237] | -0.256 [-0.274, -0.238] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | no |
| stream_goal_nofilter | orca_cvgoal | contact < 0.4 m @ 8 s | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | goal reached | 25.0 [22.0, 28.2] | 25.7 [22.8, 28.7] | 25.5 [22.3, 28.8] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | freezing | 0.2 [-0.2, 0.7] | 0.1 [-0.3, 0.6] | 0.3 [-0.1, 0.7] | no |
| stream_goal_nofilter | socialvae | ADE 4.8 s | -0.110 [-0.117, -0.104] | -0.109 [-0.116, -0.103] | -0.110 [-0.117, -0.103] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 8 s | -0.217 [-0.230, -0.205] | -0.216 [-0.229, -0.203] | -0.216 [-0.229, -0.203] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 12 s | -0.394 [-0.417, -0.373] | -0.391 [-0.414, -0.370] | -0.392 [-0.414, -0.371] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.2 m @ 8 s | -2.4 [-2.7, -2.1] | -2.3 [-2.6, -2.0] | -2.4 [-2.7, -2.1] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.4 m @ 8 s | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | yes (-) |
| stream_goal_nofilter | socialvae | goal reached | 26.2 [22.9, 29.4] | 26.8 [23.7, 29.9] | 26.6 [23.2, 30.1] | yes (+) |
| stream_goal_nofilter | socialvae | freezing | 2.1 [1.7, 2.5] | 2.0 [1.6, 2.4] | 2.2 [1.8, 2.6] | yes (+) |
| stream_goal_nofilter | sfm | ADE 4.8 s | -0.123 [-0.132, -0.116] | -0.122 [-0.131, -0.115] | -0.123 [-0.131, -0.115] | yes (-) |
| stream_goal_nofilter | sfm | ADE 8 s | -0.168 [-0.179, -0.158] | -0.166 [-0.178, -0.156] | -0.166 [-0.179, -0.156] | yes (-) |
| stream_goal_nofilter | sfm | ADE 12 s | -0.208 [-0.222, -0.195] | -0.205 [-0.219, -0.192] | -0.206 [-0.220, -0.193] | yes (-) |
| stream_goal_nofilter | sfm | contact < 0.2 m @ 8 s | 0.0 [-0.1, 0.1] | 0.1 [-0.0, 0.2] | 0.0 [-0.1, 0.1] | no |
| stream_goal_nofilter | sfm | contact < 0.4 m @ 8 s | -0.7 [-1.1, -0.3] | -0.7 [-1.1, -0.4] | -0.7 [-1.1, -0.4] | yes (-) |
| stream_goal_nofilter | sfm | goal reached | -12.9 [-15.7, -10.1] | -12.3 [-14.9, -9.6] | -12.5 [-15.1, -9.9] | yes (-) |
| stream_goal_nofilter | sfm | freezing | 3.9 [3.4, 4.5] | 3.8 [3.3, 4.4] | 4.0 [3.4, 4.5] | yes (+) |
| stream_goal_nofilter | orca | ADE 4.8 s | -0.081 [-0.089, -0.074] | -0.080 [-0.088, -0.073] | -0.080 [-0.088, -0.073] | yes (-) |
| stream_goal_nofilter | orca | ADE 8 s | -0.114 [-0.125, -0.104] | -0.113 [-0.124, -0.103] | -0.113 [-0.125, -0.102] | yes (-) |
| stream_goal_nofilter | orca | ADE 12 s | -0.148 [-0.162, -0.135] | -0.145 [-0.160, -0.132] | -0.146 [-0.160, -0.132] | yes (-) |
| stream_goal_nofilter | orca | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | no |
| stream_goal_nofilter | orca | contact < 0.4 m @ 8 s | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | 0.3 [0.1, 0.5] | yes (+) |
| stream_goal_nofilter | orca | goal reached | -14.8 [-17.6, -11.9] | -14.1 [-16.8, -11.3] | -14.3 [-17.0, -11.6] | yes (-) |
| stream_goal_nofilter | orca | freezing | 4.1 [3.5, 4.7] | 4.0 [3.5, 4.5] | 4.1 [3.6, 4.7] | yes (+) |
| stream_goal_nofilter | goal_straight | ADE 4.8 s | -0.088 [-0.096, -0.080] | -0.087 [-0.095, -0.079] | -0.087 [-0.096, -0.079] | yes (-) |
| stream_goal_nofilter | goal_straight | ADE 8 s | -0.121 [-0.132, -0.110] | -0.119 [-0.131, -0.109] | -0.119 [-0.132, -0.109] | yes (-) |
| stream_goal_nofilter | goal_straight | ADE 12 s | -0.153 [-0.168, -0.139] | -0.150 [-0.165, -0.136] | -0.151 [-0.166, -0.136] | yes (-) |
| stream_goal_nofilter | goal_straight | contact < 0.2 m @ 8 s | -1.9 [-2.5, -1.4] | -1.9 [-2.4, -1.4] | -1.9 [-2.5, -1.4] | yes (-) |
| stream_goal_nofilter | goal_straight | contact < 0.4 m @ 8 s | -4.2 [-5.0, -3.4] | -4.2 [-5.0, -3.4] | -4.2 [-5.0, -3.4] | yes (-) |
| stream_goal_nofilter | goal_straight | goal reached | -14.9 [-17.7, -12.1] | -14.3 [-17.0, -11.5] | -14.5 [-17.2, -11.8] | yes (-) |
| stream_goal_nofilter | goal_straight | freezing | 4.1 [3.6, 4.7] | 4.0 [3.5, 4.6] | 4.2 [3.7, 4.8] | yes (+) |
| stream_goal_nofilter | stream_nogoal_nofilter | ADE 4.8 s | -0.008 [-0.011, -0.006] | -0.009 [-0.011, -0.006] | -0.010 [-0.013, -0.007] | yes (-) |
| stream_goal_nofilter | stream_nogoal_nofilter | ADE 8 s | -0.016 [-0.021, -0.011] | -0.017 [-0.022, -0.012] | -0.018 [-0.023, -0.013] | yes (-) |
| stream_goal_nofilter | stream_nogoal_nofilter | ADE 12 s | -0.024 [-0.032, -0.016] | -0.027 [-0.036, -0.019] | -0.026 [-0.035, -0.018] | yes (-) |
| stream_goal_nofilter | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | 0.0 [-0.1, 0.1] | 0.1 [-0.0, 0.2] | 0.0 [-0.1, 0.1] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 0.1 [-0.1, 0.2] | 0.1 [-0.1, 0.2] | 0.0 [-0.2, 0.2] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | goal reached | 22.8 [19.8, 25.9] | 22.6 [19.6, 25.6] | 22.8 [19.6, 25.8] | yes (+) |
| stream_goal_nofilter | stream_nogoal_nofilter | freezing | -0.9 [-1.1, -0.6] | -0.3 [-0.6, -0.1] | -0.4 [-0.6, -0.2] | yes (-) |
| stream_nogoal_nofilter | goal_straight | ADE 4.8 s | -0.079 [-0.088, -0.071] | -0.078 [-0.087, -0.070] | -0.077 [-0.086, -0.069] | yes (-) |
| stream_nogoal_nofilter | goal_straight | ADE 8 s | -0.105 [-0.117, -0.093] | -0.102 [-0.115, -0.091] | -0.102 [-0.114, -0.090] | yes (-) |
| stream_nogoal_nofilter | goal_straight | ADE 12 s | -0.129 [-0.145, -0.113] | -0.123 [-0.138, -0.107] | -0.125 [-0.140, -0.109] | yes (-) |
| stream_nogoal_nofilter | goal_straight | contact < 0.2 m @ 8 s | -1.9 [-2.5, -1.4] | -2.0 [-2.5, -1.4] | -1.9 [-2.5, -1.4] | yes (-) |
| stream_nogoal_nofilter | goal_straight | contact < 0.4 m @ 8 s | -4.2 [-5.1, -3.4] | -4.3 [-5.1, -3.5] | -4.2 [-5.0, -3.4] | yes (-) |
| stream_nogoal_nofilter | goal_straight | goal reached | -37.7 [-41.2, -34.2] | -36.9 [-40.6, -33.2] | -37.3 [-40.9, -33.6] | yes (-) |
| stream_nogoal_nofilter | goal_straight | freezing | 5.0 [4.4, 5.6] | 4.4 [3.8, 4.9] | 4.6 [4.1, 5.2] | yes (+) |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| Real (replay) | 0.092 [0.087, 0.097] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 27.4 [23.1, 32.1] | - |
| Constant velocity | 0.097 [0.091, 0.104] | 0.006 [0.003, 0.010] | 0.076 [0.065, 0.088] | 0.0 [0.0, 0.0] | - |
| SFM, CV goal | 0.087 [0.081, 0.093] | 0.007 [0.006, 0.009] | 0.165 [0.154, 0.177] | 4.0 [1.9, 6.4] | - |
| ORCA, CV goal | 0.073 [0.067, 0.079] | 0.022 [0.020, 0.023] | 0.050 [0.041, 0.059] | 2.4 [1.0, 4.0] | - |
| SocialVAE rolled out (@4) | 0.106 [0.100, 0.113] | 0.044 [0.041, 0.047] | 0.043 [0.036, 0.050] | 20.4 [17.9, 23.2] | 1.330 [1.262, 1.399] |
| SFM † | 0.071 [0.066, 0.076] | 0.021 [0.018, 0.024] | 0.147 [0.139, 0.158] | 3.7 [2.0, 5.7] | - |
| ORCA † | 0.054 [0.049, 0.060] | 0.038 [0.034, 0.040] | 0.032 [0.028, 0.040] | 1.3 [0.3, 2.5] | - |
| Straight to goal † (observed speed) | 0.054 [0.049, 0.059] | 0.038 [0.035, 0.041] | 0.041 [0.037, 0.049] | 1.1 [0.2, 2.2] | - |
| STREAM goal-free without soft ORCA | 0.036 [0.032, 0.041] | 0.056 [0.052, 0.059] | 0.008 [0.007, 0.013] | 38.2 [32.9, 43.4] | 0.069 [0.062, 0.076] |
| STREAM-goal † without soft ORCA | 0.039 [0.035, 0.043] | 0.055 [0.052, 0.058] | 0.007 [0.006, 0.012] | 33.8 [28.6, 39.7] | 0.036 [0.033, 0.040] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter | cv | mean_speed | -0.064 [-0.067, -0.060] | -0.061 [-0.065, -0.057] | -0.052 [-0.056, -0.048] | yes (-) |
| stream_goal_nofilter | cv | w1_speed | 0.052 [0.046, 0.057] | 0.050 [0.044, 0.054] | 0.045 [0.039, 0.049] | yes (+) |
| stream_goal_nofilter | cv | w1_nn | -0.070 [-0.080, -0.056] | -0.069 [-0.079, -0.056] | -0.069 [-0.079, -0.056] | yes (-) |
| stream_goal_nofilter | cv | stall_pct | 33.6 [28.2, 39.6] | 33.9 [28.5, 39.8] | 34.1 [28.7, 39.9] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | mean_speed | -0.053 [-0.057, -0.050] | -0.050 [-0.054, -0.047] | -0.042 [-0.045, -0.038] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | w1_speed | 0.051 [0.048, 0.053] | 0.048 [0.045, 0.051] | 0.044 [0.040, 0.046] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | w1_nn | -0.158 [-0.170, -0.144] | -0.158 [-0.169, -0.143] | -0.158 [-0.169, -0.144] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | stall_pct | 29.6 [24.5, 35.1] | 29.9 [25.1, 35.0] | 30.1 [25.3, 35.4] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | mean_speed | -0.039 [-0.042, -0.036] | -0.036 [-0.040, -0.033] | -0.027 [-0.031, -0.024] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | w1_speed | 0.037 [0.033, 0.039] | 0.034 [0.031, 0.037] | 0.029 [0.026, 0.032] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | w1_nn | -0.043 [-0.051, -0.032] | -0.043 [-0.051, -0.031] | -0.042 [-0.051, -0.031] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | stall_pct | 31.2 [25.7, 37.1] | 31.5 [26.1, 37.5] | 31.7 [26.3, 37.7] | yes (+) |
| stream_goal_nofilter | socialvae | mean_speed | -0.072 [-0.076, -0.068] | -0.069 [-0.074, -0.065] | -0.061 [-0.065, -0.057] | yes (-) |
| stream_goal_nofilter | socialvae | w1_speed | 0.014 [0.009, 0.019] | 0.012 [0.007, 0.016] | 0.007 [0.002, 0.012] | yes (+) |
| stream_goal_nofilter | socialvae | w1_nn | -0.036 [-0.041, -0.027] | -0.035 [-0.041, -0.026] | -0.035 [-0.041, -0.026] | yes (-) |
| stream_goal_nofilter | socialvae | stall_pct | 13.2 [8.9, 17.8] | 13.5 [9.5, 18.0] | 13.7 [9.6, 18.1] | yes (+) |
| stream_goal_nofilter | socialvae | diversity_8s | -1.293 [-1.359, -1.227] | -1.294 [-1.360, -1.227] | -1.294 [-1.360, -1.228] | yes (-) |
| stream_goal_nofilter | sfm | mean_speed | -0.037 [-0.040, -0.035] | -0.034 [-0.037, -0.032] | -0.025 [-0.028, -0.023] | yes (-) |
| stream_goal_nofilter | sfm | w1_speed | 0.037 [0.035, 0.040] | 0.035 [0.032, 0.037] | 0.030 [0.028, 0.033] | yes (+) |
| stream_goal_nofilter | sfm | w1_nn | -0.140 [-0.151, -0.129] | -0.140 [-0.150, -0.129] | -0.139 [-0.151, -0.129] | yes (-) |
| stream_goal_nofilter | sfm | stall_pct | 29.9 [24.5, 35.6] | 30.2 [24.8, 35.8] | 30.4 [25.0, 35.9] | yes (+) |
| stream_goal_nofilter | orca | mean_speed | -0.020 [-0.023, -0.018] | -0.018 [-0.020, -0.015] | -0.009 [-0.011, -0.006] | yes (-) |
| stream_goal_nofilter | orca | w1_speed | 0.021 [0.018, 0.023] | 0.018 [0.016, 0.021] | 0.013 [0.011, 0.016] | yes (+) |
| stream_goal_nofilter | orca | w1_nn | -0.026 [-0.031, -0.020] | -0.025 [-0.031, -0.019] | -0.025 [-0.031, -0.019] | yes (-) |
| stream_goal_nofilter | orca | stall_pct | 32.2 [27.0, 38.1] | 32.6 [27.3, 38.3] | 32.8 [27.6, 38.4] | yes (+) |
| stream_goal_nofilter | goal_straight | mean_speed | -0.020 [-0.023, -0.018] | -0.017 [-0.020, -0.015] | -0.008 [-0.011, -0.006] | yes (-) |
| stream_goal_nofilter | goal_straight | w1_speed | 0.020 [0.018, 0.023] | 0.018 [0.016, 0.021] | 0.013 [0.011, 0.016] | yes (+) |
| stream_goal_nofilter | goal_straight | w1_nn | -0.034 [-0.041, -0.028] | -0.034 [-0.040, -0.027] | -0.034 [-0.040, -0.028] | yes (-) |
| stream_goal_nofilter | goal_straight | stall_pct | 32.5 [27.2, 38.4] | 32.8 [27.5, 38.6] | 33.0 [27.8, 38.8] | yes (+) |
| stream_goal_nofilter | stream_nogoal_nofilter | mean_speed | -0.002 [-0.004, -0.000] | -0.001 [-0.002, 0.001] | 0.011 [0.009, 0.012] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | w1_speed | 0.002 [0.000, 0.004] | 0.001 [-0.001, 0.003] | -0.006 [-0.008, -0.004] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | w1_nn | -0.000 [-0.002, 0.002] | -0.001 [-0.004, 0.002] | -0.001 [-0.003, 0.001] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | stall_pct | -9.6 [-14.0, -5.2] | -2.1 [-6.3, 2.0] | -1.6 [-6.2, 2.7] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | diversity_8s | -0.036 [-0.043, -0.029] | -0.031 [-0.037, -0.025] | -0.032 [-0.038, -0.025] | yes (-) |
| stream_nogoal_nofilter | goal_straight | mean_speed | -0.018 [-0.021, -0.015] | -0.017 [-0.020, -0.014] | -0.019 [-0.022, -0.016] | yes (-) |
| stream_nogoal_nofilter | goal_straight | w1_speed | 0.018 [0.015, 0.021] | 0.017 [0.014, 0.020] | 0.019 [0.016, 0.022] | yes (+) |
| stream_nogoal_nofilter | goal_straight | w1_nn | -0.034 [-0.041, -0.028] | -0.033 [-0.039, -0.026] | -0.032 [-0.039, -0.026] | yes (-) |
| stream_nogoal_nofilter | goal_straight | stall_pct | 42.1 [36.4, 47.3] | 34.9 [29.6, 40.0] | 34.6 [29.6, 39.8] | yes (+) |
