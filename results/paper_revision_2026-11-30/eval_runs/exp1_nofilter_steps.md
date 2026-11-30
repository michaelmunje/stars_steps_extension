## Experiment 1 (new): STREAM without the soft ORCA filter, steps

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
| STREAM goal-free | 0.106 [0.099, 0.114] | 0.140 [0.128, 0.153] | 0.170 [0.153, 0.188] | 0.262 [0.236, 0.290] | 0.0 [0.0, 0.0] | 0.2 [0.1, 0.4] | 51.0 [47.0, 55.1] | 6.9 [6.1, 7.7] |
| STREAM goal-free without soft ORCA | 0.106 [0.098, 0.114] | 0.140 [0.127, 0.153] | 0.169 [0.152, 0.187] | 0.261 [0.235, 0.289] | 0.0 [0.0, 0.1] | 0.2 [0.1, 0.4] | 51.0 [47.1, 54.9] | 6.9 [6.1, 7.7] |
| STREAM-goal † | 0.097 [0.090, 0.105] | 0.124 [0.113, 0.135] | 0.144 [0.131, 0.158] | 0.213 [0.191, 0.235] | 0.0 [0.0, 0.0] | 0.3 [0.1, 0.5] | 73.6 [70.4, 76.9] | 6.3 [5.6, 7.1] |
| STREAM-goal † without soft ORCA | 0.097 [0.090, 0.104] | 0.123 [0.113, 0.134] | 0.143 [0.130, 0.158] | 0.212 [0.190, 0.234] | 0.1 [0.0, 0.2] | 0.3 [0.1, 0.5] | 73.7 [70.5, 77.1] | 6.3 [5.6, 7.1] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_nogoal_nofilter | stream_nogoal | ADE 4.8 s | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 8 s | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 12 s | -0.001 [-0.001, 0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.002, -0.000] | no |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | no |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.4 m @ 8 s | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_nogoal_nofilter | stream_nogoal | goal reached | -0.0 [-0.2, 0.2] | -0.1 [-0.4, 0.1] | 0.0 [-0.3, 0.3] | no |
| stream_nogoal_nofilter | stream_nogoal | freezing | -0.0 [-0.0, 0.0] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.1] | no |
| stream_nogoal_nofilter | cv | ADE 4.8 s | -0.148 [-0.156, -0.142] | -0.147 [-0.154, -0.140] | -0.146 [-0.153, -0.139] | yes (-) |
| stream_nogoal_nofilter | cv | ADE 8 s | -0.248 [-0.261, -0.235] | -0.245 [-0.257, -0.233] | -0.244 [-0.257, -0.232] | yes (-) |
| stream_nogoal_nofilter | cv | ADE 12 s | -0.375 [-0.395, -0.355] | -0.368 [-0.388, -0.350] | -0.371 [-0.390, -0.352] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.2 m @ 8 s | -2.9 [-3.5, -2.2] | -2.9 [-3.5, -2.3] | -2.9 [-3.5, -2.2] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.4 m @ 8 s | -6.0 [-6.8, -5.1] | -6.0 [-6.9, -5.2] | -6.0 [-6.8, -5.1] | yes (-) |
| stream_nogoal_nofilter | cv | goal reached | 1.5 [-0.5, 3.5] | 2.3 [0.4, 4.4] | 2.0 [-0.0, 4.0] | no |
| stream_nogoal_nofilter | cv | freezing | 4.1 [3.6, 4.7] | 3.5 [3.0, 4.1] | 3.8 [3.2, 4.3] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 4.8 s | -0.157 [-0.166, -0.149] | -0.156 [-0.164, -0.147] | -0.155 [-0.163, -0.147] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 8 s | -0.227 [-0.239, -0.216] | -0.225 [-0.236, -0.213] | -0.224 [-0.235, -0.213] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 12 s | -0.299 [-0.317, -0.283] | -0.293 [-0.309, -0.278] | -0.295 [-0.311, -0.280] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.2 m @ 8 s | -0.1 [-0.2, 0.1] | -0.1 [-0.2, 0.0] | -0.1 [-0.2, 0.1] | no |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.4 m @ 8 s | -0.7 [-1.1, -0.3] | -0.7 [-1.1, -0.4] | -0.7 [-1.1, -0.3] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | goal reached | 1.2 [-0.8, 3.2] | 2.0 [-0.1, 4.1] | 1.6 [-0.5, 3.7] | no |
| stream_nogoal_nofilter | sfm_cvgoal | freezing | 1.8 [1.4, 2.3] | 1.2 [0.8, 1.6] | 1.5 [1.1, 1.9] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 4.8 s | -0.112 [-0.119, -0.106] | -0.111 [-0.117, -0.105] | -0.110 [-0.116, -0.104] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 8 s | -0.172 [-0.182, -0.161] | -0.169 [-0.180, -0.159] | -0.169 [-0.179, -0.159] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 12 s | -0.234 [-0.250, -0.219] | -0.227 [-0.242, -0.213] | -0.230 [-0.244, -0.215] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | no |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.4 m @ 8 s | 0.2 [0.1, 0.4] | 0.2 [0.0, 0.4] | 0.2 [0.1, 0.4] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | goal reached | 2.3 [0.4, 4.2] | 3.1 [1.2, 5.1] | 2.7 [0.8, 4.6] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | freezing | 1.1 [0.6, 1.5] | 0.4 [-0.0, 0.9] | 0.7 [0.3, 1.1] | no |
| stream_nogoal_nofilter | socialvae | ADE 4.8 s | -0.102 [-0.108, -0.096] | -0.101 [-0.107, -0.095] | -0.100 [-0.106, -0.094] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 8 s | -0.202 [-0.214, -0.190] | -0.199 [-0.210, -0.188] | -0.198 [-0.210, -0.187] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 12 s | -0.371 [-0.391, -0.351] | -0.364 [-0.383, -0.345] | -0.366 [-0.386, -0.347] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.2 m @ 8 s | -2.4 [-2.7, -2.1] | -2.4 [-2.7, -2.1] | -2.4 [-2.7, -2.1] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.4 m @ 8 s | -5.6 [-6.2, -5.1] | -5.7 [-6.2, -5.1] | -5.6 [-6.1, -5.1] | yes (-) |
| stream_nogoal_nofilter | socialvae | goal reached | 3.4 [1.6, 5.2] | 4.2 [2.4, 6.2] | 3.8 [1.9, 5.8] | yes (+) |
| stream_nogoal_nofilter | socialvae | freezing | 3.0 [2.5, 3.4] | 2.3 [2.0, 2.7] | 2.6 [2.2, 3.0] | yes (+) |
| stream_nogoal_nofilter | sfm | ADE 4.8 s | -0.115 [-0.124, -0.107] | -0.114 [-0.123, -0.105] | -0.113 [-0.122, -0.104] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 8 s | -0.152 [-0.165, -0.141] | -0.150 [-0.162, -0.138] | -0.149 [-0.161, -0.137] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 12 s | -0.184 [-0.200, -0.169] | -0.178 [-0.193, -0.162] | -0.180 [-0.195, -0.164] | yes (-) |
| stream_nogoal_nofilter | sfm | contact < 0.2 m @ 8 s | 0.0 [-0.1, 0.1] | -0.0 [-0.1, 0.1] | 0.0 [-0.1, 0.1] | no |
| stream_nogoal_nofilter | sfm | contact < 0.4 m @ 8 s | -0.7 [-1.2, -0.3] | -0.8 [-1.2, -0.4] | -0.7 [-1.1, -0.3] | yes (-) |
| stream_nogoal_nofilter | sfm | goal reached | -35.7 [-39.2, -32.2] | -34.9 [-38.6, -31.2] | -35.3 [-38.9, -31.6] | yes (-) |
| stream_nogoal_nofilter | sfm | freezing | 4.8 [4.2, 5.4] | 4.1 [3.6, 4.7] | 4.4 [3.8, 5.0] | yes (+) |
| stream_nogoal_nofilter | orca | ADE 4.8 s | -0.073 [-0.081, -0.065] | -0.071 [-0.079, -0.064] | -0.070 [-0.078, -0.063] | yes (-) |
| stream_nogoal_nofilter | orca | ADE 8 s | -0.098 [-0.110, -0.087] | -0.096 [-0.107, -0.085] | -0.095 [-0.107, -0.084] | yes (-) |
| stream_nogoal_nofilter | orca | ADE 12 s | -0.124 [-0.139, -0.108] | -0.117 [-0.133, -0.102] | -0.120 [-0.135, -0.104] | yes (-) |
| stream_nogoal_nofilter | orca | contact < 0.2 m @ 8 s | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | no |
| stream_nogoal_nofilter | orca | contact < 0.4 m @ 8 s | 0.2 [0.1, 0.4] | 0.2 [0.0, 0.3] | 0.2 [0.1, 0.4] | yes (+) |
| stream_nogoal_nofilter | orca | goal reached | -37.5 [-41.0, -34.0] | -36.7 [-40.4, -33.1] | -37.1 [-40.7, -33.4] | yes (-) |
| stream_nogoal_nofilter | orca | freezing | 4.9 [4.4, 5.5] | 4.3 [3.8, 4.9] | 4.6 [4.0, 5.1] | yes (+) |
| stream_goal_nofilter | cv | ADE 4.8 s | -0.157 [-0.165, -0.150] | -0.156 [-0.163, -0.148] | -0.156 [-0.164, -0.149] | yes (-) |
| stream_goal_nofilter | cv | ADE 8 s | -0.263 [-0.277, -0.250] | -0.262 [-0.275, -0.249] | -0.262 [-0.276, -0.249] | yes (-) |
| stream_goal_nofilter | cv | ADE 12 s | -0.399 [-0.420, -0.377] | -0.396 [-0.418, -0.375] | -0.397 [-0.418, -0.376] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.2 m @ 8 s | -2.9 [-3.5, -2.2] | -2.8 [-3.4, -2.2] | -2.9 [-3.5, -2.2] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.4 m @ 8 s | -5.9 [-6.8, -5.1] | -6.0 [-6.8, -5.1] | -5.9 [-6.8, -5.1] | yes (-) |
| stream_goal_nofilter | cv | goal reached | 24.3 [21.2, 27.6] | 24.9 [21.8, 28.1] | 24.7 [21.5, 28.1] | yes (+) |
| stream_goal_nofilter | cv | freezing | 3.3 [2.8, 3.8] | 3.2 [2.7, 3.7] | 3.3 [2.8, 3.9] | yes (+) |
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
| stream_goal_nofilter | socialvae | ADE 4.8 s | -0.110 [-0.117, -0.104] | -0.109 [-0.116, -0.103] | -0.110 [-0.117, -0.103] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 8 s | -0.217 [-0.230, -0.205] | -0.216 [-0.229, -0.203] | -0.216 [-0.229, -0.203] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 12 s | -0.394 [-0.417, -0.373] | -0.391 [-0.414, -0.370] | -0.392 [-0.414, -0.371] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.2 m @ 8 s | -2.4 [-2.7, -2.1] | -2.3 [-2.6, -2.0] | -2.4 [-2.7, -2.1] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.4 m @ 8 s | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | -5.6 [-6.1, -5.1] | yes (-) |
| stream_goal_nofilter | socialvae | goal reached | 26.2 [22.9, 29.4] | 26.8 [23.7, 29.9] | 26.6 [23.2, 30.1] | yes (+) |
| stream_goal_nofilter | socialvae | freezing | 2.1 [1.7, 2.5] | 2.0 [1.6, 2.4] | 2.2 [1.8, 2.6] | yes (+) |
