## Closed loop, ethucy: STREAM † (no filter) vs baselines incl. straight-to-goal †

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.2 [0.3, 2.1] | 15.6 [11.0, 19.9] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| Constant velocity | 0.497 [0.462, 0.534] | 0.907 [0.834, 0.991] | 1.428 [1.303, 1.572] | 2.052 [1.893, 2.235] | 14.6 [11.5, 17.7] | 29.3 [23.7, 34.9] | 45.3 [43.1, 47.8] | 6.5 [5.2, 8.2] |
| SFM, CV goal | 0.614 [0.581, 0.649] | 1.056 [0.985, 1.136] | 1.549 [1.437, 1.685] | 2.209 [2.057, 2.382] | 1.2 [0.7, 1.6] | 14.7 [11.6, 17.5] | 42.2 [40.2, 44.6] | 14.9 [12.9, 16.8] |
| ORCA, CV goal | 0.567 [0.531, 0.604] | 0.993 [0.918, 1.078] | 1.484 [1.361, 1.623] | 2.139 [1.983, 2.317] | 0.0 [0.0, 0.0] | 0.5 [0.1, 0.9] | 44.4 [42.2, 46.8] | 21.6 [18.9, 23.9] |
| SocialVAE rolled out (@4) | 0.639 [0.600, 0.679] | 1.134 [1.051, 1.225] | 1.687 [1.552, 1.841] | 2.500 [2.322, 2.698] | 15.8 [12.9, 18.7] | 31.7 [26.6, 36.7] | 38.4 [36.6, 40.5] | 13.1 [10.9, 15.2] |
| SFM † | 0.574 [0.539, 0.614] | 0.968 [0.896, 1.056] | 1.354 [1.238, 1.504] | 1.739 [1.610, 1.902] | 1.1 [0.5, 1.9] | 14.8 [12.2, 16.9] | 88.5 [86.5, 90.3] | 5.0 [3.8, 6.5] |
| ORCA † | 0.559 [0.517, 0.606] | 0.896 [0.817, 0.989] | 1.235 [1.112, 1.385] | 1.560 [1.427, 1.715] | 0.0 [0.0, 0.0] | 1.2 [0.5, 1.8] | 91.2 [89.5, 92.7] | 5.5 [4.2, 7.0] |
| Straight to goal † (observed speed) | 0.596 [0.553, 0.642] | 0.949 [0.872, 1.041] | 1.298 [1.176, 1.453] | 1.597 [1.467, 1.753] | 18.6 [14.1, 23.0] | 33.2 [27.0, 38.9] | 91.8 [90.0, 93.4] | 5.3 [4.0, 6.9] |
| STREAM goal-free without soft ORCA | 0.486 [0.453, 0.520] | 0.861 [0.792, 0.939] | 1.305 [1.191, 1.438] | 1.868 [1.713, 2.038] | 6.1 [3.7, 8.9] | 16.5 [11.8, 22.2] | 45.5 [43.4, 47.7] | 17.1 [14.1, 20.0] |
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter | cv | ADE 4.8 s | -0.085 [-0.103, -0.070] | -0.078 [-0.096, -0.063] | -0.085 [-0.102, -0.070] | yes (-) |
| stream_goal_nofilter | cv | ADE 8 s | -0.206 [-0.238, -0.177] | -0.196 [-0.229, -0.164] | -0.197 [-0.229, -0.167] | yes (-) |
| stream_goal_nofilter | cv | ADE 12 s | -0.407 [-0.464, -0.350] | -0.390 [-0.449, -0.333] | -0.393 [-0.453, -0.334] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.2 m @ 8 s | -6.1 [-7.8, -4.3] | -6.6 [-8.4, -4.6] | -7.4 [-9.3, -5.3] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.4 m @ 8 s | -8.9 [-11.3, -6.2] | -8.4 [-10.8, -5.8] | -9.8 [-12.0, -7.1] | yes (-) |
| stream_goal_nofilter | cv | goal reached | 41.8 [38.7, 44.5] | 39.9 [37.0, 42.7] | 37.6 [34.7, 40.4] | yes (+) |
| stream_goal_nofilter | cv | freezing | 1.7 [0.5, 2.9] | 2.6 [1.5, 3.8] | 6.3 [4.8, 7.8] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | ADE 4.8 s | -0.203 [-0.215, -0.191] | -0.195 [-0.209, -0.182] | -0.202 [-0.214, -0.189] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | ADE 8 s | -0.355 [-0.382, -0.329] | -0.344 [-0.376, -0.317] | -0.346 [-0.373, -0.321] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | ADE 12 s | -0.528 [-0.573, -0.486] | -0.512 [-0.560, -0.468] | -0.514 [-0.562, -0.471] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | contact < 0.2 m @ 8 s | 7.4 [5.0, 10.2] | 6.9 [4.5, 9.7] | 6.1 [3.5, 9.0] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | contact < 0.4 m @ 8 s | 5.7 [2.2, 9.1] | 6.2 [3.0, 9.4] | 4.8 [1.5, 8.2] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | goal reached | 44.9 [41.9, 47.6] | 43.0 [40.0, 45.7] | 40.8 [38.0, 43.4] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | freezing | -6.7 [-8.3, -4.9] | -5.7 [-7.2, -4.1] | -2.1 [-3.5, -0.6] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | ADE 4.8 s | -0.156 [-0.168, -0.143] | -0.148 [-0.162, -0.135] | -0.155 [-0.168, -0.143] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | ADE 8 s | -0.292 [-0.323, -0.263] | -0.282 [-0.314, -0.253] | -0.283 [-0.313, -0.255] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | ADE 12 s | -0.463 [-0.522, -0.410] | -0.447 [-0.505, -0.392] | -0.450 [-0.510, -0.395] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | contact < 0.2 m @ 8 s | 8.6 [6.1, 11.3] | 8.0 [5.6, 10.9] | 7.3 [4.6, 10.2] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | contact < 0.4 m @ 8 s | 19.9 [15.1, 24.9] | 20.4 [15.7, 25.1] | 19.0 [14.6, 23.9] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | goal reached | 42.7 [39.7, 45.4] | 40.8 [38.0, 43.6] | 38.6 [35.8, 41.2] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | freezing | -13.4 [-16.0, -10.5] | -12.4 [-15.0, -9.7] | -8.7 [-11.4, -6.3] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 4.8 s | -0.227 [-0.245, -0.210] | -0.220 [-0.238, -0.203] | -0.227 [-0.244, -0.209] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 8 s | -0.433 [-0.470, -0.394] | -0.422 [-0.460, -0.383] | -0.423 [-0.461, -0.385] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 12 s | -0.666 [-0.740, -0.597] | -0.650 [-0.724, -0.583] | -0.653 [-0.727, -0.584] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.2 m @ 8 s | -7.3 [-8.4, -6.0] | -7.8 [-9.0, -6.4] | -8.6 [-9.9, -7.1] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.4 m @ 8 s | -11.3 [-13.4, -9.3] | -10.8 [-13.0, -8.5] | -12.2 [-14.6, -9.8] | yes (-) |
| stream_goal_nofilter | socialvae | goal reached | 48.7 [45.7, 51.3] | 46.8 [44.1, 49.3] | 44.6 [41.9, 47.0] | yes (+) |
| stream_goal_nofilter | socialvae | freezing | -4.9 [-7.8, -2.3] | -4.0 [-6.7, -1.4] | -0.3 [-3.1, 1.9] | no |
| stream_goal_nofilter | sfm | ADE 4.8 s | -0.163 [-0.185, -0.142] | -0.155 [-0.178, -0.134] | -0.162 [-0.184, -0.142] | yes (-) |
| stream_goal_nofilter | sfm | ADE 8 s | -0.267 [-0.307, -0.228] | -0.256 [-0.299, -0.216] | -0.258 [-0.297, -0.220] | yes (-) |
| stream_goal_nofilter | sfm | ADE 12 s | -0.333 [-0.392, -0.280] | -0.317 [-0.382, -0.258] | -0.319 [-0.380, -0.263] | yes (-) |
| stream_goal_nofilter | sfm | contact < 0.2 m @ 8 s | 7.5 [4.9, 10.4] | 6.9 [4.5, 9.8] | 6.2 [3.5, 9.2] | yes (+) |
| stream_goal_nofilter | sfm | contact < 0.4 m @ 8 s | 5.6 [1.2, 9.7] | 6.1 [2.1, 9.8] | 4.7 [0.7, 8.7] | yes (+) |
| stream_goal_nofilter | sfm | goal reached | -1.4 [-2.9, 0.2] | -3.3 [-4.8, -1.5] | -5.6 [-6.9, -4.0] | no |
| stream_goal_nofilter | sfm | freezing | 3.3 [2.1, 4.6] | 4.2 [3.1, 5.5] | 7.9 [6.4, 9.5] | yes (+) |
| stream_goal_nofilter | orca | ADE 4.8 s | -0.148 [-0.169, -0.129] | -0.141 [-0.161, -0.121] | -0.148 [-0.167, -0.129] | yes (-) |
| stream_goal_nofilter | orca | ADE 8 s | -0.195 [-0.229, -0.165] | -0.185 [-0.217, -0.156] | -0.186 [-0.216, -0.159] | yes (-) |
| stream_goal_nofilter | orca | ADE 12 s | -0.214 [-0.261, -0.170] | -0.198 [-0.248, -0.156] | -0.201 [-0.246, -0.157] | yes (-) |
| stream_goal_nofilter | orca | contact < 0.2 m @ 8 s | 8.6 [6.1, 11.3] | 8.0 [5.6, 10.9] | 7.3 [4.6, 10.2] | yes (+) |
| stream_goal_nofilter | orca | contact < 0.4 m @ 8 s | 19.2 [14.7, 24.1] | 19.7 [15.3, 24.4] | 18.3 [14.1, 23.2] | yes (+) |
| stream_goal_nofilter | orca | goal reached | -4.1 [-5.3, -2.9] | -6.0 [-7.3, -4.5] | -8.2 [-9.6, -6.9] | yes (-) |
| stream_goal_nofilter | orca | freezing | 2.8 [1.6, 4.0] | 3.7 [2.5, 4.9] | 7.4 [5.8, 8.9] | yes (+) |
| stream_goal_nofilter | goal_straight | ADE 4.8 s | -0.185 [-0.210, -0.160] | -0.177 [-0.202, -0.152] | -0.184 [-0.208, -0.160] | yes (-) |
| stream_goal_nofilter | goal_straight | ADE 8 s | -0.248 [-0.289, -0.207] | -0.237 [-0.280, -0.196] | -0.238 [-0.278, -0.200] | yes (-) |
| stream_goal_nofilter | goal_straight | ADE 12 s | -0.278 [-0.339, -0.219] | -0.261 [-0.327, -0.200] | -0.264 [-0.326, -0.204] | yes (-) |
| stream_goal_nofilter | goal_straight | contact < 0.2 m @ 8 s | -10.1 [-13.1, -6.7] | -10.6 [-13.6, -7.1] | -11.4 [-14.3, -8.0] | yes (-) |
| stream_goal_nofilter | goal_straight | contact < 0.4 m @ 8 s | -12.8 [-15.4, -10.1] | -12.3 [-15.1, -9.3] | -13.7 [-16.3, -10.6] | yes (-) |
| stream_goal_nofilter | goal_straight | goal reached | -4.7 [-5.9, -3.5] | -6.6 [-8.0, -5.2] | -8.9 [-10.2, -7.4] | yes (-) |
| stream_goal_nofilter | goal_straight | freezing | 2.9 [1.8, 4.1] | 3.8 [2.7, 5.0] | 7.5 [6.0, 9.1] | yes (+) |
| stream_goal_nofilter | stream_nogoal_nofilter | ADE 4.8 s | -0.074 [-0.085, -0.064] | -0.066 [-0.078, -0.055] | -0.076 [-0.086, -0.065] | yes (-) |
| stream_goal_nofilter | stream_nogoal_nofilter | ADE 8 s | -0.156 [-0.181, -0.133] | -0.145 [-0.177, -0.120] | -0.158 [-0.184, -0.134] | yes (-) |
| stream_goal_nofilter | stream_nogoal_nofilter | ADE 12 s | -0.273 [-0.326, -0.222] | -0.260 [-0.319, -0.206] | -0.289 [-0.341, -0.241] | yes (-) |
| stream_goal_nofilter | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | 2.9 [1.3, 4.5] | 2.8 [1.5, 4.1] | -0.1 [-1.5, 1.4] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 5.5 [3.1, 7.9] | 5.5 [3.8, 7.4] | 0.2 [-1.7, 2.3] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | goal reached | 42.3 [39.5, 44.8] | 39.5 [37.0, 42.0] | 37.1 [34.8, 39.3] | yes (+) |
| stream_goal_nofilter | stream_nogoal_nofilter | freezing | -12.5 [-15.2, -9.4] | -7.2 [-9.0, -5.2] | -1.4 [-2.4, -0.4] | yes (-) |
| stream_nogoal_nofilter | goal_straight | ADE 4.8 s | -0.110 [-0.138, -0.085] | -0.111 [-0.139, -0.086] | -0.109 [-0.136, -0.083] | yes (-) |
| stream_nogoal_nofilter | goal_straight | ADE 8 s | -0.091 [-0.138, -0.047] | -0.092 [-0.138, -0.046] | -0.081 [-0.128, -0.035] | yes (-) |
| stream_nogoal_nofilter | goal_straight | ADE 12 s | -0.004 [-0.092, 0.080] | -0.001 [-0.088, 0.087] | 0.025 [-0.060, 0.108] | no |
| stream_nogoal_nofilter | goal_straight | contact < 0.2 m @ 8 s | -13.0 [-15.9, -9.3] | -13.4 [-16.8, -9.5] | -11.3 [-14.2, -7.9] | yes (-) |
| stream_nogoal_nofilter | goal_straight | contact < 0.4 m @ 8 s | -18.3 [-21.5, -14.6] | -17.8 [-21.0, -14.4] | -13.9 [-16.8, -10.6] | yes (-) |
| stream_nogoal_nofilter | goal_straight | goal reached | -47.0 [-49.2, -44.5] | -46.1 [-48.3, -43.7] | -45.9 [-48.1, -43.7] | yes (-) |
| stream_nogoal_nofilter | goal_straight | freezing | 15.4 [12.1, 18.3] | 11.0 [8.7, 13.3] | 9.0 [7.3, 10.6] | yes (+) |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| Real (replay) | 0.466 [0.426, 0.512] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 11.4 [8.7, 14.4] | - |
| Constant velocity | 0.481 [0.443, 0.525] | 0.015 [0.007, 0.030] | 0.146 [0.124, 0.173] | 0.0 [0.0, 0.0] | - |
| SFM, CV goal | 0.470 [0.435, 0.511] | 0.025 [0.020, 0.036] | 0.287 [0.261, 0.317] | 0.4 [0.1, 0.8] | - |
| ORCA, CV goal | 0.468 [0.431, 0.510] | 0.010 [0.009, 0.025] | 0.144 [0.120, 0.173] | 0.2 [0.0, 0.5] | - |
| SocialVAE rolled out (@4) | 0.441 [0.408, 0.480] | 0.026 [0.013, 0.045] | 0.163 [0.137, 0.192] | 10.0 [8.2, 11.6] | 2.951 [2.857, 3.057] |
| SFM † | 0.448 [0.413, 0.488] | 0.049 [0.039, 0.060] | 0.238 [0.218, 0.266] | 0.3 [0.0, 0.7] | - |
| ORCA † | 0.437 [0.400, 0.478] | 0.031 [0.020, 0.045] | 0.062 [0.043, 0.089] | 0.7 [0.3, 1.2] | - |
| Straight to goal † (observed speed) | 0.442 [0.405, 0.484] | 0.026 [0.016, 0.039] | 0.072 [0.055, 0.097] | 0.2 [0.0, 0.4] | - |
| STREAM goal-free without soft ORCA | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 0.244 [0.234, 0.254] |
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter | cv | mean_speed | -0.050 [-0.059, -0.041] | -0.051 [-0.060, -0.042] | -0.058 [-0.067, -0.050] | yes (-) |
| stream_goal_nofilter | cv | w1_speed | 0.023 [0.001, 0.041] | 0.025 [0.002, 0.044] | 0.031 [0.006, 0.052] | yes (+) |
| stream_goal_nofilter | cv | w1_nn | -0.114 [-0.137, -0.090] | -0.111 [-0.135, -0.088] | -0.108 [-0.131, -0.087] | yes (-) |
| stream_goal_nofilter | cv | stall_pct | 1.6 [0.9, 2.5] | 1.7 [0.9, 2.7] | 2.6 [1.8, 3.6] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | mean_speed | -0.039 [-0.049, -0.029] | -0.040 [-0.050, -0.030] | -0.047 [-0.056, -0.039] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | w1_speed | 0.012 [0.003, 0.020] | 0.015 [0.006, 0.021] | 0.021 [0.009, 0.030] | yes (+) |
| stream_goal_nofilter | sfm_cvgoal | w1_nn | -0.255 [-0.281, -0.227] | -0.252 [-0.279, -0.225] | -0.249 [-0.275, -0.223] | yes (-) |
| stream_goal_nofilter | sfm_cvgoal | stall_pct | 1.2 [0.5, 2.0] | 1.3 [0.6, 2.1] | 2.2 [1.4, 3.3] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | mean_speed | -0.037 [-0.046, -0.028] | -0.039 [-0.047, -0.030] | -0.046 [-0.054, -0.037] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | w1_speed | 0.027 [0.005, 0.035] | 0.030 [0.007, 0.037] | 0.036 [0.011, 0.044] | yes (+) |
| stream_goal_nofilter | orca_cvgoal | w1_nn | -0.112 [-0.138, -0.086] | -0.109 [-0.136, -0.083] | -0.106 [-0.131, -0.083] | yes (-) |
| stream_goal_nofilter | orca_cvgoal | stall_pct | 1.4 [0.6, 2.2] | 1.5 [0.7, 2.4] | 2.4 [1.5, 3.4] | yes (+) |
| stream_goal_nofilter | socialvae | mean_speed | -0.010 [-0.022, 0.004] | -0.011 [-0.023, 0.002] | -0.018 [-0.029, -0.007] | no |
| stream_goal_nofilter | socialvae | w1_speed | 0.012 [0.000, 0.022] | 0.014 [0.003, 0.023] | 0.020 [0.009, 0.029] | yes (+) |
| stream_goal_nofilter | socialvae | w1_nn | -0.130 [-0.156, -0.103] | -0.127 [-0.154, -0.101] | -0.125 [-0.150, -0.100] | yes (-) |
| stream_goal_nofilter | socialvae | stall_pct | -8.4 [-9.9, -6.8] | -8.3 [-9.7, -6.7] | -7.4 [-9.1, -5.4] | yes (-) |
| stream_goal_nofilter | socialvae | diversity_8s | -2.820 [-2.926, -2.727] | -2.818 [-2.919, -2.727] | -2.812 [-2.916, -2.719] | yes (-) |
| stream_goal_nofilter | sfm | mean_speed | -0.017 [-0.025, -0.008] | -0.018 [-0.026, -0.009] | -0.025 [-0.032, -0.019] | yes (-) |
| stream_goal_nofilter | sfm | w1_speed | -0.011 [-0.016, -0.004] | -0.008 [-0.014, -0.002] | -0.002 [-0.011, 0.006] | no |
| stream_goal_nofilter | sfm | w1_nn | -0.206 [-0.230, -0.182] | -0.203 [-0.228, -0.181] | -0.200 [-0.225, -0.179] | yes (-) |
| stream_goal_nofilter | sfm | stall_pct | 1.3 [0.7, 2.0] | 1.4 [0.7, 2.2] | 2.3 [1.5, 3.3] | yes (+) |
| stream_goal_nofilter | orca | mean_speed | -0.005 [-0.013, 0.002] | -0.007 [-0.014, 0.001] | -0.014 [-0.020, -0.008] | no |
| stream_goal_nofilter | orca | w1_speed | 0.007 [0.001, 0.012] | 0.009 [0.003, 0.014] | 0.015 [0.008, 0.021] | yes (+) |
| stream_goal_nofilter | orca | w1_nn | -0.030 [-0.050, -0.009] | -0.027 [-0.048, -0.008] | -0.024 [-0.045, -0.006] | yes (-) |
| stream_goal_nofilter | orca | stall_pct | 0.9 [0.2, 1.7] | 1.0 [0.1, 2.0] | 1.9 [1.0, 3.0] | yes (+) |
| stream_goal_nofilter | goal_straight | mean_speed | -0.011 [-0.018, -0.003] | -0.012 [-0.019, -0.005] | -0.020 [-0.025, -0.014] | yes (-) |
| stream_goal_nofilter | goal_straight | w1_speed | 0.012 [0.005, 0.019] | 0.015 [0.008, 0.021] | 0.021 [0.014, 0.025] | yes (+) |
| stream_goal_nofilter | goal_straight | w1_nn | -0.039 [-0.058, -0.022] | -0.037 [-0.056, -0.021] | -0.034 [-0.053, -0.020] | yes (-) |
| stream_goal_nofilter | goal_straight | stall_pct | 1.5 [0.8, 2.2] | 1.5 [0.8, 2.4] | 2.5 [1.6, 3.5] | yes (+) |
| stream_goal_nofilter | stream_nogoal_nofilter | mean_speed | 0.031 [0.021, 0.041] | 0.020 [0.012, 0.028] | -0.002 [-0.009, 0.005] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | w1_speed | -0.029 [-0.037, -0.017] | -0.016 [-0.023, -0.006] | 0.004 [-0.002, 0.010] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | w1_nn | -0.002 [-0.013, 0.012] | 0.009 [-0.005, 0.022] | 0.007 [-0.007, 0.019] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | stall_pct | -6.6 [-9.4, -3.7] | -2.9 [-4.4, -1.4] | -0.4 [-1.8, 1.1] | no |
| stream_goal_nofilter | stream_nogoal_nofilter | diversity_8s | -0.118 [-0.132, -0.104] | -0.099 [-0.113, -0.085] | -0.111 [-0.123, -0.099] | yes (-) |
| stream_nogoal_nofilter | goal_straight | mean_speed | -0.042 [-0.052, -0.030] | -0.032 [-0.042, -0.021] | -0.018 [-0.026, -0.009] | yes (-) |
| stream_nogoal_nofilter | goal_straight | w1_speed | 0.041 [0.027, 0.051] | 0.031 [0.018, 0.040] | 0.017 [0.008, 0.024] | yes (+) |
| stream_nogoal_nofilter | goal_straight | w1_nn | -0.038 [-0.063, -0.018] | -0.046 [-0.071, -0.025] | -0.040 [-0.064, -0.021] | yes (-) |
| stream_nogoal_nofilter | goal_straight | stall_pct | 8.0 [5.1, 11.0] | 4.5 [2.9, 6.1] | 2.9 [1.6, 4.2] | yes (+) |
