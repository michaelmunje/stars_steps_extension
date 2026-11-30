## Experiment 1 (new): STREAM without the soft ORCA filter, ethucy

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
| STREAM goal-free | 0.490 [0.457, 0.524] | 0.868 [0.797, 0.948] | 1.313 [1.197, 1.450] | 1.884 [1.726, 2.058] | 0.0 [0.0, 0.0] | 15.5 [11.2, 20.5] | 45.6 [43.6, 47.9] | 16.9 [14.0, 19.7] |
| STREAM goal-free without soft ORCA | 0.486 [0.453, 0.520] | 0.861 [0.792, 0.939] | 1.305 [1.191, 1.438] | 1.868 [1.713, 2.038] | 6.1 [3.7, 8.9] | 16.5 [11.8, 22.2] | 45.5 [43.4, 47.7] | 17.1 [14.1, 20.0] |
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] |
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_nogoal_nofilter | stream_nogoal | ADE 4.8 s | -0.004 [-0.009, -0.001] | -0.004 [-0.008, -0.001] | -0.004 [-0.009, -0.001] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 8 s | -0.006 [-0.012, -0.001] | -0.006 [-0.011, -0.003] | -0.008 [-0.016, -0.002] | yes (-) |
| stream_nogoal_nofilter | stream_nogoal | ADE 12 s | -0.005 [-0.015, 0.003] | -0.007 [-0.017, 0.000] | -0.011 [-0.023, -0.002] | no |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.2 m @ 8 s | 5.6 [3.3, 8.7] | 5.2 [3.1, 7.8] | 7.4 [4.7, 10.7] | yes (+) |
| stream_nogoal_nofilter | stream_nogoal | contact < 0.4 m @ 8 s | 1.0 [0.1, 2.0] | 0.8 [-0.0, 1.9] | 1.3 [0.3, 2.3] | no |
| stream_nogoal_nofilter | stream_nogoal | goal reached | -0.2 [-0.4, 0.1] | -0.1 [-0.5, 0.3] | -0.1 [-0.5, 0.3] | no |
| stream_nogoal_nofilter | stream_nogoal | freezing | 0.4 [0.1, 0.8] | -0.1 [-0.7, 0.4] | 0.2 [-0.3, 0.7] | no |
| stream_nogoal_nofilter | cv | ADE 4.8 s | -0.011 [-0.024, 0.002] | -0.012 [-0.024, 0.001] | -0.009 [-0.022, 0.004] | no |
| stream_nogoal_nofilter | cv | ADE 8 s | -0.050 [-0.071, -0.026] | -0.051 [-0.070, -0.028] | -0.039 [-0.059, -0.016] | yes (-) |
| stream_nogoal_nofilter | cv | ADE 12 s | -0.133 [-0.180, -0.083] | -0.130 [-0.177, -0.079] | -0.104 [-0.144, -0.055] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.2 m @ 8 s | -9.0 [-10.9, -6.7] | -9.4 [-11.1, -7.4] | -7.3 [-9.0, -5.4] | yes (-) |
| stream_nogoal_nofilter | cv | contact < 0.4 m @ 8 s | -14.4 [-16.8, -11.4] | -13.9 [-16.5, -10.9] | -10.0 [-12.4, -7.0] | yes (-) |
| stream_nogoal_nofilter | cv | goal reached | -0.5 [-2.3, 1.3] | 0.3 [-1.1, 1.9] | 0.5 [-0.8, 2.0] | no |
| stream_nogoal_nofilter | cv | freezing | 14.2 [11.0, 17.1] | 9.8 [7.5, 12.1] | 7.8 [6.1, 9.3] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 4.8 s | -0.128 [-0.141, -0.115] | -0.129 [-0.142, -0.116] | -0.127 [-0.139, -0.114] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 8 s | -0.199 [-0.218, -0.175] | -0.199 [-0.218, -0.176] | -0.188 [-0.207, -0.165] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | ADE 12 s | -0.255 [-0.290, -0.218] | -0.252 [-0.286, -0.213] | -0.226 [-0.258, -0.189] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.2 m @ 8 s | 4.4 [2.0, 7.6] | 4.0 [1.9, 6.7] | 6.2 [3.5, 9.5] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | contact < 0.4 m @ 8 s | 0.2 [-2.7, 3.8] | 0.7 [-2.5, 4.6] | 4.6 [1.2, 8.6] | no |
| stream_nogoal_nofilter | sfm_cvgoal | goal reached | 2.6 [0.9, 4.2] | 3.5 [2.0, 4.9] | 3.7 [2.4, 5.0] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | freezing | 5.8 [3.3, 8.2] | 1.5 [-0.3, 3.2] | -0.6 [-1.9, 0.7] | no |
| stream_nogoal_nofilter | orca_cvgoal | ADE 4.8 s | -0.081 [-0.092, -0.071] | -0.082 [-0.094, -0.071] | -0.080 [-0.091, -0.069] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 8 s | -0.136 [-0.156, -0.114] | -0.137 [-0.158, -0.114] | -0.125 [-0.146, -0.103] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | ADE 12 s | -0.190 [-0.230, -0.147] | -0.187 [-0.226, -0.142] | -0.161 [-0.198, -0.118] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.2 m @ 8 s | 5.6 [3.3, 8.7] | 5.2 [3.1, 7.8] | 7.4 [4.7, 10.7] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | contact < 0.4 m @ 8 s | 14.4 [10.1, 19.6] | 14.9 [10.7, 20.1] | 18.8 [13.6, 24.5] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | goal reached | 0.4 [-1.3, 2.2] | 1.3 [-0.1, 2.8] | 1.5 [0.2, 2.9] | no |
| stream_nogoal_nofilter | orca_cvgoal | freezing | -0.9 [-3.2, 1.2] | -5.2 [-7.5, -3.0] | -7.3 [-9.5, -5.1] | no |
| stream_nogoal_nofilter | socialvae | ADE 4.8 s | -0.153 [-0.168, -0.137] | -0.154 [-0.169, -0.138] | -0.151 [-0.168, -0.135] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 8 s | -0.276 [-0.309, -0.245] | -0.277 [-0.308, -0.245] | -0.266 [-0.297, -0.234] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 12 s | -0.393 [-0.451, -0.334] | -0.390 [-0.446, -0.329] | -0.364 [-0.417, -0.307] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.2 m @ 8 s | -10.2 [-11.8, -8.4] | -10.6 [-12.1, -8.7] | -8.4 [-10.0, -6.9] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.4 m @ 8 s | -16.8 [-19.0, -14.3] | -16.3 [-18.5, -13.8] | -12.4 [-14.5, -10.0] | yes (-) |
| stream_nogoal_nofilter | socialvae | goal reached | 6.4 [4.9, 8.0] | 7.3 [6.0, 8.7] | 7.5 [6.3, 8.7] | yes (+) |
| stream_nogoal_nofilter | socialvae | freezing | 7.6 [5.4, 9.7] | 3.2 [0.8, 5.3] | 1.2 [-1.3, 3.2] | no |
| stream_nogoal_nofilter | sfm | ADE 4.8 s | -0.089 [-0.115, -0.063] | -0.089 [-0.116, -0.064] | -0.087 [-0.113, -0.062] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 8 s | -0.111 [-0.159, -0.066] | -0.111 [-0.160, -0.064] | -0.100 [-0.149, -0.055] | yes (-) |
| stream_nogoal_nofilter | sfm | ADE 12 s | -0.060 [-0.147, 0.023] | -0.057 [-0.145, 0.028] | -0.031 [-0.117, 0.053] | no |
| stream_nogoal_nofilter | sfm | contact < 0.2 m @ 8 s | 4.5 [2.2, 7.7] | 4.1 [2.0, 6.8] | 6.3 [3.6, 9.5] | yes (+) |
| stream_nogoal_nofilter | sfm | contact < 0.4 m @ 8 s | 0.2 [-3.2, 4.2] | 0.6 [-3.1, 4.8] | 4.5 [0.4, 9.2] | no |
| stream_nogoal_nofilter | sfm | goal reached | -43.7 [-45.9, -41.3] | -42.8 [-44.9, -40.7] | -42.6 [-44.8, -40.5] | yes (-) |
| stream_nogoal_nofilter | sfm | freezing | 15.7 [12.5, 18.6] | 11.4 [9.0, 13.6] | 9.3 [7.6, 10.9] | yes (+) |
| stream_nogoal_nofilter | orca | ADE 4.8 s | -0.074 [-0.096, -0.054] | -0.075 [-0.097, -0.055] | -0.072 [-0.095, -0.052] | yes (-) |
| stream_nogoal_nofilter | orca | ADE 8 s | -0.039 [-0.076, -0.004] | -0.040 [-0.076, -0.004] | -0.029 [-0.065, 0.007] | no |
| stream_nogoal_nofilter | orca | ADE 12 s | 0.059 [-0.015, 0.131] | 0.062 [-0.009, 0.134] | 0.088 [0.020, 0.154] | no |
| stream_nogoal_nofilter | orca | contact < 0.2 m @ 8 s | 5.6 [3.3, 8.7] | 5.2 [3.1, 7.8] | 7.4 [4.7, 10.7] | yes (+) |
| stream_nogoal_nofilter | orca | contact < 0.4 m @ 8 s | 13.7 [9.4, 19.1] | 14.2 [10.0, 19.6] | 18.1 [13.1, 24.0] | yes (+) |
| stream_nogoal_nofilter | orca | goal reached | -46.4 [-48.5, -43.9] | -45.5 [-47.7, -43.1] | -45.3 [-47.4, -43.1] | yes (-) |
| stream_nogoal_nofilter | orca | freezing | 15.2 [12.0, 18.1] | 10.9 [8.6, 13.1] | 8.8 [7.1, 10.5] | yes (+) |
| stream_goal_nofilter | cv | ADE 4.8 s | -0.085 [-0.103, -0.070] | -0.078 [-0.096, -0.063] | -0.085 [-0.102, -0.070] | yes (-) |
| stream_goal_nofilter | cv | ADE 8 s | -0.206 [-0.238, -0.177] | -0.196 [-0.229, -0.164] | -0.197 [-0.229, -0.167] | yes (-) |
| stream_goal_nofilter | cv | ADE 12 s | -0.407 [-0.464, -0.350] | -0.390 [-0.449, -0.333] | -0.393 [-0.453, -0.334] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.2 m @ 8 s | -6.1 [-7.8, -4.3] | -6.6 [-8.4, -4.6] | -7.4 [-9.3, -5.3] | yes (-) |
| stream_goal_nofilter | cv | contact < 0.4 m @ 8 s | -8.9 [-11.3, -6.2] | -8.4 [-10.8, -5.8] | -9.8 [-12.0, -7.1] | yes (-) |
| stream_goal_nofilter | cv | goal reached | 41.8 [38.7, 44.5] | 39.9 [37.0, 42.7] | 37.6 [34.7, 40.4] | yes (+) |
| stream_goal_nofilter | cv | freezing | 1.7 [0.5, 2.9] | 2.6 [1.5, 3.8] | 6.3 [4.8, 7.8] | yes (+) |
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
| stream_goal_nofilter | socialvae | ADE 4.8 s | -0.227 [-0.245, -0.210] | -0.220 [-0.238, -0.203] | -0.227 [-0.244, -0.209] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 8 s | -0.433 [-0.470, -0.394] | -0.422 [-0.460, -0.383] | -0.423 [-0.461, -0.385] | yes (-) |
| stream_goal_nofilter | socialvae | ADE 12 s | -0.666 [-0.740, -0.597] | -0.650 [-0.724, -0.583] | -0.653 [-0.727, -0.584] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.2 m @ 8 s | -7.3 [-8.4, -6.0] | -7.8 [-9.0, -6.4] | -8.6 [-9.9, -7.1] | yes (-) |
| stream_goal_nofilter | socialvae | contact < 0.4 m @ 8 s | -11.3 [-13.4, -9.3] | -10.8 [-13.0, -8.5] | -12.2 [-14.6, -9.8] | yes (-) |
| stream_goal_nofilter | socialvae | goal reached | 48.7 [45.7, 51.3] | 46.8 [44.1, 49.3] | 44.6 [41.9, 47.0] | yes (+) |
| stream_goal_nofilter | socialvae | freezing | -4.9 [-7.8, -2.3] | -4.0 [-6.7, -1.4] | -0.3 [-3.1, 1.9] | no |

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
| STREAM goal-free | 0.410 [0.370, 0.457] | 0.056 [0.041, 0.072] | 0.028 [0.018, 0.044] | 5.3 [3.6, 7.0] | 0.286 [0.271, 0.301] |
| STREAM goal-free without soft ORCA | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 0.244 [0.234, 0.254] |
| STREAM-goal † | 0.427 [0.388, 0.471] | 0.043 [0.032, 0.055] | 0.029 [0.023, 0.042] | 2.1 [1.4, 2.9] | 0.186 [0.175, 0.196] |
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_nogoal_nofilter | stream_nogoal | mean_speed | 0.001 [-0.001, 0.003] | 0.002 [0.000, 0.004] | 0.001 [-0.001, 0.003] | no |
| stream_nogoal_nofilter | stream_nogoal | w1_speed | -0.001 [-0.003, 0.001] | -0.002 [-0.004, -0.000] | -0.001 [-0.003, 0.001] | no |
| stream_nogoal_nofilter | stream_nogoal | w1_nn | 0.004 [-0.000, 0.007] | 0.002 [-0.003, 0.005] | 0.002 [-0.002, 0.008] | no |
| stream_nogoal_nofilter | stream_nogoal | stall_pct | 0.2 [-0.5, 1.0] | -0.2 [-0.7, 0.4] | -0.1 [-0.6, 0.3] | no |
| stream_nogoal_nofilter | stream_nogoal | diversity_8s | -0.040 [-0.049, -0.030] | -0.039 [-0.049, -0.028] | -0.049 [-0.061, -0.038] | yes (-) |
| stream_nogoal_nofilter | cv | mean_speed | -0.081 [-0.090, -0.071] | -0.071 [-0.079, -0.062] | -0.057 [-0.063, -0.050] | yes (-) |
| stream_nogoal_nofilter | cv | w1_speed | 0.051 [0.022, 0.075] | 0.041 [0.012, 0.064] | 0.027 [0.001, 0.050] | yes (+) |
| stream_nogoal_nofilter | cv | w1_nn | -0.112 [-0.134, -0.089] | -0.120 [-0.141, -0.097] | -0.115 [-0.137, -0.091] | yes (-) |
| stream_nogoal_nofilter | cv | stall_pct | 8.2 [5.2, 11.2] | 4.6 [3.0, 6.3] | 3.0 [1.7, 4.4] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | mean_speed | -0.070 [-0.079, -0.059] | -0.060 [-0.068, -0.051] | -0.046 [-0.053, -0.038] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | w1_speed | 0.041 [0.024, 0.052] | 0.031 [0.015, 0.041] | 0.017 [0.004, 0.026] | yes (+) |
| stream_nogoal_nofilter | sfm_cvgoal | w1_nn | -0.253 [-0.280, -0.226] | -0.261 [-0.287, -0.234] | -0.256 [-0.284, -0.228] | yes (-) |
| stream_nogoal_nofilter | sfm_cvgoal | stall_pct | 7.8 [5.0, 10.7] | 4.2 [2.7, 5.8] | 2.6 [1.4, 4.0] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | mean_speed | -0.068 [-0.078, -0.057] | -0.059 [-0.067, -0.049] | -0.044 [-0.051, -0.037] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | w1_speed | 0.056 [0.027, 0.068] | 0.046 [0.017, 0.057] | 0.032 [0.005, 0.041] | yes (+) |
| stream_nogoal_nofilter | orca_cvgoal | w1_nn | -0.110 [-0.136, -0.084] | -0.118 [-0.142, -0.092] | -0.113 [-0.139, -0.085] | yes (-) |
| stream_nogoal_nofilter | orca_cvgoal | stall_pct | 8.0 [4.9, 10.9] | 4.4 [2.7, 6.1] | 2.8 [1.5, 4.2] | yes (+) |
| stream_nogoal_nofilter | socialvae | mean_speed | -0.041 [-0.053, -0.027] | -0.031 [-0.043, -0.019] | -0.017 [-0.027, -0.004] | yes (-) |
| stream_nogoal_nofilter | socialvae | w1_speed | 0.040 [0.026, 0.051] | 0.030 [0.017, 0.040] | 0.016 [0.004, 0.026] | yes (+) |
| stream_nogoal_nofilter | socialvae | w1_nn | -0.129 [-0.154, -0.103] | -0.137 [-0.160, -0.110] | -0.131 [-0.157, -0.105] | yes (-) |
| stream_nogoal_nofilter | socialvae | stall_pct | -1.8 [-4.1, 0.6] | -5.4 [-6.9, -3.8] | -7.0 [-8.5, -5.3] | no |
| stream_nogoal_nofilter | socialvae | diversity_8s | -2.702 [-2.806, -2.612] | -2.718 [-2.826, -2.624] | -2.701 [-2.804, -2.609] | yes (-) |
| stream_nogoal_nofilter | sfm | mean_speed | -0.048 [-0.057, -0.037] | -0.038 [-0.046, -0.029] | -0.024 [-0.031, -0.015] | yes (-) |
| stream_nogoal_nofilter | sfm | w1_speed | 0.018 [0.005, 0.029] | 0.008 [-0.005, 0.018] | -0.006 [-0.016, 0.003] | no |
| stream_nogoal_nofilter | sfm | w1_nn | -0.204 [-0.232, -0.178] | -0.213 [-0.239, -0.187] | -0.207 [-0.234, -0.181] | yes (-) |
| stream_nogoal_nofilter | sfm | stall_pct | 7.9 [5.0, 10.8] | 4.3 [2.8, 5.9] | 2.7 [1.5, 4.1] | yes (+) |
| stream_nogoal_nofilter | orca | mean_speed | -0.037 [-0.047, -0.025] | -0.027 [-0.036, -0.016] | -0.013 [-0.021, -0.003] | yes (-) |
| stream_nogoal_nofilter | orca | w1_speed | 0.035 [0.023, 0.045] | 0.025 [0.013, 0.034] | 0.011 [0.002, 0.019] | yes (+) |
| stream_nogoal_nofilter | orca | w1_nn | -0.028 [-0.053, -0.005] | -0.036 [-0.060, -0.012] | -0.031 [-0.056, -0.007] | yes (-) |
| stream_nogoal_nofilter | orca | stall_pct | 7.5 [4.5, 10.5] | 3.9 [2.2, 5.6] | 2.3 [1.0, 3.7] | yes (+) |
| stream_goal_nofilter | stream_goal | mean_speed | 0.001 [-0.001, 0.003] | 0.002 [-0.000, 0.006] | -0.001 [-0.003, 0.001] | no |
| stream_goal_nofilter | stream_goal | w1_speed | -0.003 [-0.005, -0.000] | -0.002 [-0.004, -0.001] | 0.001 [-0.002, 0.003] | no |
| stream_goal_nofilter | stream_goal | w1_nn | 0.006 [0.003, 0.009] | 0.007 [0.003, 0.010] | 0.005 [0.002, 0.008] | yes (+) |
| stream_goal_nofilter | stream_goal | stall_pct | -0.4 [-0.7, -0.2] | 0.0 [-0.3, 0.3] | -0.0 [-0.3, 0.2] | no |
| stream_goal_nofilter | stream_goal | diversity_8s | -0.053 [-0.062, -0.044] | -0.049 [-0.056, -0.041] | -0.053 [-0.061, -0.045] | yes (-) |
| stream_goal_nofilter | cv | mean_speed | -0.050 [-0.059, -0.041] | -0.051 [-0.060, -0.042] | -0.058 [-0.067, -0.050] | yes (-) |
| stream_goal_nofilter | cv | w1_speed | 0.023 [0.001, 0.041] | 0.025 [0.002, 0.044] | 0.031 [0.006, 0.052] | yes (+) |
| stream_goal_nofilter | cv | w1_nn | -0.114 [-0.137, -0.090] | -0.111 [-0.135, -0.088] | -0.108 [-0.131, -0.087] | yes (-) |
| stream_goal_nofilter | cv | stall_pct | 1.6 [0.9, 2.5] | 1.7 [0.9, 2.7] | 2.6 [1.8, 3.6] | yes (+) |
| stream_goal_nofilter | sfm | mean_speed | -0.017 [-0.025, -0.008] | -0.018 [-0.026, -0.009] | -0.025 [-0.032, -0.019] | yes (-) |
| stream_goal_nofilter | sfm | w1_speed | -0.011 [-0.016, -0.004] | -0.008 [-0.014, -0.002] | -0.002 [-0.011, 0.006] | no |
| stream_goal_nofilter | sfm | w1_nn | -0.206 [-0.230, -0.182] | -0.203 [-0.228, -0.181] | -0.200 [-0.225, -0.179] | yes (-) |
| stream_goal_nofilter | sfm | stall_pct | 1.3 [0.7, 2.0] | 1.4 [0.7, 2.2] | 2.3 [1.5, 3.3] | yes (+) |
| stream_goal_nofilter | orca | mean_speed | -0.005 [-0.013, 0.002] | -0.007 [-0.014, 0.001] | -0.014 [-0.020, -0.008] | no |
| stream_goal_nofilter | orca | w1_speed | 0.007 [0.001, 0.012] | 0.009 [0.003, 0.014] | 0.015 [0.008, 0.021] | yes (+) |
| stream_goal_nofilter | orca | w1_nn | -0.030 [-0.050, -0.009] | -0.027 [-0.048, -0.008] | -0.024 [-0.045, -0.006] | yes (-) |
| stream_goal_nofilter | orca | stall_pct | 0.9 [0.2, 1.7] | 1.0 [0.1, 2.0] | 1.9 [1.0, 3.0] | yes (+) |
| stream_goal_nofilter | socialvae | mean_speed | -0.010 [-0.022, 0.004] | -0.011 [-0.023, 0.002] | -0.018 [-0.029, -0.007] | no |
| stream_goal_nofilter | socialvae | w1_speed | 0.012 [0.000, 0.022] | 0.014 [0.003, 0.023] | 0.020 [0.009, 0.029] | yes (+) |
| stream_goal_nofilter | socialvae | w1_nn | -0.130 [-0.156, -0.103] | -0.127 [-0.154, -0.101] | -0.125 [-0.150, -0.100] | yes (-) |
| stream_goal_nofilter | socialvae | stall_pct | -8.4 [-9.9, -6.8] | -8.3 [-9.7, -6.7] | -7.4 [-9.1, -5.4] | yes (-) |
| stream_goal_nofilter | socialvae | diversity_8s | -2.820 [-2.926, -2.727] | -2.818 [-2.919, -2.727] | -2.812 [-2.916, -2.719] | yes (-) |
