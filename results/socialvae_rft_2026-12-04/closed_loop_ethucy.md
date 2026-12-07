## Closed loop, ethucy: SocialVAE + closed-loop RFT vs SocialVAE and STREAM

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| Real (replay) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.2 [0.3, 2.1] | 15.6 [11.0, 19.9] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| SocialVAE rolled out (@4) | 0.639 [0.600, 0.679] | 1.134 [1.051, 1.225] | 1.687 [1.552, 1.841] | 2.500 [2.322, 2.698] | 15.8 [12.9, 18.7] | 31.7 [26.6, 36.7] | 38.4 [36.6, 40.5] | 13.1 [10.9, 15.2] |
| SocialVAE + closed-loop RFT (@4) | 0.483 [0.449, 0.518] | 0.882 [0.810, 0.967] | 1.362 [1.236, 1.515] | 1.990 [1.834, 2.174] | 12.3 [9.1, 15.6] | 26.0 [20.8, 31.4] | 44.5 [42.3, 46.8] | 14.9 [11.4, 18.6] |
| SocialVAE + closed-loop RFT (@1) | 0.497 [0.463, 0.531] | 0.930 [0.859, 1.012] | 1.480 [1.359, 1.616] | 2.122 [1.970, 2.299] | 11.1 [9.1, 12.9] | 25.2 [20.8, 29.3] | 43.2 [41.0, 45.7] | 14.3 [10.7, 18.0] |
| STREAM goal-free without soft ORCA | 0.486 [0.453, 0.520] | 0.861 [0.792, 0.939] | 1.305 [1.191, 1.438] | 1.868 [1.713, 2.038] | 6.1 [3.7, 8.9] | 16.5 [11.8, 22.2] | 45.5 [43.4, 47.7] | 17.1 [14.1, 20.0] |
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| socialvae_rft | socialvae | ADE 4.8 s | -0.155 [-0.169, -0.143] | -0.153 [-0.167, -0.139] | -0.159 [-0.172, -0.146] | yes (-) |
| socialvae_rft | socialvae | ADE 8 s | -0.250 [-0.278, -0.224] | -0.246 [-0.274, -0.218] | -0.258 [-0.285, -0.232] | yes (-) |
| socialvae_rft | socialvae | ADE 12 s | -0.321 [-0.372, -0.277] | -0.317 [-0.369, -0.272] | -0.337 [-0.385, -0.294] | yes (-) |
| socialvae_rft | socialvae | contact < 0.2 m @ 8 s | -3.4 [-4.9, -1.9] | -3.8 [-5.1, -2.5] | -3.2 [-4.8, -1.4] | yes (-) |
| socialvae_rft | socialvae | contact < 0.4 m @ 8 s | -5.5 [-7.5, -3.3] | -5.6 [-7.5, -3.4] | -6.0 [-8.0, -3.7] | yes (-) |
| socialvae_rft | socialvae | goal reached | 6.0 [4.7, 7.3] | 5.9 [4.6, 7.3] | 6.4 [5.1, 7.8] | yes (+) |
| socialvae_rft | socialvae | freezing | 1.7 [-0.1, 3.5] | 2.1 [0.1, 4.2] | 1.6 [-0.1, 3.3] | no |
| socialvae_rft_x1 | socialvae | ADE 4.8 s | -0.141 [-0.159, -0.127] | -0.138 [-0.155, -0.123] | -0.146 [-0.163, -0.132] | yes (-) |
| socialvae_rft_x1 | socialvae | ADE 8 s | -0.203 [-0.237, -0.174] | -0.189 [-0.224, -0.158] | -0.220 [-0.252, -0.191] | yes (-) |
| socialvae_rft_x1 | socialvae | ADE 12 s | -0.202 [-0.267, -0.144] | -0.169 [-0.233, -0.111] | -0.252 [-0.313, -0.197] | yes (-) |
| socialvae_rft_x1 | socialvae | contact < 0.2 m @ 8 s | -4.6 [-7.0, -2.2] | -4.6 [-6.5, -2.6] | -4.8 [-6.7, -2.7] | yes (-) |
| socialvae_rft_x1 | socialvae | contact < 0.4 m @ 8 s | -6.6 [-8.8, -3.9] | -5.7 [-7.9, -3.0] | -7.3 [-9.5, -4.6] | yes (-) |
| socialvae_rft_x1 | socialvae | goal reached | 5.2 [3.9, 6.5] | 4.6 [3.3, 6.1] | 4.8 [3.5, 6.2] | yes (+) |
| socialvae_rft_x1 | socialvae | freezing | 1.3 [-0.6, 3.2] | 0.7 [-1.0, 2.5] | 1.5 [-0.7, 3.7] | no |
| socialvae_rft_x1 | socialvae_rft | ADE 4.8 s | 0.014 [0.008, 0.020] | 0.015 [0.010, 0.020] | 0.012 [0.006, 0.018] | yes (+) |
| socialvae_rft_x1 | socialvae_rft | ADE 8 s | 0.048 [0.032, 0.060] | 0.057 [0.042, 0.069] | 0.038 [0.025, 0.048] | yes (+) |
| socialvae_rft_x1 | socialvae_rft | ADE 12 s | 0.119 [0.084, 0.150] | 0.148 [0.115, 0.177] | 0.085 [0.059, 0.107] | yes (+) |
| socialvae_rft_x1 | socialvae_rft | contact < 0.2 m @ 8 s | -1.2 [-3.6, 1.0] | -0.7 [-2.5, 1.0] | -1.7 [-3.9, 0.5] | no |
| socialvae_rft_x1 | socialvae_rft | contact < 0.4 m @ 8 s | -1.0 [-3.5, 1.3] | -0.1 [-2.0, 2.0] | -1.3 [-3.6, 0.8] | no |
| socialvae_rft_x1 | socialvae_rft | goal reached | -0.8 [-1.6, -0.0] | -1.3 [-2.1, -0.4] | -1.6 [-2.4, -0.8] | yes (-) |
| socialvae_rft_x1 | socialvae_rft | freezing | -0.4 [-1.0, 0.2] | -1.3 [-2.1, -0.5] | -0.1 [-1.1, 0.8] | no |
| socialvae_rft | stream_nogoal_nofilter | ADE 4.8 s | -0.003 [-0.017, 0.012] | 0.001 [-0.014, 0.016] | -0.007 [-0.022, 0.008] | no |
| socialvae_rft | stream_nogoal_nofilter | ADE 8 s | 0.026 [-0.003, 0.054] | 0.031 [0.002, 0.062] | 0.008 [-0.021, 0.036] | no |
| socialvae_rft | stream_nogoal_nofilter | ADE 12 s | 0.072 [0.022, 0.121] | 0.073 [0.017, 0.126] | 0.027 [-0.022, 0.072] | no |
| socialvae_rft | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | 6.8 [5.0, 8.6] | 6.8 [5.1, 8.2] | 5.3 [4.0, 6.5] | yes (+) |
| socialvae_rft | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 11.3 [9.6, 12.8] | 10.7 [8.8, 12.6] | 6.4 [5.0, 7.8] | yes (+) |
| socialvae_rft | stream_nogoal_nofilter | goal reached | -0.5 [-2.3, 1.5] | -1.4 [-2.9, 0.2] | -1.1 [-2.5, 0.4] | no |
| socialvae_rft | stream_nogoal_nofilter | freezing | -5.9 [-8.3, -3.2] | -1.2 [-4.1, 2.8] | 0.4 [-2.6, 4.2] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | ADE 4.8 s | 0.012 [-0.005, 0.028] | 0.016 [-0.000, 0.033] | 0.005 [-0.010, 0.021] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | ADE 8 s | 0.073 [0.038, 0.105] | 0.088 [0.050, 0.121] | 0.046 [0.014, 0.075] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | ADE 12 s | 0.191 [0.128, 0.245] | 0.221 [0.148, 0.284] | 0.112 [0.054, 0.160] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | 5.6 [3.0, 7.8] | 6.0 [4.1, 7.9] | 3.6 [1.6, 5.6] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 10.2 [7.2, 12.9] | 10.6 [7.9, 13.4] | 5.1 [2.1, 7.8] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | goal reached | -1.3 [-3.0, 0.6] | -2.6 [-4.2, -1.0] | -2.7 [-4.3, -1.1] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | freezing | -6.3 [-8.7, -3.4] | -2.5 [-5.1, 0.9] | 0.3 [-3.3, 4.8] | no |
| socialvae_rft | stream_goal_nofilter | ADE 4.8 s | 0.072 [0.058, 0.086] | 0.067 [0.053, 0.082] | 0.068 [0.054, 0.082] | yes (+) |
| socialvae_rft | stream_goal_nofilter | ADE 8 s | 0.182 [0.153, 0.210] | 0.177 [0.146, 0.205] | 0.166 [0.138, 0.191] | yes (+) |
| socialvae_rft | stream_goal_nofilter | ADE 12 s | 0.345 [0.297, 0.392] | 0.333 [0.281, 0.381] | 0.315 [0.270, 0.361] | yes (+) |
| socialvae_rft | stream_goal_nofilter | contact < 0.2 m @ 8 s | 3.9 [2.1, 5.4] | 3.9 [2.2, 5.4] | 5.4 [3.2, 7.3] | yes (+) |
| socialvae_rft | stream_goal_nofilter | contact < 0.4 m @ 8 s | 5.8 [3.4, 8.3] | 5.2 [3.2, 7.3] | 6.2 [4.1, 8.4] | yes (+) |
| socialvae_rft | stream_goal_nofilter | goal reached | -42.7 [-45.4, -39.9] | -40.9 [-43.5, -38.2] | -38.2 [-40.6, -35.5] | yes (-) |
| socialvae_rft | stream_goal_nofilter | freezing | 6.6 [2.8, 10.9] | 6.0 [2.1, 10.7] | 1.9 [-1.5, 6.1] | no |
| socialvae_rft_x1 | stream_goal_nofilter | ADE 4.8 s | 0.086 [0.070, 0.101] | 0.082 [0.066, 0.097] | 0.080 [0.065, 0.095] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | ADE 8 s | 0.230 [0.196, 0.260] | 0.233 [0.198, 0.264] | 0.203 [0.172, 0.231] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | ADE 12 s | 0.464 [0.403, 0.514] | 0.481 [0.416, 0.533] | 0.400 [0.348, 0.447] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | contact < 0.2 m @ 8 s | 2.7 [0.3, 4.8] | 3.2 [1.0, 5.2] | 3.7 [1.5, 6.0] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | contact < 0.4 m @ 8 s | 4.7 [2.1, 7.7] | 5.2 [2.8, 7.8] | 4.9 [1.9, 7.7] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | goal reached | -43.6 [-46.2, -40.7] | -42.2 [-44.9, -39.3] | -39.8 [-42.2, -37.2] | yes (-) |
| socialvae_rft_x1 | stream_goal_nofilter | freezing | 6.2 [2.3, 10.6] | 4.7 [1.2, 8.9] | 1.7 [-2.2, 6.5] | no |
| stream_nogoal_nofilter | socialvae | ADE 4.8 s | -0.153 [-0.168, -0.137] | -0.154 [-0.169, -0.138] | -0.151 [-0.168, -0.135] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 8 s | -0.276 [-0.309, -0.245] | -0.277 [-0.308, -0.245] | -0.266 [-0.297, -0.234] | yes (-) |
| stream_nogoal_nofilter | socialvae | ADE 12 s | -0.393 [-0.451, -0.334] | -0.390 [-0.446, -0.329] | -0.364 [-0.417, -0.307] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.2 m @ 8 s | -10.2 [-11.8, -8.4] | -10.6 [-12.1, -8.7] | -8.4 [-10.0, -6.9] | yes (-) |
| stream_nogoal_nofilter | socialvae | contact < 0.4 m @ 8 s | -16.8 [-19.0, -14.3] | -16.3 [-18.5, -13.8] | -12.4 [-14.5, -10.0] | yes (-) |
| stream_nogoal_nofilter | socialvae | goal reached | 6.4 [4.9, 8.0] | 7.3 [6.0, 8.7] | 7.5 [6.3, 8.7] | yes (+) |
| stream_nogoal_nofilter | socialvae | freezing | 7.6 [5.4, 9.7] | 3.2 [0.8, 5.3] | 1.2 [-1.3, 3.2] | no |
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
| SocialVAE rolled out (@4) | 0.422 [0.383, 0.471] | 0.044 [0.026, 0.063] | 0.062 [0.045, 0.083] | 8.4 [5.6, 11.0] | 1.327 [1.288, 1.368] |
| SocialVAE + closed-loop RFT (@4) | 0.410 [0.370, 0.461] | 0.056 [0.038, 0.075] | 0.044 [0.030, 0.065] | 7.9 [5.1, 10.4] | 0.440 [0.421, 0.462] |
| SocialVAE + closed-loop RFT (@1) | 0.425 [0.385, 0.476] | 0.042 [0.025, 0.063] | 0.052 [0.035, 0.072] | 8.1 [4.6, 11.5] | 0.258 [0.247, 0.269] |
| STREAM goal-free without soft ORCA | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 0.244 [0.234, 0.254] |
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| socialvae_rft | socialvae | mean_speed | -0.011 [-0.014, -0.008] | -0.012 [-0.015, -0.009] | -0.014 [-0.016, -0.011] | yes (-) |
| socialvae_rft | socialvae | w1_speed | 0.011 [0.008, 0.014] | 0.012 [0.008, 0.015] | 0.014 [0.011, 0.016] | yes (+) |
| socialvae_rft | socialvae | w1_nn | -0.018 [-0.026, -0.002] | -0.018 [-0.026, -0.003] | -0.018 [-0.026, -0.003] | yes (-) |
| socialvae_rft | socialvae | stall_pct | -0.5 [-1.1, 0.1] | 0.1 [-0.6, 0.8] | -1.1 [-1.7, -0.5] | no |
| socialvae_rft | socialvae | diversity_8s | -0.864 [-0.894, -0.836] | -0.894 [-0.922, -0.865] | -0.903 [-0.932, -0.874] | yes (-) |
| socialvae_rft_x1 | socialvae | mean_speed | 0.001 [-0.003, 0.005] | 0.018 [0.014, 0.023] | -0.010 [-0.014, -0.006] | no |
| socialvae_rft_x1 | socialvae | w1_speed | -0.001 [-0.005, 0.003] | -0.016 [-0.021, -0.005] | 0.010 [0.006, 0.015] | no |
| socialvae_rft_x1 | socialvae | w1_nn | -0.009 [-0.022, 0.001] | -0.008 [-0.019, 0.002] | -0.013 [-0.026, -0.000] | no |
| socialvae_rft_x1 | socialvae | stall_pct | -0.4 [-1.4, 0.6] | -0.7 [-1.4, 0.0] | 0.3 [-0.8, 1.4] | no |
| socialvae_rft_x1 | socialvae | diversity_8s | -1.074 [-1.114, -1.036] | -1.059 [-1.099, -1.021] | -1.076 [-1.116, -1.038] | yes (-) |
| socialvae_rft_x1 | socialvae_rft | mean_speed | 0.012 [0.007, 0.017] | 0.030 [0.025, 0.035] | 0.003 [-0.002, 0.009] | no |
| socialvae_rft_x1 | socialvae_rft | w1_speed | -0.012 [-0.017, -0.007] | -0.028 [-0.034, -0.017] | -0.003 [-0.009, 0.002] | no |
| socialvae_rft_x1 | socialvae_rft | w1_nn | 0.009 [-0.001, 0.014] | 0.010 [0.001, 0.016] | 0.005 [-0.003, 0.011] | no |
| socialvae_rft_x1 | socialvae_rft | stall_pct | 0.1 [-1.4, 1.6] | -0.8 [-2.0, 0.3] | 1.3 [-0.2, 2.9] | no |
| socialvae_rft_x1 | socialvae_rft | diversity_8s | -0.210 [-0.232, -0.191] | -0.165 [-0.186, -0.148] | -0.173 [-0.189, -0.159] | yes (-) |
| socialvae_rft | stream_nogoal_nofilter | mean_speed | 0.011 [0.001, 0.023] | 0.000 [-0.012, 0.014] | -0.016 [-0.029, -0.001] | no |
| socialvae_rft | stream_nogoal_nofilter | w1_speed | -0.011 [-0.023, -0.001] | -0.000 [-0.014, 0.012] | 0.016 [0.000, 0.029] | no |
| socialvae_rft | stream_nogoal_nofilter | w1_nn | 0.010 [0.001, 0.021] | 0.018 [0.009, 0.027] | 0.013 [0.002, 0.024] | yes (+) |
| socialvae_rft | stream_nogoal_nofilter | stall_pct | -0.3 [-3.3, 2.7] | 3.8 [1.1, 7.0] | 4.3 [1.7, 7.0] | no |
| socialvae_rft | stream_nogoal_nofilter | diversity_8s | 0.215 [0.193, 0.238] | 0.201 [0.178, 0.225] | 0.174 [0.155, 0.194] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | mean_speed | 0.023 [0.010, 0.036] | 0.031 [0.017, 0.045] | -0.012 [-0.030, 0.006] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | w1_speed | -0.023 [-0.036, -0.010] | -0.029 [-0.042, -0.013] | 0.012 [-0.006, 0.029] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | w1_nn | 0.019 [0.006, 0.029] | 0.028 [0.015, 0.038] | 0.018 [0.005, 0.029] | yes (+) |
| socialvae_rft_x1 | stream_nogoal_nofilter | stall_pct | -0.2 [-3.9, 4.0] | 3.1 [0.1, 6.5] | 5.6 [2.0, 9.6] | no |
| socialvae_rft_x1 | stream_nogoal_nofilter | diversity_8s | 0.005 [-0.012, 0.022] | 0.036 [0.018, 0.053] | 0.001 [-0.014, 0.017] | no |
| socialvae_rft | stream_goal_nofilter | mean_speed | -0.020 [-0.037, -0.002] | -0.020 [-0.036, -0.003] | -0.014 [-0.028, 0.002] | no |
| socialvae_rft | stream_goal_nofilter | w1_speed | 0.017 [0.001, 0.031] | 0.016 [-0.001, 0.030] | 0.011 [-0.005, 0.026] | no |
| socialvae_rft | stream_goal_nofilter | w1_nn | 0.012 [-0.004, 0.028] | 0.009 [-0.007, 0.026] | 0.006 [-0.008, 0.023] | no |
| socialvae_rft | stream_goal_nofilter | stall_pct | 6.3 [3.6, 8.8] | 6.8 [3.8, 9.9] | 4.7 [1.8, 7.3] | yes (+) |
| socialvae_rft | stream_goal_nofilter | diversity_8s | 0.333 [0.311, 0.358] | 0.300 [0.280, 0.324] | 0.285 [0.267, 0.306] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | mean_speed | -0.008 [-0.027, 0.011] | 0.011 [-0.007, 0.028] | -0.011 [-0.028, 0.008] | no |
| socialvae_rft_x1 | stream_goal_nofilter | w1_speed | 0.005 [-0.012, 0.021] | -0.012 [-0.027, 0.003] | 0.008 [-0.011, 0.025] | no |
| socialvae_rft_x1 | stream_goal_nofilter | w1_nn | 0.020 [0.002, 0.036] | 0.019 [0.001, 0.036] | 0.011 [-0.007, 0.029] | no |
| socialvae_rft_x1 | stream_goal_nofilter | stall_pct | 6.3 [2.9, 10.0] | 6.0 [2.7, 9.4] | 6.0 [2.0, 9.8] | yes (+) |
| socialvae_rft_x1 | stream_goal_nofilter | diversity_8s | 0.123 [0.111, 0.135] | 0.135 [0.122, 0.148] | 0.112 [0.100, 0.126] | yes (+) |
| stream_nogoal_nofilter | socialvae | mean_speed | -0.022 [-0.033, -0.011] | -0.012 [-0.024, -0.001] | 0.002 [-0.013, 0.016] | no |
| stream_nogoal_nofilter | socialvae | w1_speed | 0.022 [0.012, 0.033] | 0.012 [0.001, 0.024] | -0.002 [-0.016, 0.013] | no |
| stream_nogoal_nofilter | socialvae | w1_nn | -0.028 [-0.040, -0.012] | -0.036 [-0.047, -0.021] | -0.031 [-0.043, -0.016] | yes (-) |
| stream_nogoal_nofilter | socialvae | stall_pct | -0.2 [-3.4, 2.8] | -3.7 [-6.6, -1.2] | -5.3 [-8.2, -2.7] | no |
| stream_nogoal_nofilter | socialvae | diversity_8s | -1.079 [-1.118, -1.040] | -1.095 [-1.137, -1.053] | -1.077 [-1.117, -1.039] | yes (-) |
| stream_goal_nofilter | socialvae | mean_speed | 0.009 [-0.007, 0.026] | 0.008 [-0.007, 0.023] | 0.000 [-0.015, 0.015] | no |
| stream_goal_nofilter | socialvae | w1_speed | -0.006 [-0.020, 0.009] | -0.004 [-0.017, 0.011] | 0.002 [-0.012, 0.018] | no |
| stream_goal_nofilter | socialvae | w1_nn | -0.030 [-0.046, -0.011] | -0.027 [-0.044, -0.009] | -0.024 [-0.041, -0.008] | yes (-) |
| stream_goal_nofilter | socialvae | stall_pct | -6.8 [-9.5, -4.0] | -6.7 [-9.4, -3.9] | -5.7 [-8.6, -2.7] | yes (-) |
| stream_goal_nofilter | socialvae | diversity_8s | -1.197 [-1.238, -1.156] | -1.194 [-1.233, -1.156] | -1.188 [-1.228, -1.149] | yes (-) |
