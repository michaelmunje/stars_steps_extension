## Experiment 10: i.i.d. latent (rho = 0) vs AR(1) rho = 0.8, no filter

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |
| STREAM-goal † without soft ORCA, i.i.d. latent (rho = 0) | 0.413 [0.384, 0.444] | 0.706 [0.644, 0.775] | 1.030 [0.925, 1.155] | 1.362 [1.235, 1.504] | 7.9 [5.4, 10.7] | 20.2 [15.4, 25.3] | 85.2 [82.9, 87.2] | 9.8 [7.6, 12.1] |
| STREAM goal-free without soft ORCA | 0.486 [0.453, 0.520] | 0.861 [0.792, 0.939] | 1.305 [1.191, 1.438] | 1.868 [1.713, 2.038] | 6.1 [3.7, 8.9] | 16.5 [11.8, 22.2] | 45.5 [43.4, 47.7] | 17.1 [14.1, 20.0] |
| STREAM goal-free without soft ORCA, i.i.d. latent (rho = 0) | 0.485 [0.453, 0.519] | 0.859 [0.790, 0.938] | 1.303 [1.189, 1.437] | 1.865 [1.710, 2.035] | 6.0 [3.7, 8.9] | 16.6 [11.9, 22.3] | 45.6 [43.5, 47.9] | 16.7 [13.8, 19.5] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter_iid | stream_goal_nofilter | ADE 4.8 s | -0.000 [-0.001, 0.000] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.001] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | ADE 8 s | -0.000 [-0.001, 0.001] | -0.002 [-0.003, -0.001] | -0.002 [-0.003, -0.001] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | ADE 12 s | 0.001 [-0.002, 0.003] | -0.002 [-0.004, 0.001] | -0.003 [-0.005, -0.000] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | contact < 0.2 m @ 8 s | -0.1 [-0.7, 0.5] | -0.2 [-0.6, 0.2] | 0.1 [-0.3, 0.5] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | contact < 0.4 m @ 8 s | -0.2 [-0.5, 0.2] | -0.2 [-0.7, 0.2] | 0.1 [-0.2, 0.5] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | goal reached | 0.2 [-0.0, 0.3] | -0.0 [-0.2, 0.1] | 0.1 [-0.0, 0.3] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | freezing | -0.4 [-0.7, -0.2] | -0.1 [-0.2, 0.1] | -0.4 [-0.7, -0.2] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | ADE 4.8 s | -0.001 [-0.001, -0.000] | -0.000 [-0.001, 0.000] | -0.001 [-0.001, -0.000] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | ADE 8 s | -0.001 [-0.002, -0.000] | -0.001 [-0.002, 0.000] | -0.002 [-0.003, -0.001] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | ADE 12 s | -0.001 [-0.004, 0.001] | -0.001 [-0.004, 0.001] | -0.002 [-0.005, 0.000] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | contact < 0.2 m @ 8 s | -0.1 [-0.4, 0.2] | -0.2 [-0.6, 0.1] | 0.1 [-0.3, 0.5] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | contact < 0.4 m @ 8 s | 0.2 [-0.2, 0.6] | 0.0 [-0.3, 0.3] | 0.0 [-0.4, 0.4] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | goal reached | 0.1 [-0.1, 0.4] | -0.1 [-0.3, 0.2] | 0.3 [0.0, 0.5] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | freezing | -0.8 [-1.1, -0.5] | -0.2 [-0.4, -0.0] | -0.3 [-0.5, -0.2] | yes (-) |

Realism (first 8 s; definitions as experiment 11; STREAM rows = mean of the 3 training seeds):

| Row | mean speed (m/s) | W1 speed (m/s) | W1 NN dist. (m) | stall (%) | diversity @ 8 s (m) |
|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.428 [0.388, 0.472] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.048] | 2.0 [1.3, 2.8] | 0.134 [0.128, 0.140] |
| STREAM-goal † without soft ORCA, i.i.d. latent (rho = 0) | 0.429 [0.389, 0.473] | 0.041 [0.031, 0.054] | 0.035 [0.029, 0.047] | 1.8 [1.1, 2.6] | 0.096 [0.092, 0.100] |
| STREAM goal-free without soft ORCA | 0.411 [0.371, 0.458] | 0.055 [0.040, 0.070] | 0.030 [0.019, 0.048] | 5.3 [3.4, 7.2] | 0.244 [0.234, 0.254] |
| STREAM goal-free without soft ORCA, i.i.d. latent (rho = 0) | 0.412 [0.372, 0.459] | 0.054 [0.039, 0.069] | 0.031 [0.019, 0.048] | 5.0 [3.2, 6.8] | 0.162 [0.155, 0.169] |

Paired realism differences a - b (same bootstrap draws, per training seed):

| a | b | Quantity | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter_iid | stream_goal_nofilter | mean_speed | 0.002 [0.001, 0.002] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | yes (+) |
| stream_goal_nofilter_iid | stream_goal_nofilter | w1_speed | 0.000 [-0.002, 0.001] | 0.000 [-0.001, 0.001] | -0.001 [-0.001, -0.000] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | w1_nn | -0.001 [-0.001, 0.000] | 0.000 [-0.001, 0.001] | -0.000 [-0.001, 0.001] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | stall_pct | -0.0 [-0.2, 0.2] | -0.4 [-0.7, -0.1] | -0.2 [-0.5, 0.0] | no |
| stream_goal_nofilter_iid | stream_goal_nofilter | diversity_8s | -0.036 [-0.040, -0.031] | -0.038 [-0.042, -0.033] | -0.041 [-0.044, -0.038] | yes (-) |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | mean_speed | 0.002 [0.001, 0.002] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | yes (+) |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | w1_speed | -0.002 [-0.002, -0.001] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | yes (-) |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | w1_nn | 0.001 [-0.001, 0.001] | 0.000 [-0.001, 0.001] | -0.000 [-0.001, 0.001] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | stall_pct | -0.4 [-0.9, -0.0] | -0.2 [-0.5, 0.0] | -0.2 [-0.5, 0.1] | no |
| stream_nogoal_nofilter_iid | stream_nogoal_nofilter | diversity_8s | -0.082 [-0.088, -0.076] | -0.075 [-0.082, -0.069] | -0.088 [-0.095, -0.082] | yes (-) |
