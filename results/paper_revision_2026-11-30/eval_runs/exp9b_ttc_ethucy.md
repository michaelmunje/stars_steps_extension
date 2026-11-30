## Experiment 9b: TTC-gated soft ORCA on ETH/UCY

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) | modified agent-steps (%) |
|---|---|---|---|---|---|---|---|---|---|
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | n/a |
| STREAM-goal † (identical re-run) | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | 10.94 [9.26, 12.70] |
| STREAM-goal †, TTC-gated soft ORCA (T = 1.0 s) | 0.420 [0.391, 0.452] | 0.721 [0.658, 0.792] | 1.051 [0.945, 1.177] | 1.399 [1.270, 1.544] | 0.0 [0.0, 0.0] | 19.1 [14.5, 24.2] | 84.9 [82.7, 86.9] | 10.1 [8.0, 12.4] | 12.20 [10.49, 14.04] |
| STREAM-goal †, TTC-gated soft ORCA (T = 1.5 s) | 0.421 [0.391, 0.453] | 0.719 [0.656, 0.790] | 1.047 [0.941, 1.173] | 1.395 [1.265, 1.538] | 0.0 [0.0, 0.0] | 19.5 [14.7, 24.8] | 84.7 [82.6, 86.8] | 10.1 [8.0, 12.5] | 13.34 [11.54, 15.25] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_rerun | stream_goal | ADE 4.8 s | 0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | no |
| stream_goal_rerun | stream_goal | ADE 8 s | 0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | no |
| stream_goal_rerun | stream_goal | ADE 12 s | -0.000 [-0.000, 0.000] | 0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | no |
| stream_goal_rerun | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_rerun | stream_goal | contact < 0.4 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_rerun | stream_goal | goal reached | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_goal_rerun | stream_goal | freezing | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | no |
| stream_goal_ttc10 | stream_goal_rerun | ADE 4.8 s | 0.001 [-0.001, 0.003] | 0.001 [-0.001, 0.003] | 0.002 [-0.001, 0.004] | no |
| stream_goal_ttc10 | stream_goal_rerun | ADE 8 s | 0.002 [-0.001, 0.006] | 0.003 [-0.001, 0.007] | 0.003 [-0.001, 0.008] | no |
| stream_goal_ttc10 | stream_goal_rerun | ADE 12 s | 0.001 [-0.003, 0.005] | 0.004 [-0.003, 0.012] | 0.005 [0.000, 0.011] | no |
| stream_goal_ttc10 | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc10 | stream_goal_rerun | contact < 0.4 m @ 8 s | -0.7 [-1.3, -0.1] | -0.7 [-1.4, -0.1] | -0.8 [-1.7, -0.0] | yes (-) |
| stream_goal_ttc10 | stream_goal_rerun | goal reached | -0.1 [-0.4, 0.1] | 0.1 [-0.1, 0.4] | -0.1 [-0.5, 0.1] | no |
| stream_goal_ttc10 | stream_goal_rerun | freezing | 0.0 [-0.2, 0.3] | 0.1 [-0.2, 0.4] | 0.2 [-0.1, 0.4] | no |
| stream_goal_ttc10 | stream_goal_rerun | modified agent-steps | 1.20 [0.98, 1.39] | 1.33 [1.07, 1.57] | 1.27 [1.03, 1.49] | yes (+) |
| stream_goal_ttc15 | stream_goal_rerun | ADE 4.8 s | 0.001 [-0.002, 0.003] | 0.002 [-0.001, 0.004] | 0.003 [0.000, 0.005] | no |
| stream_goal_ttc15 | stream_goal_rerun | ADE 8 s | 0.001 [-0.003, 0.005] | 0.001 [-0.003, 0.005] | 0.003 [-0.002, 0.008] | no |
| stream_goal_ttc15 | stream_goal_rerun | ADE 12 s | -0.004 [-0.010, 0.003] | -0.001 [-0.009, 0.008] | 0.003 [-0.004, 0.012] | no |
| stream_goal_ttc15 | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc15 | stream_goal_rerun | contact < 0.4 m @ 8 s | -0.7 [-1.2, -0.1] | -0.2 [-0.7, 0.3] | -0.2 [-0.9, 0.6] | no |
| stream_goal_ttc15 | stream_goal_rerun | goal reached | -0.2 [-0.4, 0.0] | -0.1 [-0.4, 0.2] | -0.2 [-0.6, 0.1] | no |
| stream_goal_ttc15 | stream_goal_rerun | freezing | 0.1 [-0.1, 0.3] | 0.1 [-0.2, 0.4] | 0.1 [-0.2, 0.4] | no |
| stream_goal_ttc15 | stream_goal_rerun | modified agent-steps | 2.32 [2.05, 2.60] | 2.48 [2.19, 2.75] | 2.43 [2.13, 2.71] | yes (+) |
| stream_goal_ttc10 | stream_goal | ADE 4.8 s | 0.001 [-0.001, 0.003] | 0.001 [-0.001, 0.003] | 0.002 [-0.001, 0.004] | no |
| stream_goal_ttc10 | stream_goal | ADE 8 s | 0.002 [-0.001, 0.006] | 0.003 [-0.001, 0.007] | 0.003 [-0.001, 0.008] | no |
| stream_goal_ttc10 | stream_goal | ADE 12 s | 0.001 [-0.003, 0.005] | 0.004 [-0.003, 0.012] | 0.005 [0.000, 0.011] | no |
| stream_goal_ttc10 | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc10 | stream_goal | contact < 0.4 m @ 8 s | -0.7 [-1.3, -0.1] | -0.7 [-1.4, -0.1] | -0.8 [-1.7, -0.0] | yes (-) |
| stream_goal_ttc10 | stream_goal | goal reached | -0.1 [-0.4, 0.1] | 0.1 [-0.1, 0.4] | -0.1 [-0.4, 0.2] | no |
| stream_goal_ttc10 | stream_goal | freezing | 0.0 [-0.2, 0.3] | 0.1 [-0.2, 0.4] | 0.1 [-0.1, 0.4] | no |
| stream_goal_ttc15 | stream_goal | ADE 4.8 s | 0.001 [-0.002, 0.003] | 0.002 [-0.001, 0.004] | 0.003 [0.000, 0.005] | no |
| stream_goal_ttc15 | stream_goal | ADE 8 s | 0.001 [-0.003, 0.005] | 0.001 [-0.003, 0.005] | 0.003 [-0.002, 0.008] | no |
| stream_goal_ttc15 | stream_goal | ADE 12 s | -0.004 [-0.010, 0.003] | -0.001 [-0.009, 0.008] | 0.003 [-0.004, 0.012] | no |
| stream_goal_ttc15 | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_ttc15 | stream_goal | contact < 0.4 m @ 8 s | -0.7 [-1.2, -0.1] | -0.2 [-0.7, 0.3] | -0.2 [-0.9, 0.6] | no |
| stream_goal_ttc15 | stream_goal | goal reached | -0.2 [-0.4, 0.1] | -0.1 [-0.4, 0.2] | -0.2 [-0.6, 0.1] | no |
| stream_goal_ttc15 | stream_goal | freezing | 0.1 [-0.2, 0.3] | 0.2 [-0.2, 0.5] | 0.1 [-0.3, 0.4] | no |
