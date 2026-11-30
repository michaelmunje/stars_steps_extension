## Experiment 10 (reference, with soft ORCA): i.i.d. latent vs rho = 0.8

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) | modified agent-steps (%) |
|---|---|---|---|---|---|---|---|---|---|
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | n/a |
| STREAM-goal †, i.i.d. latent (rho = 0) | 0.418 [0.389, 0.450] | 0.716 [0.653, 0.787] | 1.045 [0.938, 1.172] | 1.388 [1.259, 1.531] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.0] | 85.0 [82.8, 87.0] | 9.7 [7.7, 12.1] | 11.01 [9.30, 12.81] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_iid | stream_goal | ADE 4.8 s | -0.000 [-0.001, 0.001] | -0.001 [-0.002, -0.000] | -0.001 [-0.002, -0.001] | no |
| stream_goal_iid | stream_goal | ADE 8 s | -0.000 [-0.002, 0.001] | -0.002 [-0.004, -0.000] | -0.002 [-0.004, -0.001] | no |
| stream_goal_iid | stream_goal | ADE 12 s | -0.001 [-0.004, 0.003] | -0.003 [-0.006, 0.000] | -0.004 [-0.008, -0.000] | no |
| stream_goal_iid | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_iid | stream_goal | contact < 0.4 m @ 8 s | -0.2 [-0.6, 0.2] | -0.0 [-0.4, 0.4] | 0.0 [-0.5, 0.4] | no |
| stream_goal_iid | stream_goal | goal reached | 0.2 [-0.0, 0.5] | -0.0 [-0.2, 0.2] | 0.0 [-0.2, 0.3] | no |
| stream_goal_iid | stream_goal | freezing | -0.3 [-0.6, -0.0] | 0.1 [-0.1, 0.3] | -0.4 [-0.6, -0.3] | no |
