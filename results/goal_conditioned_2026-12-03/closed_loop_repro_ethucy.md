## Noise floor: identical re-run of STREAM † seed 1

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) |
|---|---|---|---|---|---|---|---|---|
| STREAM-goal † without soft ORCA | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 1.364 [1.237, 1.507] | 8.0 [5.5, 10.7] | 20.2 [15.5, 25.5] | 85.1 [82.8, 87.1] | 10.1 [7.9, 12.5] |
| STREAM † without soft ORCA (identical re-run) | 0.411 [0.383, 0.441] | 0.701 [0.640, 0.770] | 1.021 [0.917, 1.145] | 1.345 [1.223, 1.482] | 8.6 [6.1, 11.3] | 20.4 [15.4, 25.7] | 87.1 [84.7, 89.1] | 8.2 [6.1, 10.7] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_nofilter_repro | stream_goal_nofilter | ADE 4.8 s | 0.000 [-0.000, 0.000] | no |
| stream_goal_nofilter_repro | stream_goal_nofilter | ADE 8 s | -0.000 [-0.000, 0.000] | no |
| stream_goal_nofilter_repro | stream_goal_nofilter | ADE 12 s | -0.000 [-0.000, 0.000] | no |
| stream_goal_nofilter_repro | stream_goal_nofilter | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | no |
| stream_goal_nofilter_repro | stream_goal_nofilter | contact < 0.4 m @ 8 s | 0.0 [0.0, 0.0] | no |
| stream_goal_nofilter_repro | stream_goal_nofilter | goal reached | -0.0 [-0.1, -0.0] | no |
| stream_goal_nofilter_repro | stream_goal_nofilter | freezing | -0.0 [-0.1, 0.0] | no |
