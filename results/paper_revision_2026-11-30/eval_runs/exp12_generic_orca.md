## Experiment 12: generic ORCA parameters in the filter

549 ethucy windows; STREAM rows: 3 training seeds x 5 rollout seeds (pooled = mean of per-seed expectations); 95% CI = paired stratified block bootstrap (blocks of 50 steps, 2,000 reps).

| Row | ADE 4.8 s (m) | ADE 8 s (m) | ADE 12 s (m) | FDE 8 s (m) | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | goal reached (%) | freezing (%) | modified agent-steps (%) |
|---|---|---|---|---|---|---|---|---|---|
| STREAM-goal † | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | n/a |
| STREAM-goal † (identical re-run) | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.536] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 86.9] | 10.0 [7.9, 12.3] | 10.94 [9.26, 12.70] |
| STREAM-goal †, soft ORCA with published ORCA parameters (r = 0.15 m) | 0.419 [0.390, 0.450] | 0.718 [0.655, 0.789] | 1.047 [0.941, 1.175] | 1.392 [1.263, 1.535] | 0.0 [0.0, 0.0] | 19.8 [15.2, 25.1] | 84.9 [82.7, 87.0] | 10.0 [7.9, 12.3] | 10.93 [9.25, 12.70] |
| STREAM-goal †, soft ORCA with published ORCA parameters (r = 0.3 m) | 0.452 [0.422, 0.486] | 0.768 [0.700, 0.843] | 1.106 [0.990, 1.242] | 1.480 [1.344, 1.631] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 80.6 [78.4, 82.7] | 9.8 [7.6, 12.3] | 2.47 [2.10, 2.91] |

Paired differences a - b per training seed (b without seeds = the same baseline for each seed); claim = CI excludes 0 with the same sign in all 3 seeds. Units: m (ADE / FDE), percentage points (rates).

| a | b | Metric | seed 1 | seed 2 | seed 3 | claim |
|---|---|---|---|---|---|---|
| stream_goal_orcapub | stream_goal_rerun | ADE 4.8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | -0.000 [-0.000, 0.000] | no |
| stream_goal_orcapub | stream_goal_rerun | ADE 8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal_rerun | ADE 12 s | 0.000 [-0.000, 0.001] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | contact < 0.4 m @ 8 s | 0.0 [0.0, 0.0] | -0.1 [-0.2, -0.0] | -0.1 [-0.2, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | goal reached | -0.0 [-0.1, 0.1] | 0.0 [-0.0, 0.1] | -0.0 [-0.1, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | freezing | -0.0 [-0.0, 0.0] | -0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal_rerun | modified agent-steps | -0.01 [-0.05, 0.04] | -0.02 [-0.07, 0.02] | 0.01 [-0.02, 0.05] | no |
| stream_goal_orcagen | stream_goal_rerun | ADE 4.8 s | 0.032 [0.023, 0.041] | 0.031 [0.021, 0.041] | 0.036 [0.025, 0.046] | yes (+) |
| stream_goal_orcagen | stream_goal_rerun | ADE 8 s | 0.049 [0.033, 0.064] | 0.047 [0.032, 0.062] | 0.053 [0.038, 0.068] | yes (+) |
| stream_goal_orcagen | stream_goal_rerun | ADE 12 s | 0.057 [0.032, 0.085] | 0.056 [0.031, 0.082] | 0.063 [0.039, 0.086] | yes (+) |
| stream_goal_orcagen | stream_goal_rerun | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcagen | stream_goal_rerun | contact < 0.4 m @ 8 s | -19.5 [-24.6, -14.8] | -20.6 [-25.4, -15.9] | -19.5 [-25.1, -14.8] | yes (-) |
| stream_goal_orcagen | stream_goal_rerun | goal reached | -4.1 [-4.8, -3.4] | -4.5 [-5.3, -3.6] | -4.4 [-5.0, -3.7] | yes (-) |
| stream_goal_orcagen | stream_goal_rerun | freezing | -0.3 [-0.9, 0.3] | -0.2 [-0.9, 0.6] | 0.1 [-0.6, 0.7] | no |
| stream_goal_orcagen | stream_goal_rerun | modified agent-steps | -7.21 [-8.46, -6.01] | -8.81 [-10.24, -7.46] | -9.37 [-10.81, -7.94] | yes (-) |
| stream_goal_orcapub | stream_goal | ADE 4.8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | -0.000 [-0.000, 0.000] | no |
| stream_goal_orcapub | stream_goal | ADE 8 s | -0.000 [-0.000, 0.000] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal | ADE 12 s | 0.000 [-0.000, 0.001] | -0.000 [-0.000, 0.000] | -0.000 [-0.000, -0.000] | no |
| stream_goal_orcapub | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal | contact < 0.4 m @ 8 s | 0.0 [0.0, 0.0] | -0.1 [-0.2, -0.0] | -0.1 [-0.2, 0.0] | no |
| stream_goal_orcapub | stream_goal | goal reached | 0.0 [-0.0, 0.1] | 0.0 [-0.0, 0.1] | -0.0 [-0.0, 0.0] | no |
| stream_goal_orcapub | stream_goal | freezing | -0.0 [-0.1, 0.0] | 0.0 [-0.0, 0.0] | 0.0 [-0.0, 0.0] | no |
| stream_goal_orcagen | stream_goal | ADE 4.8 s | 0.032 [0.023, 0.041] | 0.031 [0.021, 0.041] | 0.036 [0.025, 0.046] | yes (+) |
| stream_goal_orcagen | stream_goal | ADE 8 s | 0.049 [0.033, 0.064] | 0.047 [0.032, 0.062] | 0.053 [0.038, 0.068] | yes (+) |
| stream_goal_orcagen | stream_goal | ADE 12 s | 0.057 [0.032, 0.085] | 0.056 [0.031, 0.082] | 0.063 [0.039, 0.086] | yes (+) |
| stream_goal_orcagen | stream_goal | contact < 0.2 m @ 8 s | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | no |
| stream_goal_orcagen | stream_goal | contact < 0.4 m @ 8 s | -19.5 [-24.6, -14.8] | -20.6 [-25.4, -15.9] | -19.5 [-25.1, -14.8] | yes (-) |
| stream_goal_orcagen | stream_goal | goal reached | -4.1 [-4.7, -3.3] | -4.5 [-5.3, -3.7] | -4.4 [-5.0, -3.7] | yes (-) |
| stream_goal_orcagen | stream_goal | freezing | -0.3 [-1.0, 0.3] | -0.1 [-0.9, 0.7] | 0.0 [-0.6, 0.7] | no |
