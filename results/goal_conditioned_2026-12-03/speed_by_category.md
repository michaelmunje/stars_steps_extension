## Closed-loop speed by agent category (first 8 s, steps with a recorded position; m/s)

Mean over the steps where the recorded track exists, agents with a full 3.2 s history; v0 = recorded speed over the last observed step; goal = time until the track ends. STREAM rows: mean (sd) over 3 training seeds, each pooling 5 rollouts. Descriptive (no CI).

| Set | Category | Row | agents | simulated | recorded | sim. / rec. | first step sim. | first step rec. |
|---|---|---|---|---|---|---|---|---|
| ethucy | all | real | 5387 | 0.666 | 0.666 | 1.00 | 0.790 | 0.790 |
| ethucy | moving (v0 >= 0.2) | real | 4173 | 0.865 | 0.865 | 1.00 | 1.000 | 1.000 |
| ethucy | moving, goal 4.8-12 s | real | 1432 | 0.984 | 0.984 | 1.00 | 1.020 | 1.020 |
| ethucy | moving, goal <= 4.8 s | real | 1810 | 1.152 | 1.152 | 1.00 | 1.176 | 1.176 |
| ethucy | standing (v0 < 0.2) | real | 1214 | 0.161 | 0.161 | 1.00 | 0.069 | 0.069 |
| ethucy | moving, goal > 12 s | real | 931 | 0.529 | 0.529 | 1.00 | 0.627 | 0.627 |
| ethucy | all | cv | 5387 | 0.676 | 0.666 | 1.01 | 0.791 | 0.790 |
| ethucy | moving (v0 >= 0.2) | cv | 4173 | 0.923 | 0.865 | 1.07 | 1.007 | 1.000 |
| ethucy | moving, goal 4.8-12 s | cv | 1432 | 1.015 | 0.984 | 1.03 | 1.027 | 1.020 |
| ethucy | moving, goal <= 4.8 s | cv | 1810 | 1.170 | 1.152 | 1.02 | 1.175 | 1.176 |
| ethucy | standing (v0 < 0.2) | cv | 1214 | 0.047 | 0.161 | 0.29 | 0.048 | 0.069 |
| ethucy | moving, goal > 12 s | cv | 931 | 0.650 | 0.529 | 1.23 | 0.650 | 0.627 |
| ethucy | all | orca † | 5387 | 0.602 | 0.666 | 0.90 | 0.757 | 0.790 |
| ethucy | moving (v0 >= 0.2) | orca † | 4173 | 0.809 | 0.865 | 0.94 | 0.954 | 1.000 |
| ethucy | moving, goal 4.8-12 s | orca † | 1432 | 0.895 | 0.984 | 0.91 | 0.992 | 1.020 |
| ethucy | moving, goal <= 4.8 s | orca † | 1810 | 1.019 | 1.152 | 0.88 | 1.107 | 1.176 |
| ethucy | standing (v0 < 0.2) | orca † | 1214 | 0.074 | 0.161 | 0.46 | 0.082 | 0.069 |
| ethucy | moving, goal > 12 s | orca † | 931 | 0.566 | 0.529 | 1.07 | 0.597 | 0.627 |
| ethucy | all | straight to goal † | 5387 | 0.608 | 0.666 | 0.91 | 0.785 | 0.790 |
| ethucy | moving (v0 >= 0.2) | straight to goal † | 4173 | 0.819 | 0.865 | 0.95 | 0.990 | 1.000 |
| ethucy | moving, goal 4.8-12 s | straight to goal † | 1432 | 0.894 | 0.984 | 0.91 | 1.014 | 1.020 |
| ethucy | moving, goal <= 4.8 s | straight to goal † | 1810 | 1.043 | 1.152 | 0.91 | 1.145 | 1.176 |
| ethucy | standing (v0 < 0.2) | straight to goal † | 1214 | 0.070 | 0.161 | 0.44 | 0.080 | 0.069 |
| ethucy | moving, goal > 12 s | straight to goal † | 931 | 0.583 | 0.529 | 1.10 | 0.650 | 0.627 |
| ethucy | all | STREAM † | 5387 | 0.597 (0.002) | 0.666 | 0.90 | 0.758 | 0.790 |
| ethucy | moving (v0 >= 0.2) | STREAM † | 4173 | 0.804 (0.005) | 0.865 | 0.93 | 0.961 | 1.000 |
| ethucy | moving, goal 4.8-12 s | STREAM † | 1432 | 0.888 (0.010) | 0.984 | 0.90 | 0.993 | 1.020 |
| ethucy | moving, goal <= 4.8 s | STREAM † | 1810 | 1.034 (0.017) | 1.152 | 0.90 | 1.108 | 1.176 |
| ethucy | standing (v0 < 0.2) | STREAM † | 1214 | 0.069 (0.009) | 0.161 | 0.43 | 0.059 | 0.069 |
| ethucy | moving, goal > 12 s | STREAM † | 931 | 0.552 (0.007) | 0.529 | 1.04 | 0.625 | 0.627 |
| ethucy | all | STREAM goal-free | 5387 | 0.597 (0.012) | 0.666 | 0.90 | 0.758 | 0.790 |
| ethucy | moving (v0 >= 0.2) | STREAM goal-free | 4173 | 0.820 (0.016) | 0.865 | 0.95 | 0.965 | 1.000 |
| ethucy | moving, goal 4.8-12 s | STREAM goal-free | 1432 | 0.902 (0.014) | 0.984 | 0.92 | 0.987 | 1.020 |
| ethucy | moving, goal <= 4.8 s | STREAM goal-free | 1810 | 1.077 (0.012) | 1.152 | 0.93 | 1.120 | 1.176 |
| ethucy | standing (v0 < 0.2) | STREAM goal-free | 1214 | 0.031 (0.004) | 0.161 | 0.19 | 0.049 | 0.069 |
| ethucy | moving, goal > 12 s | STREAM goal-free | 931 | 0.552 (0.020) | 0.529 | 1.04 | 0.628 | 0.627 |
| ethucy | all | STREAM † prog. 3 | 5387 | 0.603 (0.003) | 0.666 | 0.91 | 0.760 | 0.790 |
| ethucy | moving (v0 >= 0.2) | STREAM † prog. 3 | 4173 | 0.809 (0.003) | 0.865 | 0.94 | 0.962 | 1.000 |
| ethucy | moving, goal 4.8-12 s | STREAM † prog. 3 | 1432 | 0.890 (0.003) | 0.984 | 0.90 | 0.995 | 1.020 |
| ethucy | moving, goal <= 4.8 s | STREAM † prog. 3 | 1810 | 1.030 (0.011) | 1.152 | 0.89 | 1.105 | 1.176 |
| ethucy | standing (v0 < 0.2) | STREAM † prog. 3 | 1214 | 0.079 (0.018) | 0.161 | 0.49 | 0.065 | 0.069 |
| ethucy | moving, goal > 12 s | STREAM † prog. 3 | 931 | 0.565 (0.004) | 0.529 | 1.07 | 0.632 | 0.627 |
| ethucy | all | STREAM † gbh | 5387 | 0.562 (0.009) | 0.666 | 0.84 | 0.735 | 0.790 |
| ethucy | moving (v0 >= 0.2) | STREAM † gbh | 4173 | 0.759 (0.007) | 0.865 | 0.88 | 0.933 | 1.000 |
| ethucy | moving, goal 4.8-12 s | STREAM † gbh | 1432 | 0.852 (0.006) | 0.984 | 0.87 | 0.991 | 1.020 |
| ethucy | moving, goal <= 4.8 s | STREAM † gbh | 1810 | 0.908 (0.011) | 1.152 | 0.79 | 1.046 | 1.176 |
| ethucy | standing (v0 < 0.2) | STREAM † gbh | 1214 | 0.060 (0.013) | 0.161 | 0.37 | 0.055 | 0.069 |
| ethucy | moving, goal > 12 s | STREAM † gbh | 931 | 0.543 (0.008) | 0.529 | 1.03 | 0.625 | 0.627 |
| steps | all | real | 8140 | 0.130 | 0.130 | 1.00 | 0.162 | 0.162 |
| steps | standing (v0 < 0.2) | real | 6767 | 0.072 | 0.072 | 1.00 | 0.058 | 0.058 |
| steps | moving (v0 >= 0.2) | real | 1373 | 0.486 | 0.486 | 1.00 | 0.677 | 0.677 |
| steps | moving, goal 4.8-12 s | real | 223 | 0.920 | 0.920 | 1.00 | 0.947 | 0.947 |
| steps | moving, goal <= 4.8 s | real | 344 | 1.109 | 1.109 | 1.00 | 1.102 | 1.102 |
| steps | moving, goal > 12 s | real | 806 | 0.292 | 0.292 | 1.00 | 0.421 | 0.421 |
| steps | all | cv | 8140 | 0.130 | 0.130 | 1.01 | 0.162 | 0.162 |
| steps | standing (v0 < 0.2) | cv | 6767 | 0.043 | 0.072 | 0.61 | 0.044 | 0.058 |
| steps | moving (v0 >= 0.2) | cv | 1373 | 0.665 | 0.486 | 1.37 | 0.748 | 0.677 |
| steps | moving, goal 4.8-12 s | cv | 223 | 0.932 | 0.920 | 1.01 | 0.942 | 0.947 |
| steps | moving, goal <= 4.8 s | cv | 344 | 1.135 | 1.109 | 1.02 | 1.112 | 1.102 |
| steps | moving, goal > 12 s | cv | 806 | 0.534 | 0.292 | 1.83 | 0.538 | 0.421 |
| steps | all | orca † | 8140 | 0.081 | 0.130 | 0.63 | 0.137 | 0.162 |
| steps | standing (v0 < 0.2) | orca † | 6767 | 0.027 | 0.072 | 0.38 | 0.044 | 0.058 |
| steps | moving (v0 >= 0.2) | orca † | 1373 | 0.411 | 0.486 | 0.85 | 0.599 | 0.677 |
| steps | moving, goal 4.8-12 s | orca † | 223 | 0.779 | 0.920 | 0.85 | 0.876 | 0.947 |
| steps | moving, goal <= 4.8 s | orca † | 344 | 0.967 | 1.109 | 0.87 | 1.023 | 1.102 |
| steps | moving, goal > 12 s | orca † | 806 | 0.243 | 0.292 | 0.83 | 0.340 | 0.421 |
| steps | all | straight to goal † | 8140 | 0.081 | 0.130 | 0.63 | 0.139 | 0.162 |
| steps | standing (v0 < 0.2) | straight to goal † | 6767 | 0.026 | 0.072 | 0.37 | 0.037 | 0.058 |
| steps | moving (v0 >= 0.2) | straight to goal † | 1373 | 0.419 | 0.486 | 0.86 | 0.647 | 0.677 |
| steps | moving, goal 4.8-12 s | straight to goal † | 223 | 0.787 | 0.920 | 0.85 | 0.906 | 0.947 |
| steps | moving, goal <= 4.8 s | straight to goal † | 344 | 1.011 | 1.109 | 0.91 | 1.059 | 1.102 |
| steps | moving, goal > 12 s | straight to goal † | 806 | 0.247 | 0.292 | 0.84 | 0.398 | 0.421 |
| steps | all | STREAM † | 8140 | 0.065 (0.006) | 0.130 | 0.50 | 0.130 | 0.162 |
| steps | standing (v0 < 0.2) | STREAM † | 6767 | 0.016 (0.006) | 0.072 | 0.22 | 0.032 | 0.058 |
| steps | moving (v0 >= 0.2) | STREAM † | 1373 | 0.368 (0.006) | 0.486 | 0.76 | 0.613 | 0.677 |
| steps | moving, goal 4.8-12 s | STREAM † | 223 | 0.775 (0.009) | 0.920 | 0.84 | 0.927 | 0.947 |
| steps | moving, goal <= 4.8 s | STREAM † | 344 | 0.995 (0.013) | 1.109 | 0.90 | 1.045 | 1.102 |
| steps | moving, goal > 12 s | STREAM † | 806 | 0.181 (0.005) | 0.292 | 0.62 | 0.340 | 0.421 |
| steps | all | STREAM goal-free | 8140 | 0.063 (0.001) | 0.130 | 0.49 | 0.125 | 0.162 |
| steps | standing (v0 < 0.2) | STREAM goal-free | 6767 | 0.010 (0.002) | 0.072 | 0.14 | 0.027 | 0.058 |
| steps | moving (v0 >= 0.2) | STREAM goal-free | 1373 | 0.391 (0.011) | 0.486 | 0.80 | 0.612 | 0.677 |
| steps | moving, goal 4.8-12 s | STREAM goal-free | 223 | 0.780 (0.019) | 0.920 | 0.85 | 0.916 | 0.947 |
| steps | moving, goal <= 4.8 s | STREAM goal-free | 344 | 1.022 (0.007) | 1.109 | 0.92 | 1.046 | 1.102 |
| steps | moving, goal > 12 s | STREAM goal-free | 806 | 0.207 (0.010) | 0.292 | 0.71 | 0.342 | 0.421 |
| steps | all | STREAM † prog. 3 | 8140 | 0.069 (0.007) | 0.130 | 0.53 | 0.130 | 0.162 |
| steps | standing (v0 < 0.2) | STREAM † prog. 3 | 6767 | 0.019 (0.007) | 0.072 | 0.27 | 0.032 | 0.058 |
| steps | moving (v0 >= 0.2) | STREAM † prog. 3 | 1373 | 0.376 (0.006) | 0.486 | 0.77 | 0.614 | 0.677 |
| steps | moving, goal 4.8-12 s | STREAM † prog. 3 | 223 | 0.779 (0.004) | 0.920 | 0.85 | 0.932 | 0.947 |
| steps | moving, goal <= 4.8 s | STREAM † prog. 3 | 344 | 0.994 (0.004) | 1.109 | 0.90 | 1.046 | 1.102 |
| steps | moving, goal > 12 s | STREAM † prog. 3 | 806 | 0.191 (0.008) | 0.292 | 0.65 | 0.341 | 0.421 |
| steps | all | STREAM † gbh | 8140 | 0.058 (0.002) | 0.130 | 0.45 | 0.123 | 0.162 |
| steps | standing (v0 < 0.2) | STREAM † gbh | 6767 | 0.011 (0.001) | 0.072 | 0.15 | 0.027 | 0.058 |
| steps | moving (v0 >= 0.2) | STREAM † gbh | 1373 | 0.348 (0.003) | 0.486 | 0.72 | 0.599 | 0.677 |
| steps | moving, goal 4.8-12 s | STREAM † gbh | 223 | 0.740 (0.005) | 0.920 | 0.80 | 0.923 | 0.947 |
| steps | moving, goal <= 4.8 s | STREAM † gbh | 344 | 0.877 (0.008) | 1.109 | 0.79 | 0.987 | 1.102 |
| steps | moving, goal > 12 s | STREAM † gbh | 806 | 0.178 (0.002) | 0.292 | 0.61 | 0.343 | 0.421 |
