### Closed loop per sampling family (3 model seeds x 5 rollout seeds; 95% block-bootstrap CI)

| family | ADE 4.8 s | ADE 8 s | ADE 12 s | FDE 12 s | contact < 0.2 m (8 s) | agents in collision (8 s) | ADE 8 s per model seed |
|---|---|---|---|---|---|---|---|
| Deterministic GRU + RFT | 0.549 [0.519, 0.578] | 1.048 [0.976, 1.118] | 1.713 [1.573, 1.841] | 3.83 | 11.0% | 31.0% | 1.020 1.059 1.063 |
| Deep ensemble M=5 + RFT | 0.520 [0.489, 0.551] | 0.986 [0.915, 1.059] | 1.615 [1.486, 1.733] | 3.67 | 8.1% | 27.3% | 1.013 0.977 0.968 |
| Multi-hypothesis K=6 + RFT | 0.535 [0.504, 0.564] | 1.016 [0.936, 1.092] | 1.649 [1.498, 1.778] | 3.70 | 11.9% | 34.2% | 0.949 0.983 1.117 |
| CVAE KL 0.03 + RFT | 0.506 [0.478, 0.535] | 0.973 [0.901, 1.045] | 1.600 [1.461, 1.722] | 3.67 | 10.4% | 31.0% | 1.001 0.910 1.007 |
| Constant velocity | 0.497 [0.463, 0.536] | 0.907 [0.835, 0.987] | 1.428 [1.308, 1.553] | 3.27 | 14.6% | 38.4% | 0.907 |

### Paired differences (a - b), 95% block-bootstrap CI (* = excludes 0)

| a - b | ADE 4.8 s | ADE 8 s | ADE 12 s | contact < 0.2 m (8 s) |
|---|---|---|---|---|
| CVAE KL 0.03 + RFT − Deterministic GRU + RFT | -0.042 [-0.051, -0.034] * | -0.075 [-0.092, -0.057] * | -0.113 [-0.148, -0.079] * | -0.006 [-0.014, 0.002] |
| Deep ensemble M=5 + RFT − CVAE KL 0.03 + RFT | 0.013 [0.006, 0.021] * | 0.014 [-0.005, 0.035] | 0.015 [-0.023, 0.058] | -0.023 [-0.030, -0.015] * |
| Deep ensemble M=5 + RFT − Deterministic GRU + RFT | -0.029 [-0.036, -0.022] * | -0.061 [-0.078, -0.044] * | -0.098 [-0.131, -0.063] * | -0.029 [-0.036, -0.021] * |
| Multi-hypothesis K=6 + RFT − CVAE KL 0.03 + RFT | 0.029 [0.023, 0.034] * | 0.044 [0.027, 0.061] * | 0.049 [0.012, 0.083] * | 0.015 [0.008, 0.023] * |
| Multi-hypothesis K=6 + RFT − Deterministic GRU + RFT | -0.014 [-0.021, -0.007] * | -0.031 [-0.052, -0.014] * | -0.063 [-0.112, -0.022] * | 0.010 [-0.002, 0.021] |

### Realism at 8 s (Wasserstein-1 to the recorded distributions; mean ± std over model seeds)

| family | mean speed (GT 0.466 m/s) | W1 speed | W1 accel | W1 turning (deg/s) | W1 NN distance |
|---|---|---|---|---|---|
| Deterministic GRU + RFT | 0.534 ± 0.015 | 0.085 ± 0.005 | 0.136 ± 0.004 | 9.191 ± 0.485 | 0.036 ± 0.013 |
| Deep ensemble M=5 + RFT | 0.524 ± 0.013 | 0.074 ± 0.016 | 0.137 ± 0.003 | 9.046 ± 0.035 | 0.034 ± 0.002 |
| Multi-hypothesis K=6 + RFT | 0.524 ± 0.043 | 0.069 ± 0.041 | 0.133 ± 0.011 | 9.759 ± 0.149 | 0.057 ± 0.009 |
| CVAE KL 0.03 + RFT | 0.519 ± 0.045 | 0.087 ± 0.025 | 0.143 ± 0.003 | 10.149 ± 0.415 | 0.048 ± 0.005 |
| Constant velocity | 0.481 | 0.017 | 0.171 | 13.167 | 0.146 |
