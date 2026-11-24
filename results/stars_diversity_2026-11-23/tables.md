### Open loop at 4.8 s (5-scene mean, mean ± std over seeds / ensemble realisations)

| row | seeds | single-sample ADE | single-sample FDE | most-likely ADE | KDE NLL | collisions @0.2 m | sample spread (m) | minADE20 |
|---|---|---|---|---|---|---|---|---|
| Deterministic GRU (base) | 3 | 0.463 ± 0.005 | 0.974 ± 0.011 | 0.463 ± 0.005 | – | 0.050 ± 0.001 | 0.000 ± 0.000 | 0.463 ± 0.005 |
| CVAE KL 0.08 (B', 60 ep) | 3 | 0.576 ± 0.007 | 1.225 ± 0.015 | 0.462 ± 0.005 | 3.44 ± 0.32 | 0.037 ± 0.001 | 0.738 ± 0.030 | 0.239 ± 0.003 |
| CVAE KL 0.08 (20 ep) | 1 | 0.586 | 1.238 | 0.482 | 3.80 | 0.039 | 0.683 | 0.258 |
| CVAE KL 0.03 | 3 | 0.620 ± 0.004 | 1.313 ± 0.013 | 0.480 ± 0.002 | 1.83 ± 0.44 | 0.052 ± 0.002 | 0.846 ± 0.029 | 0.242 ± 0.005 |
| Multi-hypothesis K=6 | 3 | 0.517 ± 0.002 | 1.092 ± 0.007 | 0.486 ± 0.006 | 6.43 ± 0.21 | 0.043 ± 0.001 | 0.396 ± 0.021 | 0.297 ± 0.003 |
| Deep ensemble M=5 | 3 | 0.461 ± 0.001 | 0.969 ± 0.004 | 0.450 ± 0.002 | 10.75 ± 0.22 | 0.044 ± 0.001 | 0.147 ± 0.004 | 0.375 ± 0.003 |
| Mixture of experts (4 datasets) | 1 | 0.469 | 0.985 | 0.466 | 12.89 | 0.045 | 0.125 | 0.396 |
| Linear head (STARS probe), fine-tuned encoder | 1 | 0.463 | 0.964 | 0.463 | – | 0.042 | 0.000 | 0.463 |
| Deep ensemble, no oversampling | 3 | 0.462 ± 0.001 | 0.971 ± 0.003 | 0.450 ± 0.002 | 10.68 ± 0.22 | 0.051 ± 0.002 | 0.150 ± 0.004 | 0.375 ± 0.003 |
| Deep ensemble, one member per scene | 3 | 0.462 ± 0.001 | 0.970 ± 0.005 | 0.450 ± 0.002 | 13.44 ± 0.15 | 0.041 ± 0.001 | 0.100 ± 0.002 | 0.397 ± 0.004 |
| Deep ensemble M=3 | 3 | 0.464 ± 0.002 | 0.976 ± 0.006 | – | 13.57 ± 0.10 | 0.043 ± 0.002 | 0.125 ± 0.003 | 0.396 ± 0.005 |
| Multi-hypothesis, no oversampling | 3 | 0.518 ± 0.002 | 1.094 ± 0.007 | 0.486 ± 0.006 | 6.32 ± 0.21 | 0.055 ± 0.001 | 0.406 ± 0.021 | 0.292 ± 0.002 |
| CVAE KL 0.08 (B'), no oversampling | 3 | 0.580 ± 0.007 | 1.234 ± 0.016 | 0.462 ± 0.005 | 3.39 ± 0.32 | 0.055 ± 0.001 | 0.757 ± 0.033 | 0.239 ± 0.002 |
| CVAE KL 0.03, no oversampling | 3 | 0.623 ± 0.004 | 1.319 ± 0.013 | 0.480 ± 0.002 | 1.82 ± 0.43 | 0.073 ± 0.002 | 0.856 ± 0.026 | 0.243 ± 0.005 |
| MoE, no oversampling | 1 | 0.469 | 0.985 | 0.466 | 12.80 | 0.049 | 0.128 | 0.396 |
| MoE, gate refit on the fold's val split | 1 | 0.473 | 0.996 | 0.473 | 18.50 | 0.055 | 0.000 | 0.460 |
| MoE, uniform over experts | 1 | 0.469 | 0.985 | – | 12.50 | 0.044 | 0.135 | 0.395 |
| MoE, one expert per scene | 1 | 0.470 | 0.988 | 0.466 | 14.76 | 0.046 | 0.077 | 0.417 |
| Constant velocity | 1 | 0.534 | 1.148 | 0.534 | – | 0.069 | 0.000 | 0.534 |

### Single-sample ADE / FDE per horizon (m)

| row | 1.2 s | 2.4 s | 3.6 s | 4.8 s |
|---|---|---|---|---|
| Deterministic GRU (base) | 0.109 ± 0.001 / 0.165 ± 0.002 | 0.209 ± 0.002 / 0.387 ± 0.005 | 0.328 ± 0.004 / 0.661 ± 0.008 | 0.463 ± 0.005 / 0.974 ± 0.011 |
| CVAE KL 0.08 (B', 60 ep) | 0.118 ± 0.001 / 0.187 ± 0.001 | 0.246 ± 0.002 / 0.479 ± 0.005 | 0.403 ± 0.004 / 0.840 ± 0.010 | 0.576 ± 0.007 / 1.225 ± 0.015 |
| CVAE KL 0.08 (20 ep) | 0.123 / 0.196 | 0.254 / 0.490 | 0.412 / 0.851 | 0.586 / 1.238 |
| CVAE KL 0.03 | 0.127 ± 0.002 / 0.204 ± 0.003 | 0.266 ± 0.003 / 0.518 ± 0.003 | 0.435 ± 0.002 / 0.904 ± 0.008 | 0.620 ± 0.004 / 1.313 ± 0.013 |
| Multi-hypothesis K=6 | 0.116 ± 0.000 / 0.180 ± 0.001 | 0.230 ± 0.000 / 0.432 ± 0.001 | 0.365 ± 0.001 / 0.743 ± 0.003 | 0.517 ± 0.002 / 1.092 ± 0.007 |
| Deep ensemble M=5 | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.209 ± 0.001 / 0.387 ± 0.001 | 0.328 ± 0.001 / 0.658 ± 0.002 | 0.461 ± 0.001 / 0.969 ± 0.004 |
| Mixture of experts (4 datasets) | 0.111 / 0.169 | 0.212 / 0.392 | 0.333 / 0.669 | 0.469 / 0.985 |
| Linear head (STARS probe), fine-tuned encoder | 0.111 / 0.172 | 0.214 / 0.392 | 0.331 / 0.659 | 0.463 / 0.964 |
| Deep ensemble, no oversampling | 0.109 ± 0.000 / 0.166 ± 0.000 | 0.209 ± 0.000 / 0.387 ± 0.001 | 0.328 ± 0.001 / 0.659 ± 0.002 | 0.462 ± 0.001 / 0.971 ± 0.003 |
| Deep ensemble, one member per scene | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.210 ± 0.000 / 0.387 ± 0.000 | 0.328 ± 0.000 / 0.659 ± 0.002 | 0.462 ± 0.001 / 0.970 ± 0.005 |
| Deep ensemble M=3 | 0.109 ± 0.000 / 0.166 ± 0.001 | 0.209 ± 0.001 / 0.388 ± 0.002 | 0.329 ± 0.002 / 0.662 ± 0.004 | 0.464 ± 0.002 / 0.976 ± 0.006 |
| Multi-hypothesis, no oversampling | 0.116 ± 0.000 / 0.180 ± 0.001 | 0.230 ± 0.000 / 0.433 ± 0.001 | 0.365 ± 0.001 / 0.744 ± 0.003 | 0.518 ± 0.002 / 1.094 ± 0.007 |
| CVAE KL 0.08 (B'), no oversampling | 0.118 ± 0.001 / 0.188 ± 0.002 | 0.248 ± 0.002 / 0.482 ± 0.006 | 0.406 ± 0.005 / 0.846 ± 0.011 | 0.580 ± 0.007 / 1.234 ± 0.016 |
| CVAE KL 0.03, no oversampling | 0.127 ± 0.003 / 0.204 ± 0.004 | 0.268 ± 0.003 / 0.520 ± 0.004 | 0.437 ± 0.003 / 0.908 ± 0.008 | 0.623 ± 0.004 / 1.319 ± 0.013 |
| MoE, no oversampling | 0.111 / 0.169 | 0.212 / 0.392 | 0.333 / 0.669 | 0.469 / 0.985 |
| MoE, gate refit on the fold's val split | 0.111 / 0.169 | 0.213 / 0.395 | 0.335 / 0.676 | 0.473 / 0.996 |
| MoE, uniform over experts | 0.112 / 0.169 | 0.213 / 0.393 | 0.333 / 0.669 | 0.469 / 0.985 |
| MoE, one expert per scene | 0.112 / 0.169 | 0.213 / 0.393 | 0.334 / 0.671 | 0.470 / 0.988 |
| Constant velocity | 0.111 / 0.178 | 0.230 / 0.442 | 0.372 / 0.770 | 0.534 / 1.148 |

### KDE NLL and collisions @0.2 m per horizon

| row | NLL 1.2 / 2.4 / 3.6 / 4.8 s | collisions 1.2 / 2.4 / 3.6 / 4.8 s |
|---|---|---|
| Deterministic GRU (base) | – / – / – / – | 0.005 / 0.016 / 0.036 / 0.050 |
| CVAE KL 0.08 (B', 60 ep) | 2.99 / 2.88 / 3.05 / 3.44 | 0.005 / 0.018 / 0.029 / 0.037 |
| CVAE KL 0.08 (20 ep) | 3.16 / 3.18 / 3.42 / 3.80 | 0.007 / 0.020 / 0.032 / 0.039 |
| CVAE KL 0.03 | 0.81 / 1.01 / 1.40 / 1.83 | 0.007 / 0.027 / 0.043 / 0.052 |
| Multi-hypothesis K=6 | 6.01 / 6.06 / 6.19 / 6.43 | 0.005 / 0.018 / 0.031 / 0.043 |
| Deep ensemble M=5 | 6.33 / 8.76 / 9.98 / 10.75 | 0.005 / 0.017 / 0.032 / 0.044 |
| Mixture of experts (4 datasets) | 9.25 / 11.24 / 12.25 / 12.89 | 0.004 / 0.017 / 0.032 / 0.045 |
| Linear head (STARS probe), fine-tuned encoder | – / – / – / – | 0.006 / 0.017 / 0.032 / 0.042 |
| Deep ensemble, no oversampling | 6.24 / 8.67 / 9.90 / 10.68 | 0.005 / 0.018 / 0.035 / 0.051 |
| Deep ensemble, one member per scene | 9.60 / 11.70 / 12.78 / 13.44 | 0.005 / 0.016 / 0.030 / 0.041 |
| Deep ensemble M=3 | 9.53 / 11.69 / 12.84 / 13.57 | 0.005 / 0.017 / 0.031 / 0.043 |
| Multi-hypothesis, no oversampling | 5.90 / 5.95 / 6.09 / 6.32 | 0.006 / 0.020 / 0.038 / 0.055 |
| CVAE KL 0.08 (B'), no oversampling | 2.93 / 2.83 / 3.01 / 3.39 | 0.006 / 0.022 / 0.041 / 0.055 |
| CVAE KL 0.03, no oversampling | 0.79 / 0.99 / 1.39 / 1.82 | 0.008 / 0.034 / 0.057 / 0.073 |
| MoE, no oversampling | 9.14 / 11.15 / 12.16 / 12.80 | 0.004 / 0.016 / 0.034 / 0.049 |
| MoE, gate refit on the fold's val split | 16.36 / 17.56 / 18.16 / 18.50 | 0.006 / 0.018 / 0.039 / 0.055 |
| MoE, uniform over experts | 8.85 / 10.83 / 11.85 / 12.50 | 0.005 / 0.017 / 0.032 / 0.044 |
| MoE, one expert per scene | 11.55 / 13.31 / 14.20 / 14.76 | 0.004 / 0.015 / 0.034 / 0.046 |
| Constant velocity | – / – / – / – | 0.009 / 0.028 / 0.050 / 0.069 |

### Per held-out scene at 4.8 s (single-sample ADE; KDE NLL; spread), mean over seeds

| row | eth | hotel | univ | zara1 | zara2 |
|---|---|---|---|---|---|
| Deterministic GRU (base) | 0.880 | 0.249 | 0.510 | 0.385 | 0.289 |
| CVAE KL 0.08 (B', 60 ep) | 1.089; 6.53; 1.28 | 0.336; 5.69; 0.47 | 0.612; 1.84; 0.86 | 0.480; 2.06; 0.61 | 0.365; 1.06; 0.48 |
| CVAE KL 0.08 (20 ep) | 1.111; 7.31; 1.14 | 0.345; 5.17; 0.47 | 0.626; 4.78; 0.73 | 0.491; 1.91; 0.61 | 0.359; -0.18; 0.45 |
| CVAE KL 0.03 | 1.154; 5.30; 1.39 | 0.374; 2.74; 0.59 | 0.655; 1.59; 0.94 | 0.526; 0.83; 0.73 | 0.392; -1.32; 0.58 |
| Multi-hypothesis K=6 | 1.009; 9.81; 0.76 | 0.297; 7.40; 0.27 | 0.536; 6.87; 0.39 | 0.423; 5.56; 0.31 | 0.321; 2.54; 0.25 |
| Deep ensemble M=5 | 0.879; 14.62; 0.24 | 0.245; 10.66; 0.06 | 0.508; 10.75; 0.22 | 0.386; 12.14; 0.14 | 0.289; 5.59; 0.08 |
| Mixture of experts (4 datasets) | 0.871; 16.44; 0.19 | 0.266; 11.09; 0.09 | 0.521; 13.92; 0.17 | 0.394; 14.40; 0.11 | 0.290; 8.62; 0.06 |
| Linear head (STARS probe), fine-tuned encoder | 0.900 | 0.236 | 0.503 | 0.389 | 0.288 |
| Deep ensemble, no oversampling | 0.880; 14.56; 0.25 | 0.246; 10.60; 0.06 | 0.509; 10.67; 0.22 | 0.386; 12.05; 0.14 | 0.290; 5.53; 0.08 |
| Deep ensemble, one member per scene | 0.883; 16.72; 0.16 | 0.245; 12.13; 0.05 | 0.506; 16.95; 0.11 | 0.386; 13.22; 0.13 | 0.289; 8.20; 0.05 |
| Deep ensemble M=3 | 0.888; 16.46; 0.21 | 0.245; 13.39; 0.05 | 0.509; 13.80; 0.19 | 0.386; 14.97; 0.12 | 0.289; 9.23; 0.06 |
| Multi-hypothesis, no oversampling | 1.003; 9.61; 0.79 | 0.300; 7.30; 0.27 | 0.538; 6.82; 0.39 | 0.425; 5.46; 0.31 | 0.323; 2.43; 0.26 |
| CVAE KL 0.08 (B'), no oversampling | 1.093; 6.51; 1.33 | 0.340; 5.57; 0.48 | 0.617; 1.80; 0.87 | 0.484; 2.03; 0.61 | 0.367; 1.03; 0.48 |
| CVAE KL 0.03, no oversampling | 1.154; 5.29; 1.41 | 0.379; 2.70; 0.60 | 0.660; 1.58; 0.96 | 0.529; 0.82; 0.74 | 0.394; -1.30; 0.58 |
| MoE, no oversampling | 0.870; 16.31; 0.20 | 0.267; 11.04; 0.10 | 0.522; 13.84; 0.17 | 0.394; 14.30; 0.11 | 0.290; 8.54; 0.06 |
| MoE, gate refit on the fold's val split | 0.889; 19.34; 0.00 | 0.268; 18.47; 0.00 | 0.524; 18.90; 0.00 | 0.395; 19.45; 0.00 | 0.288; 16.35; 0.00 |
| MoE, uniform over experts | 0.869; 15.97; 0.22 | 0.270; 10.65; 0.10 | 0.522; 13.55; 0.18 | 0.394; 14.05; 0.12 | 0.290; 8.29; 0.06 |
| MoE, one expert per scene | 0.877; 17.38; 0.12 | 0.270; 12.69; 0.07 | 0.521; 18.09; 0.05 | 0.394; 15.10; 0.10 | 0.289; 10.53; 0.04 |
| Constant velocity | 1.075 | 0.319 | 0.524 | 0.427 | 0.324 |

### Paired differences (a − b), 95% block-bootstrap CI; per-seed differences of the 5-scene means

| a | b | metric | a − b | 95% CI | per seed |
|---|---|---|---|---|---|
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_ade@3 | +0.009 * | [+0.007, +0.010] | +0.010 +0.010 +0.007 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_fde@3 | +0.022 * | [+0.019, +0.024] | +0.024 +0.022 +0.019 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | col@3 | +0.001 | [-0.000, +0.001] | -0.001 +0.001 +0.001 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_ade@6 | +0.038 * | [+0.035, +0.041] | +0.039 +0.038 +0.035 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_fde@6 | +0.092 * | [+0.086, +0.099] | +0.095 +0.093 +0.089 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | col@6 | +0.001 | [-0.001, +0.003] | -0.000 +0.002 +0.002 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_ade@9 | +0.075 * | [+0.070, +0.080] | +0.077 +0.075 +0.073 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_fde@9 | +0.179 * | [+0.169, +0.191] | +0.183 +0.178 +0.177 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | col@9 | -0.007 * | [-0.011, -0.002] | -0.004 -0.009 -0.008 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_ade@12 | +0.114 * | [+0.106, +0.121] | +0.116 +0.113 +0.111 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ss_fde@12 | +0.251 * | [+0.234, +0.267] | +0.256 +0.247 +0.250 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | col@12 | -0.013 * | [-0.017, -0.008] | -0.012 -0.014 -0.013 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ml_ade@12 | -0.000 | [-0.010, +0.009] | +0.001 +0.002 -0.004 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | ml_fde@12 | +0.000 | [-0.018, +0.018] | +0.001 +0.006 -0.007 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | min_ade@12 | -0.224 * | [-0.254, -0.201] | -0.225 -0.218 -0.230 |
| CVAE KL 0.08 (B', 60 ep) | Deterministic GRU (base) | spread_mean@12 | +0.823 * | [+0.768, +0.881] | +0.836 +0.794 +0.838 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_ade@3 | +0.014 * | [+0.013, +0.016] | +0.015 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_fde@3 | +0.031 * | [+0.028, +0.033] | +0.031 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | col@3 | +0.002 * | [+0.001, +0.004] | +0.001 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_ade@6 | +0.046 * | [+0.043, +0.048] | +0.045 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_fde@6 | +0.103 * | [+0.098, +0.108] | +0.100 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | col@6 | +0.004 * | [+0.001, +0.006] | +0.002 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_ade@9 | +0.084 * | [+0.081, +0.088] | +0.082 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_fde@9 | +0.191 * | [+0.182, +0.200] | +0.184 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | col@9 | -0.005 | [-0.008, +0.000] | -0.003 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_ade@12 | +0.124 * | [+0.118, +0.130] | +0.120 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ss_fde@12 | +0.264 * | [+0.249, +0.279] | +0.255 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | col@12 | -0.011 * | [-0.015, -0.006] | -0.010 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ml_ade@12 | +0.019 * | [+0.012, +0.027] | +0.015 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | ml_fde@12 | +0.034 * | [+0.018, +0.050] | +0.024 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | min_ade@12 | -0.205 * | [-0.227, -0.186] | -0.209 |
| CVAE KL 0.08 (20 ep) | Deterministic GRU (base) | spread_mean@12 | +0.780 * | [+0.731, +0.830] | +0.780 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_ade@3 | +0.018 * | [+0.017, +0.019] | +0.021 +0.018 +0.015 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_fde@3 | +0.038 * | [+0.036, +0.041] | +0.043 +0.038 +0.034 |
| CVAE KL 0.03 | Deterministic GRU (base) | col@3 | +0.002 * | [+0.002, +0.003] | +0.001 +0.003 +0.003 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_ade@6 | +0.058 * | [+0.055, +0.060] | +0.060 +0.058 +0.055 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_fde@6 | +0.131 * | [+0.126, +0.137] | +0.130 +0.132 +0.130 |
| CVAE KL 0.03 | Deterministic GRU (base) | col@6 | +0.010 * | [+0.008, +0.013] | +0.007 +0.012 +0.012 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_ade@9 | +0.107 * | [+0.103, +0.111] | +0.106 +0.108 +0.106 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_fde@9 | +0.243 * | [+0.233, +0.253] | +0.232 +0.248 +0.249 |
| CVAE KL 0.03 | Deterministic GRU (base) | col@9 | +0.007 * | [+0.003, +0.012] | +0.007 +0.006 +0.007 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_ade@12 | +0.158 * | [+0.151, +0.164] | +0.152 +0.161 +0.160 |
| CVAE KL 0.03 | Deterministic GRU (base) | ss_fde@12 | +0.339 * | [+0.325, +0.353] | +0.318 +0.347 +0.351 |
| CVAE KL 0.03 | Deterministic GRU (base) | col@12 | +0.002 | [-0.002, +0.008] | +0.001 +0.003 +0.003 |
| CVAE KL 0.03 | Deterministic GRU (base) | ml_ade@12 | +0.017 * | [+0.011, +0.024] | +0.016 +0.023 +0.013 |
| CVAE KL 0.03 | Deterministic GRU (base) | ml_fde@12 | +0.034 * | [+0.020, +0.049] | +0.025 +0.047 +0.031 |
| CVAE KL 0.03 | Deterministic GRU (base) | min_ade@12 | -0.220 * | [-0.245, -0.201] | -0.221 -0.211 -0.229 |
| CVAE KL 0.03 | Deterministic GRU (base) | spread_mean@12 | +0.914 * | [+0.867, +0.967] | +0.891 +0.906 +0.947 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_ade@3 | +0.007 * | [+0.005, +0.009] | +0.007 +0.008 +0.006 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_fde@3 | +0.014 * | [+0.011, +0.018] | +0.015 +0.015 +0.012 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | col@3 | +0.001 * | [+0.000, +0.001] | -0.002 +0.001 +0.002 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_ade@6 | +0.021 * | [+0.016, +0.026] | +0.020 +0.023 +0.019 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_fde@6 | +0.045 * | [+0.036, +0.057] | +0.041 +0.051 +0.044 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | col@6 | +0.001 | [-0.000, +0.002] | -0.002 +0.003 +0.003 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_ade@9 | +0.037 * | [+0.030, +0.046] | +0.034 +0.042 +0.036 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_fde@9 | +0.082 * | [+0.066, +0.101] | +0.072 +0.092 +0.083 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | col@9 | -0.005 * | [-0.008, -0.000] | -0.004 -0.005 -0.006 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_ade@12 | +0.054 * | [+0.044, +0.067] | +0.049 +0.060 +0.054 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ss_fde@12 | +0.118 * | [+0.096, +0.144] | +0.103 +0.128 +0.123 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | col@12 | -0.007 * | [-0.010, -0.003] | -0.006 -0.007 -0.008 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ml_ade@12 | +0.024 * | [+0.012, +0.044] | +0.015 +0.037 +0.019 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | ml_fde@12 | +0.050 * | [+0.025, +0.089] | +0.030 +0.073 +0.046 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | min_ade@12 | -0.166 * | [-0.183, -0.154] | -0.172 -0.157 -0.169 |
| Multi-hypothesis K=6 | Deterministic GRU (base) | spread_mean@12 | +0.486 * | [+0.451, +0.534] | +0.475 +0.481 +0.503 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_ade@3 | +0.000 | [-0.001, +0.001] | +0.001 +0.002 -0.001 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_fde@3 | +0.000 | [-0.001, +0.002] | +0.001 +0.003 -0.002 |
| Deep ensemble M=5 | Deterministic GRU (base) | col@3 | +0.000 | [-0.000, +0.001] | -0.002 +0.000 +0.002 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_ade@6 | +0.000 | [-0.002, +0.003] | -0.001 +0.004 -0.002 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_fde@6 | -0.000 | [-0.005, +0.005] | -0.004 +0.006 -0.002 |
| Deep ensemble M=5 | Deterministic GRU (base) | col@6 | +0.001 * | [+0.000, +0.002] | -0.002 +0.002 +0.003 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_ade@9 | -0.000 | [-0.004, +0.003] | -0.003 +0.004 -0.002 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_fde@9 | -0.002 | [-0.011, +0.004] | -0.011 +0.006 -0.003 |
| Deep ensemble M=5 | Deterministic GRU (base) | col@9 | -0.004 | [-0.008, +0.000] | -0.002 -0.006 -0.005 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_ade@12 | -0.001 | [-0.007, +0.003] | -0.006 +0.005 -0.002 |
| Deep ensemble M=5 | Deterministic GRU (base) | ss_fde@12 | -0.005 | [-0.016, +0.004] | -0.016 +0.004 -0.003 |
| Deep ensemble M=5 | Deterministic GRU (base) | col@12 | -0.006 * | [-0.009, -0.002] | -0.005 -0.008 -0.005 |
| Deep ensemble M=5 | Deterministic GRU (base) | ml_ade@12 | -0.013 * | [-0.016, -0.010] | -0.017 -0.009 -0.013 |
| Deep ensemble M=5 | Deterministic GRU (base) | ml_fde@12 | -0.029 * | [-0.035, -0.023] | -0.038 -0.024 -0.025 |
| Deep ensemble M=5 | Deterministic GRU (base) | min_ade@12 | -0.088 * | [-0.098, -0.077] | -0.090 -0.085 -0.088 |
| Deep ensemble M=5 | Deterministic GRU (base) | spread_mean@12 | +0.211 * | [+0.176, +0.243] | +0.205 +0.219 +0.208 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_ade@3 | +0.000 | [-0.000, +0.001] | +0.001 +0.002 -0.001 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_fde@3 | +0.001 | [-0.001, +0.002] | +0.001 +0.003 -0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | col@3 | +0.000 | [-0.000, +0.001] | -0.002 +0.000 +0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_ade@6 | +0.001 | [-0.002, +0.003] | -0.000 +0.004 -0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_fde@6 | +0.001 | [-0.004, +0.006] | -0.003 +0.006 -0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | col@6 | +0.002 * | [+0.001, +0.002] | -0.001 +0.002 +0.004 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_ade@9 | +0.000 | [-0.004, +0.004] | -0.003 +0.005 -0.001 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_fde@9 | -0.001 | [-0.009, +0.006] | -0.009 +0.007 -0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | col@9 | -0.001 | [-0.004, +0.002] | +0.002 -0.004 -0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_ade@12 | -0.001 | [-0.006, +0.004] | -0.005 +0.005 -0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ss_fde@12 | -0.004 | [-0.015, +0.006] | -0.014 +0.005 -0.002 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | col@12 | +0.001 | [-0.002, +0.003] | +0.003 -0.002 +0.001 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ml_ade@12 | -0.013 * | [-0.016, -0.010] | -0.017 -0.009 -0.013 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | ml_fde@12 | -0.029 * | [-0.035, -0.023] | -0.038 -0.024 -0.025 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | min_ade@12 | -0.088 * | [-0.098, -0.077] | -0.091 -0.085 -0.088 |
| Deep ensemble, no oversampling | Deterministic GRU (base) | spread_mean@12 | +0.213 * | [+0.178, +0.247] | +0.208 +0.222 +0.209 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_ade@3 | +0.000 | [-0.001, +0.001] | +0.001 +0.002 -0.002 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_fde@3 | +0.001 | [-0.001, +0.002] | +0.001 +0.003 -0.002 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | col@3 | -0.000 | [-0.000, +0.000] | -0.001 +0.000 +0.000 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_ade@6 | +0.001 | [-0.002, +0.004] | +0.000 +0.004 -0.002 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_fde@6 | +0.001 | [-0.006, +0.008] | -0.002 +0.006 -0.002 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | col@6 | -0.000 | [-0.001, +0.001] | -0.002 +0.001 -0.000 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_ade@9 | +0.000 | [-0.005, +0.005] | -0.002 +0.005 -0.002 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_fde@9 | -0.002 | [-0.011, +0.008] | -0.009 +0.006 -0.002 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | col@9 | -0.006 * | [-0.010, -0.002] | -0.003 -0.007 -0.008 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_ade@12 | -0.001 | [-0.007, +0.006] | -0.005 +0.004 -0.002 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ss_fde@12 | -0.005 | [-0.017, +0.006] | -0.015 +0.002 -0.001 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | col@12 | -0.009 * | [-0.012, -0.005] | -0.008 -0.010 -0.008 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ml_ade@12 | -0.013 * | [-0.016, -0.010] | -0.017 -0.009 -0.013 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | ml_fde@12 | -0.029 * | [-0.035, -0.023] | -0.038 -0.024 -0.025 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | min_ade@12 | -0.066 * | [-0.076, -0.059] | -0.069 -0.063 -0.064 |
| Deep ensemble, one member per scene | Deterministic GRU (base) | spread_mean@12 | +0.165 * | [+0.145, +0.181] | +0.162 +0.169 +0.163 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_ade@3 | +0.000 | [-0.001, +0.001] | +0.000 +0.002 -0.001 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_fde@3 | +0.000 | [-0.001, +0.001] | +0.000 +0.002 -0.002 |
| Deep ensemble M=3 | Deterministic GRU (base) | col@3 | +0.000 | [-0.000, +0.001] | -0.002 +0.000 +0.002 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_ade@6 | +0.001 | [-0.002, +0.003] | -0.001 +0.004 -0.001 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_fde@6 | +0.001 | [-0.004, +0.006] | -0.004 +0.007 +0.001 |
| Deep ensemble M=3 | Deterministic GRU (base) | col@6 | +0.000 | [-0.000, +0.001] | -0.001 +0.001 +0.001 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_ade@9 | +0.001 | [-0.003, +0.005] | -0.003 +0.005 +0.000 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_fde@9 | +0.002 | [-0.007, +0.010] | -0.007 +0.008 +0.003 |
| Deep ensemble M=3 | Deterministic GRU (base) | col@9 | -0.005 * | [-0.009, -0.000] | -0.003 -0.007 -0.005 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_ade@12 | +0.001 | [-0.005, +0.007] | -0.004 +0.006 +0.001 |
| Deep ensemble M=3 | Deterministic GRU (base) | ss_fde@12 | +0.001 | [-0.011, +0.014] | -0.010 +0.008 +0.006 |
| Deep ensemble M=3 | Deterministic GRU (base) | col@12 | -0.007 * | [-0.010, -0.002] | -0.006 -0.009 -0.005 |
| Deep ensemble M=3 | Deterministic GRU (base) | min_ade@12 | -0.066 * | [-0.073, -0.059] | -0.069 -0.066 -0.064 |
| Deep ensemble M=3 | Deterministic GRU (base) | spread_mean@12 | +0.190 * | [+0.158, +0.221] | +0.181 +0.203 +0.185 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_ade@3 | +0.007 * | [+0.005, +0.009] | +0.008 +0.008 +0.005 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_fde@3 | +0.014 * | [+0.011, +0.018] | +0.015 +0.016 +0.012 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | col@3 | +0.001 * | [+0.000, +0.001] | -0.001 +0.001 +0.003 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_ade@6 | +0.021 * | [+0.017, +0.025] | +0.020 +0.023 +0.019 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_fde@6 | +0.046 * | [+0.038, +0.055] | +0.042 +0.051 +0.044 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | col@6 | +0.003 * | [+0.002, +0.005] | +0.000 +0.005 +0.005 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_ade@9 | +0.037 * | [+0.031, +0.045] | +0.034 +0.042 +0.036 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_fde@9 | +0.083 * | [+0.068, +0.100] | +0.074 +0.092 +0.084 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | col@9 | +0.002 | [-0.002, +0.006] | +0.002 +0.001 +0.002 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_ade@12 | +0.055 * | [+0.045, +0.066] | +0.050 +0.061 +0.055 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ss_fde@12 | +0.119 * | [+0.099, +0.142] | +0.105 +0.127 +0.125 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | col@12 | +0.005 * | [+0.002, +0.010] | +0.005 +0.004 +0.006 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ml_ade@12 | +0.024 * | [+0.012, +0.044] | +0.015 +0.037 +0.019 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | ml_fde@12 | +0.050 * | [+0.025, +0.089] | +0.030 +0.073 +0.046 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | min_ade@12 | -0.170 * | [-0.194, -0.155] | -0.175 -0.162 -0.174 |
| Multi-hypothesis, no oversampling | Deterministic GRU (base) | spread_mean@12 | +0.494 * | [+0.457, +0.543] | +0.482 +0.487 +0.512 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_ade@3 | +0.009 * | [+0.008, +0.011] | +0.010 +0.010 +0.007 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_fde@3 | +0.023 * | [+0.020, +0.025] | +0.025 +0.023 +0.020 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | col@3 | +0.001 * | [+0.000, +0.002] | -0.000 +0.001 +0.002 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_ade@6 | +0.039 * | [+0.036, +0.042] | +0.041 +0.039 +0.036 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_fde@6 | +0.096 * | [+0.089, +0.102] | +0.099 +0.095 +0.092 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | col@6 | +0.006 * | [+0.003, +0.008] | +0.004 +0.006 +0.007 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_ade@9 | +0.078 * | [+0.073, +0.083] | +0.081 +0.078 +0.075 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_fde@9 | +0.186 * | [+0.174, +0.198] | +0.190 +0.184 +0.183 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | col@9 | +0.005 * | [+0.002, +0.007] | +0.007 +0.002 +0.004 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_ade@12 | +0.118 * | [+0.110, +0.125] | +0.121 +0.117 +0.115 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ss_fde@12 | +0.260 * | [+0.242, +0.277] | +0.266 +0.255 +0.259 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | col@12 | +0.005 * | [+0.002, +0.008] | +0.006 +0.004 +0.006 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ml_ade@12 | -0.000 | [-0.010, +0.009] | +0.001 +0.002 -0.004 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | ml_fde@12 | +0.000 | [-0.018, +0.018] | +0.001 +0.006 -0.007 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | min_ade@12 | -0.224 * | [-0.255, -0.201] | -0.225 -0.218 -0.229 |
| CVAE KL 0.08 (B'), no oversampling | Deterministic GRU (base) | spread_mean@12 | +0.836 * | [+0.781, +0.893] | +0.853 +0.804 +0.850 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_ade@3 | +0.018 * | [+0.017, +0.020] | +0.021 +0.018 +0.015 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_fde@3 | +0.039 * | [+0.037, +0.041] | +0.044 +0.038 +0.034 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | col@3 | +0.003 * | [+0.002, +0.004] | +0.002 +0.004 +0.005 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_ade@6 | +0.059 * | [+0.056, +0.061] | +0.062 +0.059 +0.056 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_fde@6 | +0.133 * | [+0.128, +0.139] | +0.134 +0.134 +0.132 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | col@6 | +0.017 * | [+0.014, +0.020] | +0.013 +0.018 +0.020 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_ade@9 | +0.109 * | [+0.105, +0.114] | +0.109 +0.110 +0.108 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_fde@9 | +0.247 * | [+0.238, +0.258] | +0.237 +0.251 +0.254 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | col@9 | +0.021 * | [+0.018, +0.025] | +0.021 +0.020 +0.023 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_ade@12 | +0.160 * | [+0.154, +0.167] | +0.156 +0.163 +0.162 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ss_fde@12 | +0.345 * | [+0.330, +0.359] | +0.325 +0.352 +0.358 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | col@12 | +0.023 * | [+0.019, +0.027] | +0.021 +0.023 +0.025 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ml_ade@12 | +0.017 * | [+0.011, +0.024] | +0.016 +0.023 +0.013 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | ml_fde@12 | +0.034 * | [+0.020, +0.049] | +0.025 +0.047 +0.031 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | min_ade@12 | -0.220 * | [-0.246, -0.201] | -0.220 -0.212 -0.227 |
| CVAE KL 0.03, no oversampling | Deterministic GRU (base) | spread_mean@12 | +0.924 * | [+0.876, +0.976] | +0.904 +0.913 +0.955 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_ade@3 | +0.006 * | [+0.004, +0.007] | +0.005 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_fde@3 | +0.009 * | [+0.007, +0.011] | +0.007 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | nll@3 | +0.170 | [-0.032, +0.413] | -0.287 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | col@3 | +0.002 * | [+0.001, +0.003] | +0.001 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_ade@6 | +0.008 * | [+0.006, +0.010] | +0.006 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_fde@6 | +0.011 * | [+0.006, +0.015] | +0.005 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | nll@6 | +0.298 * | [+0.090, +0.519] | -0.240 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | col@6 | +0.003 * | [+0.002, +0.004] | +0.002 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_ade@9 | +0.009 * | [+0.005, +0.013] | +0.005 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_fde@9 | +0.011 * | [+0.002, +0.020] | +0.001 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | nll@9 | +0.367 * | [+0.145, +0.585] | -0.065 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | col@9 | +0.003 * | [+0.001, +0.004] | +0.002 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_ade@12 | +0.010 * | [+0.004, +0.016] | +0.003 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ss_fde@12 | +0.013 | [-0.001, +0.027] | -0.001 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | nll@12 | +0.361 * | [+0.129, +0.580] | +0.049 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | col@12 | +0.002 * | [+0.001, +0.004] | +0.002 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ml_ade@12 | +0.020 * | [+0.015, +0.024] | +0.014 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | ml_fde@12 | +0.034 * | [+0.023, +0.043] | +0.023 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | min_ade@12 | +0.019 * | [+0.012, +0.029] | +0.016 |
| CVAE KL 0.08 (20 ep) | CVAE KL 0.08 (B', 60 ep) | spread_mean@12 | -0.043 * | [-0.057, -0.031] | -0.056 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_ade@3 | +0.009 * | [+0.007, +0.010] | +0.011 +0.008 +0.008 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_fde@3 | +0.016 * | [+0.014, +0.019] | +0.019 +0.016 +0.015 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | nll@3 | -2.177 * | [-2.312, -2.015] | -2.351 -1.608 -2.571 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | col@3 | +0.002 * | [+0.001, +0.002] | +0.001 +0.002 +0.002 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_ade@6 | +0.020 * | [+0.017, +0.023] | +0.021 +0.020 +0.020 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_fde@6 | +0.039 * | [+0.034, +0.044] | +0.035 +0.040 +0.041 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | nll@6 | -1.868 * | [-1.994, -1.732] | -2.071 -1.476 -2.056 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | col@6 | +0.009 * | [+0.008, +0.011] | +0.007 +0.010 +0.010 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_ade@9 | +0.032 * | [+0.028, +0.036] | +0.028 +0.033 +0.033 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_fde@9 | +0.063 * | [+0.057, +0.070] | +0.049 +0.070 +0.072 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | nll@9 | -1.654 * | [-1.808, -1.509] | -1.741 -1.424 -1.797 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | col@9 | +0.014 * | [+0.012, +0.016] | +0.011 +0.015 +0.015 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_ade@12 | +0.044 * | [+0.039, +0.049] | +0.036 +0.048 +0.048 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ss_fde@12 | +0.088 * | [+0.080, +0.097] | +0.062 +0.101 +0.101 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | nll@12 | -1.605 * | [-1.809, -1.417] | -1.588 -1.452 -1.773 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | col@12 | +0.015 * | [+0.013, +0.018] | +0.013 +0.017 +0.016 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ml_ade@12 | +0.018 * | [+0.013, +0.022] | +0.015 +0.021 +0.017 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | ml_fde@12 | +0.034 * | [+0.025, +0.044] | +0.024 +0.041 +0.039 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | min_ade@12 | +0.004 | [-0.004, +0.011] | +0.004 +0.007 +0.001 |
| CVAE KL 0.03 | CVAE KL 0.08 (B', 60 ep) | spread_mean@12 | +0.092 * | [+0.074, +0.108] | +0.054 +0.112 +0.109 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_ade@3 | -0.002 * | [-0.003, -0.000] | -0.002 -0.001 -0.002 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_fde@3 | -0.008 * | [-0.009, -0.005] | -0.009 -0.007 -0.007 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | nll@3 | +3.015 * | [+2.692, +3.299] | +2.656 +3.434 +2.956 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | col@3 | +0.000 | [-0.000, +0.001] | -0.001 +0.001 +0.001 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_ade@6 | -0.017 * | [-0.019, -0.013] | -0.019 -0.015 -0.016 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_fde@6 | -0.047 * | [-0.052, -0.039] | -0.053 -0.042 -0.045 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | nll@6 | +3.181 * | [+2.832, +3.498] | +2.833 +3.319 +3.390 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | col@6 | +0.000 | [-0.001, +0.001] | -0.002 +0.001 +0.001 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_ade@9 | -0.038 * | [-0.042, -0.032] | -0.043 -0.034 -0.037 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_fde@9 | -0.097 * | [-0.108, -0.083] | -0.110 -0.087 -0.094 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | nll@9 | +3.139 * | [+2.758, +3.488] | +2.921 +3.158 +3.338 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | col@9 | +0.002 * | [+0.001, +0.004] | +0.000 +0.003 +0.003 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_ade@12 | -0.059 * | [-0.066, -0.050] | -0.068 -0.053 -0.057 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ss_fde@12 | -0.133 * | [-0.149, -0.110] | -0.153 -0.119 -0.127 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | nll@12 | +2.997 * | [+2.579, +3.369] | +2.901 +2.965 +3.124 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | col@12 | +0.006 * | [+0.004, +0.009] | +0.006 +0.007 +0.005 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ml_ade@12 | +0.024 * | [+0.008, +0.042] | +0.014 +0.035 +0.023 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | ml_fde@12 | +0.050 * | [+0.016, +0.087] | +0.029 +0.066 +0.053 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | min_ade@12 | +0.058 * | [+0.045, +0.073] | +0.053 +0.061 +0.060 |
| Multi-hypothesis K=6 | CVAE KL 0.08 (B', 60 ep) | spread_mean@12 | -0.336 * | [-0.369, -0.302] | -0.362 -0.313 -0.335 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_ade@3 | -0.008 * | [-0.011, -0.006] | -0.009 -0.007 -0.008 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_fde@3 | -0.021 * | [-0.025, -0.017] | -0.023 -0.020 -0.021 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | nll@3 | +3.336 * | [+3.104, +3.601] | +2.975 +3.654 +3.378 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | col@3 | -0.000 | [-0.001, +0.000] | -0.001 -0.000 +0.001 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_ade@6 | -0.037 * | [-0.042, -0.032] | -0.040 -0.035 -0.037 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_fde@6 | -0.092 * | [-0.103, -0.082] | -0.099 -0.086 -0.092 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | nll@6 | +5.878 * | [+5.517, +6.243] | +5.430 +5.895 +6.308 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | col@6 | -0.000 | [-0.002, +0.002] | -0.001 -0.000 +0.001 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_ade@9 | -0.075 * | [-0.084, -0.068] | -0.081 -0.071 -0.075 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_fde@9 | -0.182 * | [-0.198, -0.166] | -0.193 -0.172 -0.180 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | nll@9 | +6.923 * | [+6.522, +7.325] | +6.620 +6.764 +7.386 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | col@9 | +0.003 * | [+0.000, +0.005] | +0.002 +0.003 +0.003 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_ade@12 | -0.115 * | [-0.126, -0.104] | -0.123 -0.109 -0.114 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ss_fde@12 | -0.256 * | [-0.277, -0.235] | -0.272 -0.243 -0.253 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | nll@12 | +7.317 * | [+6.890, +7.761] | +7.193 +7.055 +7.702 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | col@12 | +0.007 * | [+0.004, +0.010] | +0.007 +0.006 +0.008 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ml_ade@12 | -0.013 * | [-0.021, -0.003] | -0.018 -0.011 -0.009 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | ml_fde@12 | -0.029 * | [-0.045, -0.012] | -0.038 -0.030 -0.017 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | min_ade@12 | +0.136 * | [+0.122, +0.157] | +0.134 +0.133 +0.142 |
| Deep ensemble M=5 | CVAE KL 0.08 (B', 60 ep) | spread_mean@12 | -0.612 * | [-0.674, -0.564] | -0.631 -0.575 -0.631 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_ade@3 | +0.007 * | [+0.004, +0.010] | +0.007 +0.006 +0.007 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_fde@3 | +0.014 * | [+0.009, +0.019] | +0.015 +0.013 +0.014 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | nll@3 | -0.320 * | [-0.704, -0.029] | -0.319 -0.220 -0.422 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | col@3 | +0.000 * | [+0.000, +0.001] | +0.000 +0.001 +0.000 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_ade@6 | +0.020 * | [+0.014, +0.028] | +0.021 +0.020 +0.021 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_fde@6 | +0.045 * | [+0.032, +0.061] | +0.045 +0.045 +0.046 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | nll@6 | -2.697 * | [-3.113, -2.393] | -2.597 -2.576 -2.918 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | col@6 | +0.000 | [-0.001, +0.001] | -0.001 +0.001 +0.000 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_ade@9 | +0.037 * | [+0.027, +0.050] | +0.037 +0.037 +0.038 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_fde@9 | +0.085 * | [+0.063, +0.110] | +0.083 +0.086 +0.086 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | nll@9 | -3.784 * | [-4.196, -3.472] | -3.699 -3.606 -4.047 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | col@9 | -0.000 | [-0.002, +0.001] | -0.002 +0.001 -0.000 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_ade@12 | +0.056 * | [+0.041, +0.073] | +0.055 +0.056 +0.057 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ss_fde@12 | +0.123 * | [+0.093, +0.157] | +0.119 +0.124 +0.126 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | nll@12 | -4.320 * | [-4.741, -4.011] | -4.292 -4.090 -4.578 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | col@12 | -0.001 | [-0.003, +0.001] | -0.001 +0.001 -0.003 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ml_ade@12 | +0.037 * | [+0.023, +0.059] | +0.032 +0.046 +0.032 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | ml_fde@12 | +0.078 * | [+0.050, +0.122] | +0.067 +0.096 +0.071 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | min_ade@12 | -0.078 * | [-0.090, -0.068] | -0.082 -0.072 -0.082 |
| Multi-hypothesis K=6 | Deep ensemble M=5 | spread_mean@12 | +0.276 * | [+0.224, +0.335] | +0.270 +0.262 +0.295 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_ade@3 | +0.017 * | [+0.016, +0.019] | +0.020 +0.016 +0.016 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_fde@3 | +0.038 * | [+0.035, +0.041] | +0.042 +0.035 +0.036 |
| CVAE KL 0.03 | Deep ensemble M=5 | nll@3 | -5.513 * | [-5.740, -5.273] | -5.327 -5.262 -5.949 |
| CVAE KL 0.03 | Deep ensemble M=5 | col@3 | +0.002 * | [+0.001, +0.003] | +0.002 +0.003 +0.002 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_ade@6 | +0.057 * | [+0.054, +0.062] | +0.061 +0.055 +0.057 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_fde@6 | +0.131 * | [+0.124, +0.140] | +0.134 +0.126 +0.132 |
| CVAE KL 0.03 | Deep ensemble M=5 | nll@6 | -7.746 * | [-8.048, -7.432] | -7.501 -7.371 -8.365 |
| CVAE KL 0.03 | Deep ensemble M=5 | col@6 | +0.009 * | [+0.007, +0.012] | +0.008 +0.011 +0.010 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_ade@9 | +0.107 * | [+0.101, +0.114] | +0.109 +0.104 +0.108 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_fde@9 | +0.245 * | [+0.233, +0.260] | +0.242 +0.242 +0.252 |
| CVAE KL 0.03 | Deep ensemble M=5 | nll@9 | -8.577 * | [-8.906, -8.250] | -8.360 -8.188 -9.183 |
| CVAE KL 0.03 | Deep ensemble M=5 | col@9 | +0.011 * | [+0.008, +0.014] | +0.009 +0.013 +0.012 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_ade@12 | +0.159 * | [+0.151, +0.169] | +0.158 +0.156 +0.162 |
| CVAE KL 0.03 | Deep ensemble M=5 | ss_fde@12 | +0.344 * | [+0.327, +0.363] | +0.334 +0.344 +0.354 |
| CVAE KL 0.03 | Deep ensemble M=5 | nll@12 | -8.921 * | [-9.258, -8.597] | -8.781 -8.507 -9.476 |
| CVAE KL 0.03 | Deep ensemble M=5 | col@12 | +0.008 * | [+0.005, +0.012] | +0.006 +0.011 +0.008 |
| CVAE KL 0.03 | Deep ensemble M=5 | ml_ade@12 | +0.030 * | [+0.024, +0.036] | +0.033 +0.032 +0.026 |
| CVAE KL 0.03 | Deep ensemble M=5 | ml_fde@12 | +0.063 * | [+0.050, +0.077] | +0.062 +0.071 +0.056 |
| CVAE KL 0.03 | Deep ensemble M=5 | min_ade@12 | -0.133 * | [-0.151, -0.119] | -0.130 -0.126 -0.141 |
| CVAE KL 0.03 | Deep ensemble M=5 | spread_mean@12 | +0.704 * | [+0.658, +0.763] | +0.685 +0.687 +0.740 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_ade@3 | -0.011 * | [-0.013, -0.008] | -0.013 -0.010 -0.009 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_fde@3 | -0.024 * | [-0.027, -0.019] | -0.027 -0.023 -0.022 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | nll@3 | +5.192 * | [+4.786, +5.543] | +5.007 +5.042 +5.527 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | col@3 | -0.002 * | [-0.002, -0.001] | -0.002 -0.002 -0.001 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_ade@6 | -0.037 * | [-0.041, -0.031] | -0.040 -0.035 -0.036 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_fde@6 | -0.085 * | [-0.094, -0.075] | -0.089 -0.082 -0.086 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | nll@6 | +5.048 * | [+4.684, +5.394] | +4.904 +4.795 +5.446 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | col@6 | -0.009 * | [-0.011, -0.007] | -0.009 -0.009 -0.009 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_ade@9 | -0.070 * | [-0.077, -0.061] | -0.072 -0.067 -0.070 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_fde@9 | -0.161 * | [-0.175, -0.144] | -0.159 -0.157 -0.166 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | nll@9 | +4.793 * | [+4.459, +5.110] | +4.662 +4.582 +5.135 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | col@9 | -0.012 * | [-0.014, -0.010] | -0.011 -0.012 -0.013 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_ade@12 | -0.103 * | [-0.113, -0.091] | -0.104 -0.101 -0.105 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ss_fde@12 | -0.221 * | [-0.240, -0.197] | -0.215 -0.220 -0.228 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | nll@12 | +4.601 * | [+4.281, +4.899] | +4.490 +4.417 +4.897 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | col@12 | -0.009 * | [-0.012, -0.006] | -0.007 -0.010 -0.011 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ml_ade@12 | +0.006 | [-0.008, +0.026] | -0.001 +0.014 +0.006 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | ml_fde@12 | +0.015 | [-0.012, +0.052] | +0.005 +0.026 +0.015 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | min_ade@12 | +0.054 * | [+0.046, +0.064] | +0.049 +0.055 +0.059 |
| Multi-hypothesis K=6 | CVAE KL 0.03 | spread_mean@12 | -0.428 * | [-0.448, -0.405] | -0.416 -0.425 -0.444 |
