| Method | ss ADE/FDE 1.2 s | ss ADE/FDE 2.4 s | ss ADE/FDE 3.6 s | ss ADE/FDE 4.8 s | ml ADE/FDE 4.8 s | KDE NLL 4.8 s | col. 0.2 m 4.8 s (%) |
|---|---|---|---|---|---|---|---|
| STREAM-goal † (no oversampling) | 0.120 ± 0.001 / 0.183 ± 0.001 | 0.222 ± 0.001 / 0.395 ± 0.003 | 0.327 ± 0.002 / 0.603 ± 0.004 | 0.423 ± 0.003 / 0.762 ± 0.009 | 0.365 ± 0.002 / 0.663 ± 0.006 | 6.33 ± 0.36 | 5.5 ± 0.3 |
| STREAM goal-free (no oversampling) | 0.128 ± 0.001 / 0.200 ± 0.002 | 0.255 ± 0.002 / 0.480 ± 0.006 | 0.402 ± 0.004 / 0.811 ± 0.011 | 0.564 ± 0.007 / 1.171 ± 0.016 | 0.470 ± 0.004 / 0.987 ± 0.013 | 5.86 ± 0.12 | 5.0 ± 0.2 |
| STREAM-goal † (os4) | 0.120 ± 0.001 / 0.182 ± 0.000 | 0.221 ± 0.000 / 0.394 ± 0.001 | 0.326 ± 0.001 / 0.600 ± 0.002 | 0.422 ± 0.002 / 0.759 ± 0.006 | 0.365 ± 0.002 / 0.663 ± 0.006 | 6.33 ± 0.37 | 4.0 ± 0.2 |
| STREAM goal-free (os4) | 0.127 ± 0.001 / 0.199 ± 0.001 | 0.253 ± 0.002 / 0.477 ± 0.005 | 0.400 ± 0.004 / 0.806 ± 0.010 | 0.561 ± 0.006 / 1.165 ± 0.015 | 0.470 ± 0.004 / 0.987 ± 0.013 | 5.91 ± 0.16 | 3.4 ± 0.1 |
| A' two-stage, zero-shot, no RFT (os4; reference) | 0.127 ± 0.003 / 0.199 ± 0.003 | 0.255 ± 0.004 / 0.483 ± 0.007 | 0.405 ± 0.006 / 0.820 ± 0.012 | 0.569 ± 0.008 / 1.183 ± 0.013 | 0.464 ± 0.001 / 0.980 ± 0.003 | 4.49 ± 0.22 | 3.3 ± 0.1 |
| Constant velocity | 0.111 / 0.178 | 0.230 / 0.442 | 0.372 / 0.770 | 0.534 / 1.148 | 0.534 / 1.148 | – | 6.9 |

| a − b | metric | diff [95% CI] | per seed | same sign |
|---|---|---|---|---|
| STREAM-goal † (no oversampling) − STREAM goal-free (no oversampling) | ss_ade@12 | -0.141 [-0.194, -0.095] | -0.139 -0.138 -0.146 | True |
| STREAM-goal † (no oversampling) − STREAM goal-free (no oversampling) | ss_fde@12 | -0.409 [-0.551, -0.284] | -0.411 -0.400 -0.415 | True |
| STREAM-goal † (no oversampling) − STREAM goal-free (no oversampling) | nll@12 | +0.467 [+0.145, +0.786] | +0.146 +1.004 +0.251 | True |
| STREAM-goal † (no oversampling) − STREAM goal-free (no oversampling) | col@12 | +0.005 [-0.005, +0.034] | +0.002 +0.009 +0.004 | True |
| STREAM-goal † (no oversampling) − STREAM goal-free (no oversampling) | ml_ade@12 | -0.105 [-0.160, -0.066] | -0.111 -0.099 -0.104 | True |
| STREAM goal-free (no oversampling) − Constant velocity | ss_ade@12 | +0.030 [+0.008, +0.059] |  | None |
| STREAM goal-free (no oversampling) − Constant velocity | ss_fde@12 | +0.023 [-0.020, +0.080] |  | None |
| STREAM goal-free (no oversampling) − Constant velocity | col@12 | -0.019 [-0.032, -0.011] |  | None |
| STREAM goal-free (no oversampling) − Constant velocity | ml_ade@12 | -0.064 [-0.087, -0.036] |  | None |
| STREAM-goal † (no oversampling) − Constant velocity | ss_ade@12 | -0.111 [-0.153, -0.055] |  | None |
| STREAM-goal † (no oversampling) − Constant velocity | ss_fde@12 | -0.385 [-0.516, -0.234] |  | None |
| STREAM-goal † (no oversampling) − Constant velocity | col@12 | -0.013 [-0.032, +0.017] |  | None |
| STREAM-goal † (no oversampling) − Constant velocity | ml_ade@12 | -0.169 [-0.208, -0.127] |  | None |
| STREAM goal-free (os4) − A' two-stage, zero-shot, no RFT (os4; reference) | ss_ade@12 | -0.008 [-0.009, -0.006] | -0.000 -0.013 -0.009 | True |
| STREAM goal-free (os4) − A' two-stage, zero-shot, no RFT (os4; reference) | ss_fde@12 | -0.018 [-0.021, -0.013] | -0.001 -0.031 -0.020 | True |
| STREAM goal-free (os4) − A' two-stage, zero-shot, no RFT (os4; reference) | nll@12 | +1.418 [+1.226, +1.598] | +1.330 +1.490 +1.433 | True |
| STREAM goal-free (os4) − A' two-stage, zero-shot, no RFT (os4; reference) | col@12 | +0.001 [+0.000, +0.002] | +0.001 -0.000 +0.003 | False |
| STREAM goal-free (os4) − A' two-stage, zero-shot, no RFT (os4; reference) | ml_ade@12 | +0.006 [+0.004, +0.008] | +0.010 -0.000 +0.008 | False |

Share of scored agents whose goal (track end) lies within the 4.8 s horizon (open-loop goal leak): eth 12.1%, hotel 10.2%, univ 3.0%, zara1 6.0%, zara2 3.2%

Goal-leak subsets at 4.8 s (5-scene mean, mean ± std over seeds; † goal rows read the track end):

| Method | subset | ss ADE | ss FDE | ml ADE | KDE NLL |
|---|---|---|---|---|---|
| A' two-stage, zero-shot, no RFT (os4; reference) | goal beyond horizon | 0.558 ± 0.007 | 1.159 ± 0.012 | 0.454 ± 0.001 | 4.498 ± 0.218 |
| A' two-stage, zero-shot, no RFT (os4; reference) | goal within horizon (leak) | 0.721 ± 0.015 | 1.535 ± 0.036 | 0.606 ± 0.003 | 4.509 ± 0.234 |
| Constant velocity | goal beyond horizon | 0.524 ± nan | 1.124 ± nan | – | – |
| Constant velocity | goal within horizon (leak) | 0.676 ± nan | 1.467 ± nan | – | – |
| STREAM goal-free (no oversampling) | goal beyond horizon | 0.554 ± 0.006 | 1.148 ± 0.015 | 0.460 ± 0.004 | 5.898 ± 0.135 |
| STREAM goal-free (no oversampling) | goal within horizon (leak) | 0.715 ± 0.008 | 1.515 ± 0.021 | 0.610 ± 0.002 | 5.302 ± 0.142 |
| STREAM goal-free (os4) | goal beyond horizon | 0.551 ± 0.006 | 1.142 ± 0.014 | 0.460 ± 0.004 | 5.953 ± 0.174 |
| STREAM goal-free (os4) | goal within horizon (leak) | 0.711 ± 0.008 | 1.508 ± 0.022 | 0.610 ± 0.002 | 5.318 ± 0.131 |
| STREAM-goal † (no oversampling) | goal beyond horizon | 0.423 ± 0.003 | 0.772 ± 0.008 | 0.364 ± 0.002 | 6.309 ± 0.347 |
| STREAM-goal † (no oversampling) | goal within horizon (leak) | 0.416 ± 0.004 | 0.631 ± 0.010 | 0.371 ± 0.003 | 6.892 ± 0.523 |
| STREAM-goal † (os4) | goal beyond horizon | 0.422 ± 0.002 | 0.769 ± 0.006 | 0.364 ± 0.002 | 6.301 ± 0.350 |
| STREAM-goal † (os4) | goal within horizon (leak) | 0.415 ± 0.005 | 0.635 ± 0.007 | 0.371 ± 0.003 | 6.945 ± 0.597 |
