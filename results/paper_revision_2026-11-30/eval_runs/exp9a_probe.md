## Experiment 9a: TTC-gated soft ORCA, agent-perturbation probe

100 scenes (60 ETH/UCY + 40 STEPS), STREAM † training seeds 1-3, rollout seed 0 (as the paper probe); per scene the mean over the 3 seeds; 95% CI = bootstrap over scenes (2,000 reps); paired differences resample the same scenes.

Reproduction of the paper probe (current soft ORCA, 900 episodes): collision flag identical in 900/900, max |clearance diff| = 5.92e-03 m, max |lateral dev diff| = 3.93e-02 m.

| Script | Filter trigger | collision < 0.4 m (%) | reaction rate (%) | lateral dev. (m) | clearance (m) | modified agent-steps, perturbed run (%) | target's steps modified (%) |
|---|---|---|---|---|---|---|---|
| head_on | proposed-position gap (current) | 38.3 [30.0, 46.3] | 54.3 [47.0, 61.3] | 0.198 [0.166, 0.233] | 0.626 [0.544, 0.714] | 9.82 | 5.78 |
| head_on | gap OR TTC < 1.0 s | 37.0 [29.0, 45.0] | 59.7 [52.7, 66.7] | 0.240 [0.198, 0.284] | 0.623 [0.545, 0.708] | 12.23 | 11.13 |
| head_on | gap OR TTC < 1.5 s | 36.7 [29.0, 44.3] | 59.3 [52.3, 66.3] | 0.252 [0.207, 0.305] | 0.623 [0.545, 0.707] | 13.54 | 12.67 |
| crossing | proposed-position gap (current) | 22.0 [15.3, 29.0] | 50.7 [42.3, 58.7] | 0.214 [0.166, 0.268] | 1.281 [1.062, 1.521] | 9.93 | 6.52 |
| crossing | gap OR TTC < 1.0 s | 23.3 [16.3, 30.7] | 53.7 [45.3, 62.3] | 0.223 [0.173, 0.281] | 1.277 [1.059, 1.518] | 12.03 | 10.56 |
| crossing | gap OR TTC < 1.5 s | 22.7 [15.7, 30.0] | 53.3 [45.0, 61.7] | 0.229 [0.179, 0.287] | 1.272 [1.054, 1.512] | 13.54 | 11.60 |
| abrupt_stop | proposed-position gap (current) | 24.0 [16.7, 31.3] | 65.3 [57.7, 72.0] | 0.310 [0.235, 0.397] | 1.353 [1.151, 1.562] | 9.88 | 7.56 |
| abrupt_stop | gap OR TTC < 1.0 s | 23.3 [16.0, 30.7] | 65.7 [58.3, 72.7] | 0.289 [0.224, 0.364] | 1.355 [1.155, 1.565] | 11.89 | 10.24 |
| abrupt_stop | gap OR TTC < 1.5 s | 23.0 [15.7, 30.7] | 65.7 [58.0, 72.7] | 0.330 [0.258, 0.410] | 1.348 [1.146, 1.558] | 13.46 | 12.83 |

Paired differences vs current trigger (scene-level, mean over seeds):

| Script | Variant | collision (pp) | reaction rate (pp) | lateral dev. (m) | clearance (m) |
|---|---|---|---|---|---|
| head_on | gap OR TTC < 1.0 s | -1.3 [-4.3, 1.7] | 5.3 [1.0, 10.0] | 0.042 [0.014, 0.074] | -0.003 [-0.016, 0.008] |
| head_on | gap OR TTC < 1.5 s | -1.7 [-5.3, 2.3] | 5.0 [-0.0, 10.3] | 0.054 [0.026, 0.088] | -0.003 [-0.019, 0.010] |
| crossing | gap OR TTC < 1.0 s | 1.3 [-0.3, 3.3] | 3.0 [-1.0, 7.3] | 0.009 [-0.023, 0.046] | -0.003 [-0.014, 0.007] |
| crossing | gap OR TTC < 1.5 s | 0.7 [-1.3, 2.7] | 2.7 [-1.7, 7.3] | 0.015 [-0.019, 0.052] | -0.009 [-0.018, -0.000] |
| abrupt_stop | gap OR TTC < 1.0 s | -0.7 [-2.3, 1.0] | 0.3 [-3.0, 3.7] | -0.020 [-0.068, 0.017] | 0.002 [-0.008, 0.013] |
| abrupt_stop | gap OR TTC < 1.5 s | -1.0 [-3.7, 1.7] | 0.3 [-3.3, 4.0] | 0.020 [-0.032, 0.067] | -0.005 [-0.018, 0.009] |
