# policy-v2 paired comparisons

### CMA-ES, STREAM† minus the other CMAES rows: original 270 test scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay (SFM, ORCA, SocialVAE) | +0.5 [-0.2, +1.2] | **+0.49 [+0.08, +0.99]** | **-0.43 [-0.66, -0.21]** | **-0.050 [-0.073, -0.030]** | **+0.054 [+0.021, +0.090]** |
| CMA-ES, SFM (Replay, ORCA, SocialVAE) | -0.0 [-0.9, +0.9] | +0.29 [-0.58, +1.15] | **-0.52 [-0.64, -0.42]** | **-0.078 [-0.089, -0.068]** | -0.004 [-0.043, +0.035] |
| CMA-ES, ORCA (Replay, SFM, SocialVAE) | +0.1 [-0.7, +1.0] | +0.45 [-0.08, +1.03] | **-0.96 [-1.17, -0.77]** | **-0.013 [-0.027, -0.001]** | +0.027 [-0.004, +0.057] |
| CMA-ES, SocialVAE (Replay, SFM, ORCA) | **+4.5 [+2.8, +6.5]** | -0.00 [-0.58, +0.49] | **-2.69 [-3.10, -2.31]** | **-0.134 [-0.161, -0.107]** | **+0.075 [+0.047, +0.108]** |
| CMA-ES, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | +0.2 [-0.3, +0.7] | -0.06 [-0.56, +0.40] | **-0.20 [-0.29, -0.13]** | **-0.010 [-0.017, -0.004]** | **+0.019 [+0.001, +0.038]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +0.6 [-0.3, +1.8] | +0.46 [-0.22, +1.14] | -0.06 [-0.22, +0.09] | **-0.025 [-0.037, -0.013]** | **+0.063 [+0.031, +0.094]** |

### CMA-ES, STREAM† minus the other CMAES rows: 160 hard scenes (4 kinds x 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay (SFM, ORCA, SocialVAE) | **+10.3 [+6.7, +14.1]** | **+3.89 [+1.87, +6.04]** | **-1.88 [-2.45, -1.34]** | **-0.208 [-0.261, -0.159]** | +0.011 [-0.058, +0.082] |
| CMA-ES, SFM (Replay, ORCA, SocialVAE) | +2.9 [-0.0, +5.9] | -0.76 [-3.75, +2.15] | **-1.79 [-2.15, -1.45]** | **-0.185 [-0.218, -0.155]** | **+0.099 [+0.007, +0.192]** |
| CMA-ES, ORCA (Replay, SFM, SocialVAE) | **+10.6 [+6.7, +14.5]** | **+5.56 [+2.85, +8.33]** | **-3.06 [-3.69, -2.46]** | **-0.136 [-0.175, -0.098]** | -0.024 [-0.109, +0.059] |
| CMA-ES, SocialVAE (Replay, SFM, ORCA) | **+38.4 [+33.1, +43.8]** | +0.90 [-1.53, +3.33] | **-6.26 [-7.03, -5.51]** | **-0.365 [-0.429, -0.306]** | **+0.342 [+0.256, +0.428]** |
| CMA-ES, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | +1.7 [-0.4, +3.9] | **+2.03 [+0.31, +3.75]** | **-1.25 [-1.55, -0.96]** | **-0.102 [-0.127, -0.077]** | -0.012 [-0.065, +0.041] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+3.7 [+0.8, +6.8]** | **+5.16 [+2.92, +7.45]** | **-0.74 [-1.21, -0.28]** | **-0.104 [-0.146, -0.064]** | -0.037 [-0.107, +0.033] |

### CMA-ES, STREAM† minus the other CMAES rows: 130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay (SFM, ORCA, SocialVAE) | +0.3 [-1.5, +2.1] | **+1.20 [+0.17, +2.22]** | **-0.31 [-0.61, -0.02]** | **-0.046 [-0.074, -0.019]** | -0.032 [-0.070, +0.004] |
| CMA-ES, SFM (Replay, ORCA, SocialVAE) | +1.2 [-0.6, +3.1] | +0.00 [-1.45, +1.45] | **-0.66 [-0.92, -0.41]** | **-0.076 [-0.096, -0.056]** | +0.013 [-0.040, +0.068] |
| CMA-ES, ORCA (Replay, SFM, SocialVAE) | **+10.3 [+6.4, +14.3]** | +0.00 [-1.71, +1.62] | **-1.92 [-2.42, -1.45]** | -0.012 [-0.037, +0.011] | **+0.089 [+0.026, +0.154]** |
| CMA-ES, SocialVAE (Replay, SFM, ORCA) | **+24.8 [+18.9, +30.9]** | -0.51 [-2.05, +0.77] | **-4.32 [-5.02, -3.64]** | **-0.175 [-0.213, -0.139]** | **+0.239 [+0.168, +0.313]** |
| CMA-ES, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | +1.4 [-0.3, +3.3] | +0.26 [-0.64, +1.15] | **-0.71 [-0.96, -0.49]** | **-0.042 [-0.063, -0.023]** | +0.001 [-0.030, +0.031] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+2.3 [+0.3, +4.5]** | -0.32 [-1.99, +1.28] | +0.17 [-0.24, +0.55] | +0.015 [-0.007, +0.037] | +0.023 [-0.029, +0.078] |

### CMA-ES, STREAM† minus the other CMAES rows: all 430 base + hard scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay (SFM, ORCA, SocialVAE) | **+4.1 [+2.7, +5.7]** | **+1.76 [+0.90, +2.61]** | **-0.96 [-1.23, -0.71]** | **-0.108 [-0.134, -0.085]** | **+0.038 [+0.005, +0.073]** |
| CMA-ES, SFM (Replay, ORCA, SocialVAE) | +1.1 [-0.1, +2.3] | -0.10 [-1.32, +1.09] | **-0.99 [-1.15, -0.84]** | **-0.118 [-0.133, -0.104]** | +0.034 [-0.007, +0.077] |
| CMA-ES, ORCA (Replay, SFM, SocialVAE) | **+4.0 [+2.4, +5.7]** | **+2.35 [+1.24, +3.49]** | **-1.72 [-2.00, -1.45]** | **-0.058 [-0.076, -0.040]** | +0.008 [-0.029, +0.045] |
| CMA-ES, SocialVAE (Replay, SFM, ORCA) | **+17.1 [+14.3, +19.9]** | +0.34 [-0.65, +1.29] | **-3.88 [-4.28, -3.48]** | **-0.212 [-0.242, -0.183]** | **+0.175 [+0.137, +0.214]** |
| CMA-ES, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | +0.8 [-0.1, +1.6] | **+0.72 [+0.00, +1.43]** | **-0.59 [-0.72, -0.46]** | **-0.044 [-0.055, -0.033]** | +0.008 [-0.015, +0.031] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+1.8 [+0.5, +3.1]** | **+2.21 [+1.26, +3.18]** | **-0.31 [-0.51, -0.11]** | **-0.053 [-0.071, -0.037]** | +0.026 [-0.008, +0.059] |

### PPO-subgoal, STREAM† minus the other PPO rows: original 270 test scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| PPO-subgoal, Replay (SFM, ORCA, SocialVAE) | -0.2 [-0.7, +0.2] | +0.08 [-0.12, +0.29] | -0.05 [-0.12, +0.01] | -0.006 [-0.012, +0.000] | -0.001 [-0.013, +0.011] |
| PPO-subgoal, SFM (Replay, ORCA, SocialVAE) | -0.1 [-0.6, +0.5] | +0.00 [-0.25, +0.25] | -0.05 [-0.14, +0.04] | -0.008 [-0.016, +0.000] | +0.011 [-0.003, +0.026] |
| PPO-subgoal, ORCA (Replay, SFM, SocialVAE) | -0.4 [-0.9, +0.1] | +0.16 [-0.21, +0.58] | -0.02 [-0.08, +0.04] | -0.003 [-0.008, +0.002] | -0.003 [-0.018, +0.011] |
| PPO-subgoal, SocialVAE (Replay, SFM, ORCA) | **-0.7 [-1.4, -0.2]** | +0.12 [+0.00, +0.29] | -0.04 [-0.13, +0.05] | -0.004 [-0.012, +0.003] | -0.008 [-0.017, +0.001] |
| PPO-subgoal, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | -0.1 [-0.6, +0.3] | -0.12 [-0.37, +0.09] | -0.02 [-0.08, +0.04] | -0.001 [-0.007, +0.005] | +0.005 [-0.006, +0.016] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | -0.1 [-0.7, +0.5] | +0.15 [-0.25, +0.68] | +0.03 [-0.01, +0.08] | +0.002 [-0.002, +0.005] | -0.005 [-0.022, +0.010] |

### PPO-subgoal, STREAM† minus the other PPO rows: 160 hard scenes (4 kinds x 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| PPO-subgoal, Replay (SFM, ORCA, SocialVAE) | -1.1 [-2.6, +0.3] | +0.21 [-0.76, +1.25] | **-0.24 [-0.47, -0.00]** | **-0.028 [-0.047, -0.010]** | -0.001 [-0.035, +0.030] |
| PPO-subgoal, SFM (Replay, ORCA, SocialVAE) | **+2.2 [+0.3, +4.2]** | -0.62 [-2.08, +0.83] | -0.18 [-0.47, +0.11] | **-0.030 [-0.055, -0.005]** | +0.037 [-0.006, +0.082] |
| PPO-subgoal, ORCA (Replay, SFM, SocialVAE) | +0.1 [-1.4, +1.5] | **+1.18 [+0.07, +2.43]** | -0.04 [-0.26, +0.17] | -0.003 [-0.018, +0.012] | -0.025 [-0.060, +0.009] |
| PPO-subgoal, SocialVAE (Replay, SFM, ORCA) | +0.3 [-1.2, +1.7] | -0.56 [-1.60, +0.35] | -0.13 [-0.36, +0.09] | -0.011 [-0.029, +0.005] | +0.024 [-0.003, +0.053] |
| PPO-subgoal, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | +0.0 [-1.3, +1.3] | +0.10 [-0.94, +1.25] | **-0.24 [-0.48, -0.02]** | **-0.032 [-0.051, -0.014]** | +0.014 [-0.019, +0.045] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +0.9 [-0.2, +2.1] | -0.89 [-1.98, +0.10] | +0.13 [-0.05, +0.31] | +0.010 [-0.005, +0.026] | +0.025 [-0.002, +0.055] |

### PPO-subgoal, STREAM† minus the other PPO rows: 130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| PPO-subgoal, Replay (SFM, ORCA, SocialVAE) | -0.6 [-1.6, +0.3] | +0.43 [+0.00, +0.94] | -0.18 [-0.37, +0.01] | **-0.026 [-0.038, -0.015]** | -0.004 [-0.021, +0.013] |
| PPO-subgoal, SFM (Replay, ORCA, SocialVAE) | +0.0 [-1.7, +1.6] | +0.34 [-0.43, +1.20] | -0.02 [-0.28, +0.26] | **-0.016 [-0.030, -0.003]** | -0.002 [-0.033, +0.026] |
| PPO-subgoal, ORCA (Replay, SFM, SocialVAE) | +0.4 [-0.9, +1.8] | +0.43 [-0.43, +1.37] | -0.05 [-0.27, +0.15] | -0.002 [-0.014, +0.008] | -0.004 [-0.033, +0.023] |
| PPO-subgoal, SocialVAE (Replay, SFM, ORCA) | -0.8 [-2.1, +0.6] | +0.43 [-0.17, +1.20] | -0.14 [-0.36, +0.08] | -0.009 [-0.020, +0.001] | -0.012 [-0.036, +0.010] |
| PPO-subgoal, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | -0.4 [-1.5, +0.5] | +0.32 [-0.32, +1.03] | -0.10 [-0.23, +0.03] | **-0.018 [-0.028, -0.009]** | -0.004 [-0.027, +0.018] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +0.1 [-1.2, +1.2] | +0.26 [-0.51, +1.35] | **+0.21 [+0.08, +0.36]** | **+0.013 [+0.006, +0.021]** | -0.014 [-0.045, +0.010] |

### PPO-subgoal, STREAM† minus the other PPO rows: all 430 base + hard scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| PPO-subgoal, Replay (SFM, ORCA, SocialVAE) | -0.6 [-1.2, +0.1] | +0.13 [-0.26, +0.54] | **-0.12 [-0.22, -0.03]** | **-0.014 [-0.022, -0.006]** | -0.001 [-0.016, +0.013] |
| PPO-subgoal, SFM (Replay, ORCA, SocialVAE) | +0.8 [-0.0, +1.6] | -0.23 [-0.80, +0.31] | -0.10 [-0.21, +0.02] | **-0.016 [-0.026, -0.005]** | **+0.021 [+0.003, +0.040]** |
| PPO-subgoal, ORCA (Replay, SFM, SocialVAE) | -0.2 [-0.8, +0.4] | **+0.54 [+0.05, +1.09]** | -0.03 [-0.11, +0.05] | -0.003 [-0.009, +0.003] | -0.011 [-0.027, +0.004] |
| PPO-subgoal, SocialVAE (Replay, SFM, ORCA) | -0.3 [-1.0, +0.3] | -0.13 [-0.52, +0.23] | -0.07 [-0.17, +0.03] | -0.007 [-0.015, +0.001] | +0.004 [-0.008, +0.017] |
| PPO-subgoal, STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | -0.1 [-0.6, +0.5] | -0.04 [-0.47, +0.41] | **-0.10 [-0.20, -0.01]** | **-0.012 [-0.020, -0.004]** | +0.008 [-0.006, +0.022] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +0.3 [-0.3, +0.9] | -0.23 [-0.70, +0.25] | +0.07 [-0.00, +0.14] | +0.005 [-0.001, +0.011] | +0.006 [-0.009, +0.021] |

### CMA-ES (hard training), STREAM† minus the other CMAESHARD rows: original 270 test scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | +0.3 [-0.2, +0.8] | -0.08 [-0.49, +0.33] | **-0.28 [-0.36, -0.19]** | -0.005 [-0.012, +0.003] | **+0.029 [+0.009, +0.048]** |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | +0.0 [-0.7, +0.9] | -0.25 [-0.95, +0.45] | **-0.20 [-0.28, -0.12]** | **-0.015 [-0.023, -0.007]** | **-0.042 [-0.077, -0.008]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | **+1.0 [+0.4, +1.8]** | **-0.70 [-1.36, -0.08]** | **-0.47 [-0.56, -0.38]** | **+0.022 [+0.013, +0.033]** | **+0.052 [+0.025, +0.081]** |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+1.6 [+0.5, +3.0]** | +0.16 [-0.08, +0.49] | **-0.85 [-1.01, -0.70]** | **-0.043 [-0.056, -0.031]** | **+0.019 [+0.002, +0.036]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | -0.2 [-0.6, +0.2] | +0.03 [-0.28, +0.34] | **-0.09 [-0.13, -0.05]** | +0.003 [-0.000, +0.008] | +0.005 [-0.005, +0.016] |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | +0.3 [-0.3, +1.0] | -0.19 [-0.68, +0.28] | **-0.31 [-0.38, -0.24]** | **+0.007 [+0.002, +0.015]** | +0.017 [-0.001, +0.037] |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | +0.6 [-0.1, +1.3] | -0.31 [-0.83, +0.19] | **-2.14 [-2.27, -2.00]** | **+0.016 [+0.006, +0.026]** | **+0.034 [+0.008, +0.059]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+0.9 [+0.1, +1.9]** | +0.06 [-0.34, +0.43] | **-0.30 [-0.42, -0.19]** | **-0.023 [-0.033, -0.014]** | **+0.042 [+0.025, +0.062]** |

### CMA-ES (hard training), STREAM† minus the other CMAESHARD rows: 160 hard scenes (4 kinds x 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | +1.7 [-0.1, +3.7] | +0.21 [-1.18, +1.60] | **-0.68 [-0.96, -0.42]** | -0.019 [-0.047, +0.008] | +0.019 [-0.027, +0.066] |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | **+3.8 [+1.1, +6.5]** | **-7.29 [-10.21, -4.58]** | -0.10 [-0.47, +0.29] | **+0.035 [+0.005, +0.067]** | **+0.196 [+0.113, +0.282]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | **+3.5 [+0.7, +6.4]** | **-4.31 [-6.60, -2.15]** | **-0.84 [-1.21, -0.49]** | **+0.052 [+0.024, +0.081]** | **+0.139 [+0.069, +0.214]** |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+12.3 [+9.3, +15.5]** | -0.76 [-2.43, +0.90] | **-2.64 [-3.11, -2.18]** | **-0.168 [-0.208, -0.130]** | **+0.145 [+0.090, +0.203]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | -0.5 [-1.9, +1.0] | -0.78 [-1.98, +0.47] | **-0.30 [-0.57, -0.06]** | +0.003 [-0.022, +0.028] | +0.019 [-0.017, +0.055] |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | +0.8 [-0.8, +2.6] | -0.78 [-2.03, +0.47] | **-0.41 [-0.64, -0.18]** | **+0.037 [+0.018, +0.057]** | +0.026 [-0.014, +0.067] |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | **+4.5 [+2.1, +7.1]** | **-1.88 [-3.70, -0.16]** | **-2.26 [-2.64, -1.89]** | **+0.039 [+0.011, +0.068]** | **+0.097 [+0.036, +0.162]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+5.6 [+2.9, +8.5]** | +0.36 [-1.51, +2.24] | **-1.05 [-1.52, -0.62]** | **-0.068 [-0.104, -0.034]** | **+0.077 [+0.013, +0.141]** |

### CMA-ES (hard training), STREAM† minus the other CMAESHARD rows: 130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | **+3.9 [+2.1, +6.0]** | -0.26 [-0.94, +0.43] | **-0.55 [-0.78, -0.33]** | +0.002 [-0.014, +0.017] | **+0.049 [+0.023, +0.075]** |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | **+3.2 [+0.9, +5.8]** | **-2.31 [-4.19, -0.60]** | **-0.85 [-1.17, -0.55]** | **-0.039 [-0.060, -0.018]** | **+0.110 [+0.049, +0.176]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | **+5.8 [+3.4, +8.5]** | -0.68 [-1.97, +0.60] | **-1.18 [-1.53, -0.84]** | **+0.031 [+0.007, +0.059]** | **+0.078 [+0.033, +0.124]** |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+4.0 [+1.5, +6.8]** | +0.17 [-0.77, +1.11] | **-1.56 [-1.92, -1.23]** | **-0.083 [-0.109, -0.058]** | **+0.042 [+0.003, +0.082]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **+1.5 [+0.1, +2.8]** | -0.51 [-1.35, +0.32] | **-0.21 [-0.35, -0.08]** | **+0.015 [+0.005, +0.026]** | **+0.027 [+0.000, +0.054]** |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | **+4.7 [+2.8, +6.9]** | -0.77 [-1.86, +0.19] | **-0.69 [-0.93, -0.47]** | **+0.028 [+0.014, +0.045]** | **+0.060 [+0.023, +0.101]** |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | **+6.5 [+4.0, +9.3]** | -0.83 [-2.12, +0.32] | **-2.29 [-2.58, -2.01]** | **+0.045 [+0.027, +0.065]** | **+0.098 [+0.053, +0.145]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+4.6 [+1.9, +7.7]** | -0.90 [-2.63, +0.71] | **-0.40 [-0.73, -0.10]** | +0.010 [-0.007, +0.027] | **+0.065 [+0.008, +0.127]** |

### CMA-ES (hard training), STREAM† minus the other CMAESHARD rows: all 430 base + hard scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | **+0.8 [+0.1, +1.6]** | +0.03 [-0.54, +0.59] | **-0.43 [-0.54, -0.31]** | -0.010 [-0.022, +0.001] | **+0.025 [+0.005, +0.046]** |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | **+1.4 [+0.3, +2.6]** | **-2.87 [-4.06, -1.71]** | **-0.16 [-0.30, -0.01]** | +0.003 [-0.009, +0.016] | **+0.046 [+0.007, +0.086]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | **+1.9 [+0.8, +3.1]** | **-2.04 [-3.00, -1.11]** | **-0.61 [-0.76, -0.46]** | **+0.033 [+0.021, +0.046]** | **+0.084 [+0.052, +0.118]** |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+5.6 [+4.1, +7.1]** | -0.18 [-0.83, +0.44] | **-1.50 [-1.73, -1.29]** | **-0.089 [-0.107, -0.072]** | **+0.066 [+0.042, +0.091]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | -0.3 [-0.9, +0.3] | -0.27 [-0.76, +0.21] | **-0.17 [-0.27, -0.08]** | +0.003 [-0.006, +0.013] | +0.011 [-0.004, +0.025] |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | +0.5 [-0.3, +1.3] | -0.41 [-0.95, +0.14] | **-0.34 [-0.44, -0.25]** | **+0.018 [+0.010, +0.027]** | **+0.021 [+0.002, +0.040]** |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | **+2.1 [+1.0, +3.1]** | **-0.89 [-1.63, -0.17]** | **-2.18 [-2.35, -2.02]** | **+0.024 [+0.012, +0.037]** | **+0.057 [+0.029, +0.086]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+2.7 [+1.5, +3.9]** | +0.17 [-0.56, +0.93] | **-0.57 [-0.76, -0.39]** | **-0.040 [-0.054, -0.026]** | **+0.055 [+0.029, +0.082]** |

### CMA-ES (hard training), STREAM-rf+sp10 minus the other CMAESHARD rows: original 270 test scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | +0.2 [-0.4, +0.8] | -0.12 [-0.62, +0.45] | +0.03 [-0.05, +0.12] | **-0.012 [-0.018, -0.007]** | +0.015 [-0.008, +0.037] |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | -0.2 [-1.0, +0.5] | -0.12 [-0.78, +0.53] | +0.08 [-0.02, +0.17] | **-0.024 [-0.031, -0.017]** | **-0.055 [-0.089, -0.022]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | **+0.7 [+0.1, +1.4]** | -0.49 [-1.23, +0.25] | **-0.16 [-0.22, -0.09]** | **+0.014 [+0.010, +0.019]** | **+0.033 [+0.007, +0.061]** |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | +1.1 [-0.3, +2.6] | **+0.62 [+0.16, +1.15]** | **-0.52 [-0.67, -0.39]** | **-0.049 [-0.061, -0.039]** | -0.006 [-0.030, +0.016] |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | -0.3 [-1.0, +0.3] | +0.19 [-0.28, +0.68] | **+0.31 [+0.24, +0.38]** | **-0.007 [-0.015, -0.002]** | -0.017 [-0.037, +0.001] |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **-0.5 [-1.0, -0.0]** | +0.22 [-0.09, +0.56] | **+0.21 [+0.16, +0.27]** | -0.004 [-0.010, +0.001] | -0.012 [-0.026, +0.001] |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | +0.3 [-0.3, +1.0] | -0.12 [-0.74, +0.49] | **-1.83 [-1.94, -1.72]** | **+0.008 [+0.002, +0.015]** | +0.016 [-0.010, +0.043] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +0.6 [-0.4, +1.8] | +0.25 [-0.25, +0.71] | +0.01 [-0.12, +0.13] | **-0.031 [-0.040, -0.022]** | **+0.025 [+0.002, +0.048]** |

### CMA-ES (hard training), STREAM-rf+sp10 minus the other CMAESHARD rows: 160 hard scenes (4 kinds x 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | +1.5 [-0.3, +3.4] | +0.62 [-0.62, +1.88] | -0.24 [-0.50, +0.02] | **-0.050 [-0.075, -0.027]** | +0.002 [-0.040, +0.044] |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | **+3.1 [+0.6, +5.6]** | **-6.32 [-8.82, -3.89]** | +0.20 [-0.17, +0.59] | -0.006 [-0.034, +0.024] | **+0.177 [+0.100, +0.257]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | **+2.2 [+0.1, +4.3]** | **-3.26 [-5.07, -1.53]** | **-0.36 [-0.63, -0.07]** | **+0.025 [+0.004, +0.049]** | **+0.096 [+0.035, +0.156]** |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+11.1 [+8.3, +14.1]** | -0.07 [-1.67, +1.46] | **-2.22 [-2.68, -1.78]** | **-0.202 [-0.243, -0.162]** | **+0.118 [+0.066, +0.173]** |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | -0.8 [-2.6, +0.8] | +0.78 [-0.47, +2.03] | **+0.41 [+0.18, +0.64]** | **-0.037 [-0.057, -0.018]** | -0.026 [-0.067, +0.014] |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | -1.3 [-3.0, +0.3] | +0.00 [-1.25, +1.30] | +0.11 [-0.14, +0.33] | **-0.034 [-0.055, -0.016]** | -0.007 [-0.049, +0.034] |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | **+3.7 [+1.8, +5.6]** | -1.09 [-2.66, +0.42] | **-1.83 [-2.13, -1.53]** | +0.002 [-0.016, +0.021] | **+0.071 [+0.020, +0.124]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+4.8 [+2.2, +7.6]** | +1.15 [-0.68, +2.97] | **-0.71 [-1.16, -0.28]** | **-0.101 [-0.137, -0.067]** | +0.050 [-0.008, +0.109] |

### CMA-ES (hard training), STREAM-rf+sp10 minus the other CMAESHARD rows: 130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | -0.2 [-1.8, +1.4] | +0.17 [-0.77, +1.28] | +0.11 [-0.12, +0.37] | **-0.028 [-0.042, -0.014]** | -0.001 [-0.041, +0.034] |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | -1.4 [-3.6, +0.9] | **-1.62 [-3.33, -0.09]** | -0.19 [-0.53, +0.13] | **-0.066 [-0.086, -0.048]** | **+0.058 [+0.005, +0.114]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | +1.2 [-0.6, +3.1] | +0.17 [-1.20, +1.54] | **-0.55 [-0.83, -0.28]** | -0.006 [-0.021, +0.008] | +0.016 [-0.028, +0.060] |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | -1.4 [-3.9, +1.1] | **+1.28 [+0.17, +2.65]** | **-0.75 [-1.15, -0.38]** | **-0.103 [-0.129, -0.078]** | -0.033 [-0.086, +0.014] |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | **-4.7 [-6.9, -2.8]** | +0.77 [-0.19, +1.86] | **+0.69 [+0.47, +0.93]** | **-0.028 [-0.045, -0.014]** | **-0.060 [-0.101, -0.023]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **-3.2 [-5.2, -1.5]** | +0.26 [-0.64, +1.15] | **+0.48 [+0.28, +0.69]** | **-0.013 [-0.025, -0.003]** | -0.033 [-0.066, +0.000] |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | **+1.8 [+0.2, +3.6]** | -0.06 [-1.35, +1.15] | **-1.60 [-1.81, -1.38]** | **+0.017 [+0.008, +0.026]** | +0.038 [-0.003, +0.080] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | -0.1 [-2.6, +2.7] | -0.13 [-1.79, +1.41] | +0.28 [-0.07, +0.62] | **-0.018 [-0.034, -0.003]** | +0.005 [-0.051, +0.064] |

### CMA-ES (hard training), STREAM-rf+sp10 minus the other CMAESHARD rows: all 430 base + hard scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | +0.7 [-0.1, +1.5] | +0.16 [-0.39, +0.72] | -0.07 [-0.18, +0.04] | **-0.026 [-0.036, -0.017]** | +0.010 [-0.010, +0.030] |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | +1.0 [-0.1, +2.0] | **-2.43 [-3.46, -1.40]** | +0.12 [-0.03, +0.28] | **-0.017 [-0.028, -0.006]** | +0.032 [-0.006, +0.069] |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | **+1.3 [+0.4, +2.1]** | **-1.52 [-2.35, -0.72]** | **-0.23 [-0.34, -0.12]** | **+0.018 [+0.010, +0.027]** | **+0.056 [+0.028, +0.085]** |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+4.8 [+3.3, +6.3]** | +0.36 [-0.31, +1.01] | **-1.14 [-1.36, -0.94]** | **-0.105 [-0.123, -0.087]** | **+0.040 [+0.015, +0.066]** |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | -0.5 [-1.3, +0.3] | +0.41 [-0.14, +0.95] | **+0.34 [+0.25, +0.44]** | **-0.018 [-0.027, -0.010]** | **-0.021 [-0.040, -0.002]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **-0.8 [-1.4, -0.1]** | +0.14 [-0.37, +0.64] | **+0.17 [+0.08, +0.27]** | **-0.015 [-0.024, -0.008]** | -0.010 [-0.027, +0.007] |
| CMA-ES (hard training), STREAM-ro30+sp10 (Replay, SFM, ORCA, SocialVAE) | **+1.6 [+0.8, +2.4]** | -0.48 [-1.18, +0.19] | **-1.83 [-1.96, -1.70]** | +0.006 [-0.002, +0.014] | **+0.037 [+0.012, +0.063]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | **+2.2 [+1.0, +3.4]** | +0.58 [-0.16, +1.34] | **-0.25 [-0.44, -0.07]** | **-0.056 [-0.071, -0.042]** | **+0.034 [+0.008, +0.061]** |

### CMA-ES (hard training), STREAM-ro30+sp10 minus the other CMAESHARD rows: original 270 test scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | -0.1 [-0.7, +0.4] | +0.08 [-0.37, +0.53] | **+1.84 [+1.72, +1.96]** | **-0.023 [-0.032, -0.014]** | +0.000 [-0.024, +0.025] |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | **-0.8 [-1.6, -0.0]** | +0.16 [-0.62, +0.95] | **+1.91 [+1.78, +2.05]** | **-0.031 [-0.040, -0.022]** | **-0.063 [-0.099, -0.027]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | +0.3 [-0.5, +1.1] | -0.33 [-1.07, +0.45] | **+1.65 [+1.56, +1.75]** | +0.005 [-0.001, +0.012] | +0.018 [-0.016, +0.051] |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | +1.1 [-0.2, +2.6] | **+0.45 [+0.12, +0.86]** | **+1.35 [+1.17, +1.53]** | **-0.056 [-0.069, -0.043]** | **-0.032 [-0.054, -0.010]** |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | -0.6 [-1.3, +0.1] | +0.31 [-0.19, +0.83] | **+2.14 [+2.00, +2.27]** | **-0.016 [-0.026, -0.006]** | **-0.034 [-0.059, -0.008]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **-0.8 [-1.3, -0.3]** | +0.34 [-0.12, +0.86] | **+2.04 [+1.93, +2.16]** | **-0.013 [-0.021, -0.004]** | **-0.028 [-0.051, -0.006]** |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | -0.3 [-1.0, +0.3] | +0.12 [-0.49, +0.74] | **+1.83 [+1.72, +1.94]** | **-0.008 [-0.015, -0.002]** | -0.016 [-0.043, +0.010] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +0.3 [-0.6, +1.4] | +0.37 [-0.22, +0.99] | **+1.84 [+1.67, +2.00]** | **-0.039 [-0.051, -0.028]** | +0.009 [-0.020, +0.038] |

### CMA-ES (hard training), STREAM-ro30+sp10 minus the other CMAESHARD rows: 160 hard scenes (4 kinds x 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | -1.9 [-4.2, +0.3] | **+1.88 [+0.28, +3.54]** | **+1.58 [+1.26, +1.91]** | **-0.057 [-0.085, -0.031]** | **-0.072 [-0.131, -0.014]** |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | -1.3 [-4.6, +1.9] | **-4.79 [-7.92, -1.74]** | **+2.29 [+1.85, +2.74]** | +0.011 [-0.024, +0.046] | **+0.097 [+0.001, +0.196]** |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | -1.6 [-3.8, +0.6] | **-1.94 [-3.82, -0.14]** | **+1.38 [+1.05, +1.72]** | +0.016 [-0.006, +0.039] | +0.019 [-0.039, +0.079] |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+7.9 [+4.9, +11.0]** | +0.21 [-1.46, +1.94] | -0.36 [-0.86, +0.11] | **-0.205 [-0.247, -0.165]** | **+0.066 [+0.012, +0.122]** |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | **-4.5 [-7.1, -2.1]** | **+1.88 [+0.16, +3.70]** | **+2.26 [+1.89, +2.64]** | **-0.039 [-0.068, -0.011]** | **-0.097 [-0.162, -0.036]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **-5.0 [-7.3, -2.9]** | +1.09 [-0.47, +2.76] | **+1.93 [+1.59, +2.26]** | **-0.037 [-0.062, -0.014]** | **-0.078 [-0.136, -0.022]** |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | **-3.7 [-5.6, -1.8]** | +1.09 [-0.42, +2.66] | **+1.83 [+1.53, +2.13]** | -0.002 [-0.021, +0.016] | **-0.071 [-0.124, -0.020]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +1.1 [-1.9, +4.1] | **+2.24 [+0.21, +4.38]** | **+1.19 [+0.68, +1.68]** | **-0.102 [-0.143, -0.062]** | -0.020 [-0.089, +0.047] |

### CMA-ES (hard training), STREAM-ro30+sp10 minus the other CMAESHARD rows: 130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | **-2.0 [-3.6, -0.4]** | +0.51 [-0.43, +1.62] | **+1.71 [+1.45, +1.97]** | **-0.045 [-0.062, -0.030]** | **-0.045 [-0.084, -0.009]** |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | **-3.7 [-6.8, -0.7]** | -1.45 [-3.50, +0.60] | **+1.49 [+1.14, +1.81]** | **-0.076 [-0.096, -0.057]** | +0.006 [-0.066, +0.078] |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | -0.3 [-2.1, +1.4] | +0.26 [-1.11, +1.62] | **+1.08 [+0.79, +1.34]** | **-0.021 [-0.037, -0.008]** | -0.022 [-0.067, +0.022] |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **-2.9 [-5.8, -0.1]** | +0.94 [-0.26, +2.39] | **+0.71 [+0.27, +1.10]** | **-0.128 [-0.160, -0.101]** | **-0.051 [-0.104, -0.003]** |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | **-6.5 [-9.3, -4.0]** | +0.83 [-0.32, +2.12] | **+2.29 [+2.01, +2.58]** | **-0.045 [-0.065, -0.027]** | **-0.098 [-0.145, -0.053]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **-5.0 [-7.3, -2.9]** | +0.32 [-0.83, +1.54] | **+2.07 [+1.84, +2.32]** | **-0.030 [-0.044, -0.018]** | **-0.071 [-0.114, -0.031]** |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | **-1.8 [-3.6, -0.2]** | +0.06 [-1.15, +1.35] | **+1.60 [+1.38, +1.81]** | **-0.017 [-0.026, -0.008]** | -0.038 [-0.080, +0.003] |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | -1.9 [-4.7, +1.0] | -0.06 [-1.86, +1.73] | **+1.86 [+1.47, +2.22]** | **-0.035 [-0.053, -0.019]** | -0.033 [-0.093, +0.027] |

### CMA-ES (hard training), STREAM-ro30+sp10 minus the other CMAESHARD rows: all 430 base + hard scenes

Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; 95% bootstrap CI over scenes. Bold = CI excludes 0.

| vs (crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES (hard training), Replay (SFM, ORCA, SocialVAE) | -0.8 [-1.7, +0.2] | **+0.75 [+0.08, +1.42]** | **+1.74 [+1.60, +1.88]** | **-0.035 [-0.047, -0.024]** | -0.027 [-0.054, +0.000] |
| CMA-ES (hard training), SFM (Replay, ORCA, SocialVAE) | -1.0 [-2.3, +0.3] | **-1.68 [-2.97, -0.44]** | **+2.05 [+1.86, +2.24]** | **-0.016 [-0.030, -0.002]** | -0.004 [-0.046, +0.039] |
| CMA-ES (hard training), ORCA (Replay, SFM, SocialVAE) | -0.4 [-1.4, +0.5] | **-0.93 [-1.76, -0.10]** | **+1.55 [+1.42, +1.69]** | **+0.009 [+0.000, +0.018]** | +0.018 [-0.012, +0.048] |
| CMA-ES (hard training), SocialVAE (Replay, SFM, ORCA) | **+3.6 [+2.2, +5.1]** | +0.36 [-0.31, +1.03] | **+0.73 [+0.49, +0.95]** | **-0.110 [-0.130, -0.092]** | +0.005 [-0.020, +0.030] |
| CMA-ES (hard training), STREAM† (Replay, SFM, ORCA, SocialVAE) | **-2.1 [-3.1, -1.0]** | **+0.89 [+0.17, +1.63]** | **+2.18 [+2.02, +2.35]** | **-0.024 [-0.037, -0.012]** | **-0.057 [-0.086, -0.029]** |
| CMA-ES (hard training), STREAM goal-free (Replay, SFM, ORCA, SocialVAE) | **-2.3 [-3.3, -1.5]** | +0.62 [-0.04, +1.30] | **+2.00 [+1.86, +2.14]** | **-0.021 [-0.032, -0.011]** | **-0.047 [-0.072, -0.022]** |
| CMA-ES (hard training), STREAM-rf+sp10 (Replay, SFM, ORCA, SocialVAE) | **-1.6 [-2.4, -0.8]** | +0.48 [-0.19, +1.18] | **+1.83 [+1.70, +1.96]** | -0.006 [-0.014, +0.002] | **-0.037 [-0.063, -0.012]** |
| Old v4 (reference, no training here) (Replay, SFM, ORCA, SocialVAE) | +0.6 [-0.7, +1.9] | **+1.07 [+0.23, +1.94]** | **+1.61 [+1.39, +1.81]** | **-0.062 [-0.079, -0.045]** | -0.002 [-0.034, +0.029] |

### CMA-ES, STREAM† minus other rows, evaluated in Replay on the 130 recorded scenes

Replay is the training crowd of the Replay rows (not held out for them). Bold = CI excludes 0.

| vs | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay | +3.8 [-0.8, +9.0] | +0.00 [-3.33, +3.08] | -0.21 [-0.62, +0.18] | -0.032 [-0.069, +0.003] | +0.009 [-0.094, +0.121] |
| CMA-ES, SFM | +2.6 [-1.0, +6.4] | -1.79 [-5.13, +1.28] | **-0.77 [-1.15, -0.41]** | **-0.085 [-0.115, -0.056]** | +0.068 [-0.035, +0.179] |
| CMA-ES, ORCA | **+12.3 [+6.4, +18.5]** | +0.26 [-2.56, +3.08] | **-2.02 [-2.75, -1.37]** | -0.020 [-0.058, +0.016] | +0.078 [-0.022, +0.178] |
| CMA-ES, SocialVAE | **+23.6 [+16.4, +30.8]** | -0.26 [-3.33, +2.82] | **-4.38 [-5.25, -3.55]** | **-0.195 [-0.246, -0.148]** | **+0.196 [+0.092, +0.299]** |
| CMA-ES, STREAM goal-free | +2.8 [-0.8, +6.7] | -1.28 [-3.59, +1.03] | **-0.56 [-0.86, -0.26]** | **-0.025 [-0.049, -0.002]** | +0.036 [-0.035, +0.111] |
| PPO-subgoal, Replay | +2.6 [-1.0, +6.4] | +0.00 [-3.08, +3.08] | -0.38 [-0.97, +0.19] | -0.024 [-0.057, +0.009] | +0.019 [-0.075, +0.116] |
| PPO-subgoal, SFM | **+4.6 [+0.3, +9.0]** | -1.03 [-4.62, +2.31] | -0.28 [-0.87, +0.25] | -0.010 [-0.043, +0.021] | +0.055 [-0.045, +0.161] |
| PPO-subgoal, ORCA | **+6.7 [+1.8, +12.1]** | -0.77 [-4.36, +2.56] | +0.02 [-0.45, +0.44] | +0.008 [-0.019, +0.034] | +0.059 [-0.048, +0.176] |
| PPO-subgoal, SocialVAE | +3.6 [-0.3, +7.7] | -0.51 [-3.85, +2.82] | -0.62 [-1.28, +0.02] | -0.021 [-0.059, +0.016] | +0.044 [-0.057, +0.152] |
| PPO-subgoal, STREAM† | **+4.6 [+0.3, +9.5]** | -1.54 [-5.64, +2.31] | -0.37 [-0.97, +0.21] | -0.007 [-0.043, +0.027] | +0.065 [-0.048, +0.188] |
| PPO-subgoal, STREAM goal-free | +3.6 [-0.5, +7.9] | -0.77 [-4.10, +2.56] | -0.26 [-0.82, +0.28] | -0.016 [-0.050, +0.017] | +0.043 [-0.058, +0.147] |
| CMA-ES (hard training), Replay | +2.1 [-1.5, +5.9] | +1.03 [-1.54, +3.33] | +0.20 [-0.17, +0.59] | +0.014 [-0.012, +0.040] | -0.019 [-0.094, +0.059] |
| CMA-ES (hard training), SFM | +0.5 [-2.6, +3.8] | -2.31 [-5.38, +0.26] | -0.12 [-0.38, +0.11] | **-0.027 [-0.046, -0.010]** | +0.073 [-0.010, +0.164] |
| CMA-ES (hard training), ORCA | **+6.4 [+2.3, +10.8]** | -1.54 [-4.87, +1.28] | **-0.64 [-1.05, -0.25]** | **+0.032 [+0.011, +0.054]** | +0.079 [-0.006, +0.178] |
| CMA-ES (hard training), SocialVAE | +3.1 [-1.3, +7.7] | +0.51 [-2.31, +3.33] | **-1.20 [-1.73, -0.71]** | **-0.092 [-0.140, -0.054]** | +0.008 [-0.080, +0.096] |
| CMA-ES (hard training), STREAM† | -2.3 [-6.2, +1.5] | +0.26 [-2.56, +2.82] | **+0.56 [+0.12, +1.02]** | +0.006 [-0.030, +0.041] | -0.046 [-0.135, +0.044] |
| CMA-ES (hard training), STREAM goal-free | +1.3 [-2.6, +5.1] | -1.54 [-4.87, +1.54] | **+0.43 [+0.07, +0.81]** | **+0.030 [+0.004, +0.058]** | +0.025 [-0.072, +0.126] |
| CMA-ES (hard training), STREAM-rf+sp10 | +4.1 [-0.5, +8.7] | -1.54 [-5.13, +1.79] | +0.20 [-0.19, +0.61] | **+0.045 [+0.021, +0.069]** | +0.043 [-0.061, +0.155] |
| CMA-ES (hard training), STREAM-ro30+sp10 | **+5.9 [+1.5, +10.3]** | -0.77 [-4.10, +2.31] | **-1.58 [-1.98, -1.15]** | **+0.045 [+0.021, +0.072]** | +0.062 [-0.036, +0.165] |
| Old v4 (reference, no training here) | +5.4 [-0.0, +11.0] | -1.03 [-5.13, +2.56] | -0.01 [-0.53, +0.50] | +0.011 [-0.018, +0.042] | +0.049 [-0.067, +0.176] |

### PPO-subgoal, STREAM† minus other rows, evaluated in Replay on the 130 recorded scenes

Replay is the training crowd of the Replay rows (not held out for them). Bold = CI excludes 0.

| vs | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay | -0.8 [-5.6, +4.4] | +1.54 [-1.54, +4.62] | -0.15 [-0.59, +0.29] | **-0.042 [-0.071, -0.015]** | -0.056 [-0.163, +0.049] |
| CMA-ES, SFM | -2.1 [-6.9, +2.3] | -0.26 [-3.59, +3.33] | -0.44 [-1.07, +0.21] | **-0.076 [-0.113, -0.041]** | +0.003 [-0.115, +0.113] |
| CMA-ES, ORCA | **+7.7 [+1.5, +13.8]** | +1.79 [-1.79, +5.64] | **-1.51 [-2.24, -0.77]** | -0.006 [-0.041, +0.027] | +0.012 [-0.108, +0.127] |
| CMA-ES, SocialVAE | **+19.0 [+11.8, +26.7]** | +1.28 [-2.05, +4.87] | **-3.91 [-4.81, -3.07]** | **-0.174 [-0.220, -0.130]** | **+0.131 [+0.003, +0.253]** |
| CMA-ES, STREAM† | **-4.6 [-9.5, -0.3]** | +1.54 [-2.31, +5.64] | +0.37 [-0.21, +0.97] | +0.007 [-0.027, +0.043] | -0.065 [-0.188, +0.048] |
| CMA-ES, STREAM goal-free | -1.8 [-6.4, +2.6] | +0.26 [-3.33, +4.10] | -0.34 [-0.90, +0.27] | -0.025 [-0.061, +0.012] | -0.029 [-0.147, +0.080] |
| PPO-subgoal, Replay | -2.1 [-5.1, +0.8] | +1.54 [-0.51, +4.10] | +0.09 [-0.09, +0.30] | **-0.016 [-0.026, -0.007]** | -0.047 [-0.126, +0.017] |
| PPO-subgoal, SFM | +0.0 [-3.1, +3.1] | +0.51 [-1.28, +2.31] | +0.04 [-0.29, +0.34] | -0.002 [-0.023, +0.019] | -0.010 [-0.071, +0.048] |
| PPO-subgoal, ORCA | +2.1 [-0.5, +4.9] | +0.77 [-0.51, +2.31] | -0.00 [-0.27, +0.25] | -0.002 [-0.018, +0.013] | -0.006 [-0.054, +0.037] |
| PPO-subgoal, SocialVAE | -1.0 [-3.8, +1.5] | +1.03 [-0.77, +3.33] | -0.16 [-0.41, +0.07] | **-0.013 [-0.027, -0.002]** | -0.021 [-0.087, +0.031] |
| PPO-subgoal, STREAM goal-free | -1.0 [-3.1, +0.8] | +0.77 [-0.51, +2.31] | +0.14 [-0.11, +0.43] | -0.009 [-0.023, +0.006] | -0.023 [-0.072, +0.022] |
| CMA-ES (hard training), Replay | -2.6 [-6.7, +1.3] | **+2.56 [+0.00, +5.64]** | **+0.66 [+0.14, +1.27]** | **+0.029 [+0.005, +0.057]** | **-0.084 [-0.182, -0.001]** |
| CMA-ES (hard training), SFM | -4.1 [-9.2, +0.8] | -0.77 [-5.13, +3.59] | +0.15 [-0.43, +0.78] | -0.027 [-0.062, +0.009] | +0.008 [-0.123, +0.139] |
| CMA-ES (hard training), ORCA | +1.8 [-3.3, +6.9] | +0.00 [-4.10, +4.10] | -0.12 [-0.67, +0.49] | **+0.046 [+0.016, +0.080]** | +0.014 [-0.112, +0.137] |
| CMA-ES (hard training), SocialVAE | -1.5 [-6.7, +3.3] | +2.05 [-0.77, +5.38] | **-0.78 [-1.40, -0.14]** | **-0.077 [-0.111, -0.046]** | -0.058 [-0.167, +0.039] |
| CMA-ES (hard training), STREAM† | **-6.9 [-12.1, -2.3]** | +1.79 [-1.28, +5.38] | **+1.03 [+0.46, +1.67]** | +0.024 [-0.007, +0.057] | **-0.112 [-0.226, -0.006]** |
| CMA-ES (hard training), STREAM goal-free | -3.3 [-7.4, +0.5] | +0.00 [-2.56, +2.82] | **+0.85 [+0.36, +1.41]** | **+0.039 [+0.015, +0.068]** | -0.040 [-0.128, +0.044] |
| CMA-ES (hard training), STREAM-rf+sp10 | -0.5 [-5.4, +4.1] | +0.00 [-3.33, +3.59] | **+0.61 [+0.02, +1.26]** | **+0.053 [+0.023, +0.087]** | -0.022 [-0.131, +0.079] |
| CMA-ES (hard training), STREAM-ro30+sp10 | +1.3 [-3.6, +5.9] | +0.77 [-2.82, +4.62] | **-1.10 [-1.64, -0.50]** | **+0.060 [+0.033, +0.090]** | -0.003 [-0.118, +0.108] |
| Old v4 (reference, no training here) | +0.8 [-2.1, +3.8] | +0.51 [-0.51, +2.05] | +0.06 [-0.13, +0.24] | +0.007 [-0.001, +0.016] | -0.016 [-0.062, +0.023] |

### CMA-ES (hard training), STREAM† minus other rows, evaluated in Replay on the 130 recorded scenes

Replay is the training crowd of the Replay rows (not held out for them). Bold = CI excludes 0.

| vs | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay | **+6.2 [+2.3, +10.5]** | -0.26 [-3.08, +2.31] | **-0.99 [-1.34, -0.68]** | **-0.055 [-0.077, -0.034]** | +0.056 [-0.024, +0.145] |
| CMA-ES, SFM | **+4.9 [+0.5, +9.2]** | -2.05 [-5.64, +1.28] | **-1.32 [-1.74, -0.93]** | **-0.089 [-0.120, -0.059]** | **+0.115 [+0.002, +0.234]** |
| CMA-ES, ORCA | **+14.6 [+9.0, +20.5]** | +0.00 [-2.82, +2.82] | **-2.56 [-3.27, -1.90]** | -0.028 [-0.069, +0.009] | **+0.124 [+0.030, +0.219]** |
| CMA-ES, SocialVAE | **+25.9 [+18.7, +33.3]** | -0.51 [-3.59, +2.56] | **-4.82 [-5.69, -4.01]** | **-0.195 [-0.246, -0.146]** | **+0.243 [+0.128, +0.356]** |
| CMA-ES, STREAM† | +2.3 [-1.5, +6.2] | -0.26 [-2.82, +2.56] | **-0.56 [-1.02, -0.12]** | -0.006 [-0.041, +0.030] | +0.046 [-0.044, +0.135] |
| CMA-ES, STREAM goal-free | **+5.1 [+1.5, +9.0]** | -1.54 [-4.36, +1.28] | **-1.33 [-1.72, -0.96]** | **-0.046 [-0.075, -0.017]** | +0.083 [-0.004, +0.173] |
| PPO-subgoal, Replay | **+4.9 [+1.3, +9.0]** | -0.26 [-2.56, +2.05] | **-1.03 [-1.63, -0.50]** | **-0.039 [-0.070, -0.012]** | +0.065 [-0.011, +0.143] |
| PPO-subgoal, SFM | **+6.9 [+2.6, +11.8]** | -1.28 [-4.36, +1.54] | **-0.82 [-1.39, -0.34]** | -0.024 [-0.052, +0.005] | **+0.102 [+0.011, +0.199]** |
| PPO-subgoal, ORCA | **+9.0 [+3.8, +14.6]** | -1.03 [-4.10, +1.79] | **-0.53 [-0.93, -0.16]** | -0.007 [-0.028, +0.015] | **+0.106 [+0.009, +0.210]** |
| PPO-subgoal, SocialVAE | **+5.9 [+2.1, +10.3]** | -0.77 [-3.59, +1.79] | **-1.29 [-1.99, -0.70]** | **-0.038 [-0.071, -0.008]** | **+0.091 [+0.006, +0.183]** |
| PPO-subgoal, STREAM† | **+6.9 [+2.3, +12.1]** | -1.79 [-5.38, +1.28] | **-1.03 [-1.67, -0.46]** | -0.024 [-0.057, +0.007] | **+0.112 [+0.006, +0.226]** |
| PPO-subgoal, STREAM goal-free | **+5.9 [+1.8, +10.3]** | -1.03 [-3.85, +1.54] | **-0.91 [-1.50, -0.40]** | **-0.032 [-0.065, -0.002]** | **+0.089 [+0.003, +0.180]** |
| CMA-ES (hard training), Replay | **+4.4 [+1.0, +7.9]** | +0.77 [-1.03, +2.82] | **-0.47 [-0.74, -0.22]** | -0.001 [-0.018, +0.017] | +0.028 [-0.037, +0.086] |
| CMA-ES (hard training), SFM | +2.8 [-1.3, +7.2] | -2.56 [-6.15, +0.77] | **-0.86 [-1.27, -0.46]** | **-0.045 [-0.076, -0.012]** | **+0.120 [+0.013, +0.231]** |
| CMA-ES (hard training), ORCA | **+8.7 [+4.4, +13.3]** | -1.79 [-4.87, +0.77] | **-1.18 [-1.66, -0.70]** | **+0.033 [+0.003, +0.068]** | **+0.126 [+0.037, +0.228]** |
| CMA-ES (hard training), SocialVAE | **+5.4 [+1.3, +9.7]** | +0.26 [-2.56, +3.08] | **-1.82 [-2.24, -1.44]** | **-0.105 [-0.136, -0.076]** | +0.054 [-0.037, +0.148] |
| CMA-ES (hard training), STREAM goal-free | **+3.6 [+1.3, +6.2]** | -1.79 [-3.85, +0.00] | -0.14 [-0.39, +0.11] | **+0.023 [+0.002, +0.049]** | **+0.072 [+0.014, +0.133]** |
| CMA-ES (hard training), STREAM-rf+sp10 | **+6.4 [+3.1, +10.0]** | -1.79 [-4.36, +0.51] | **-0.48 [-0.78, -0.19]** | **+0.031 [+0.010, +0.057]** | **+0.090 [+0.014, +0.173]** |
| CMA-ES (hard training), STREAM-ro30+sp10 | **+8.2 [+4.6, +12.1]** | -1.03 [-3.85, +1.79] | **-2.18 [-2.56, -1.80]** | **+0.036 [+0.010, +0.064]** | **+0.109 [+0.028, +0.195]** |
| Old v4 (reference, no training here) | **+7.7 [+2.6, +13.1]** | -1.28 [-4.87, +1.79] | **-0.66 [-1.16, -0.21]** | -0.004 [-0.023, +0.018] | +0.096 [-0.007, +0.210] |

### CMA-ES (hard training), STREAM-rf+sp10 minus other rows, evaluated in Replay on the 130 recorded scenes

Replay is the training crowd of the Replay rows (not held out for them). Bold = CI excludes 0.

| vs | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay | -0.3 [-4.1, +3.3] | +1.54 [-0.77, +3.85] | **-0.41 [-0.79, -0.05]** | **-0.078 [-0.108, -0.051]** | -0.034 [-0.110, +0.037] |
| CMA-ES, SFM | -1.5 [-5.9, +2.8] | -0.26 [-3.59, +3.08] | **-0.85 [-1.28, -0.42]** | **-0.122 [-0.154, -0.091]** | +0.025 [-0.083, +0.135] |
| CMA-ES, ORCA | **+8.2 [+3.8, +12.6]** | +1.79 [-0.51, +4.62] | **-2.21 [-2.89, -1.54]** | **-0.060 [-0.095, -0.028]** | +0.035 [-0.047, +0.108] |
| CMA-ES, SocialVAE | **+19.5 [+12.6, +26.7]** | +1.28 [-2.31, +4.87] | **-4.25 [-5.11, -3.46]** | **-0.216 [-0.263, -0.172]** | **+0.153 [+0.025, +0.276]** |
| CMA-ES, STREAM† | -4.1 [-8.7, +0.5] | +1.54 [-1.79, +5.13] | -0.20 [-0.61, +0.19] | **-0.045 [-0.069, -0.021]** | -0.043 [-0.155, +0.061] |
| CMA-ES, STREAM goal-free | -1.3 [-5.1, +2.6] | +0.26 [-2.56, +3.08] | **-0.89 [-1.25, -0.54]** | **-0.076 [-0.107, -0.048]** | -0.007 [-0.096, +0.083] |
| PPO-subgoal, Replay | -1.5 [-5.4, +2.3] | +1.54 [-0.77, +4.10] | **-0.58 [-1.19, -0.03]** | **-0.068 [-0.099, -0.039]** | -0.025 [-0.101, +0.049] |
| PPO-subgoal, SFM | +0.5 [-3.8, +4.9] | +0.51 [-1.79, +3.08] | -0.40 [-0.98, +0.11] | **-0.052 [-0.080, -0.026]** | +0.012 [-0.071, +0.090] |
| PPO-subgoal, ORCA | +2.6 [-2.1, +7.4] | +0.77 [-2.05, +3.33] | -0.09 [-0.47, +0.25] | **-0.034 [-0.055, -0.016]** | +0.016 [-0.074, +0.110] |
| PPO-subgoal, SocialVAE | -0.5 [-4.6, +3.6] | +1.03 [-2.05, +4.10] | **-0.80 [-1.53, -0.16]** | **-0.063 [-0.099, -0.033]** | +0.001 [-0.090, +0.094] |
| PPO-subgoal, STREAM† | +0.5 [-4.1, +5.4] | +0.00 [-3.59, +3.33] | **-0.61 [-1.26, -0.02]** | **-0.053 [-0.087, -0.023]** | +0.022 [-0.079, +0.131] |
| PPO-subgoal, STREAM goal-free | -0.5 [-4.6, +3.6] | +0.77 [-1.79, +3.59] | -0.48 [-1.05, +0.03] | **-0.061 [-0.094, -0.032]** | -0.000 [-0.083, +0.081] |
| CMA-ES (hard training), Replay | -2.1 [-5.6, +1.3] | **+2.56 [+0.51, +4.87]** | -0.01 [-0.30, +0.29] | **-0.029 [-0.050, -0.011]** | -0.062 [-0.138, +0.006] |
| CMA-ES (hard training), SFM | -3.6 [-7.7, +0.5] | -0.77 [-4.10, +2.56] | **-0.44 [-0.81, -0.10]** | **-0.078 [-0.106, -0.053]** | +0.030 [-0.065, +0.126] |
| CMA-ES (hard training), ORCA | +2.3 [-1.0, +5.9] | -0.00 [-3.08, +3.08] | **-0.83 [-1.17, -0.55]** | -0.007 [-0.025, +0.009] | +0.036 [-0.059, +0.135] |
| CMA-ES (hard training), SocialVAE | -1.0 [-5.6, +3.3] | +2.05 [-0.77, +5.13] | **-1.41 [-1.97, -0.91]** | **-0.139 [-0.187, -0.099]** | -0.035 [-0.136, +0.057] |
| CMA-ES (hard training), STREAM† | **-6.4 [-10.0, -3.1]** | +1.79 [-0.51, +4.36] | **+0.48 [+0.19, +0.78]** | **-0.031 [-0.057, -0.010]** | **-0.090 [-0.173, -0.014]** |
| CMA-ES (hard training), STREAM goal-free | -2.8 [-6.2, +0.5] | +0.00 [-2.82, +2.82] | **+0.31 [+0.07, +0.55]** | -0.011 [-0.024, +0.000] | -0.018 [-0.100, +0.065] |
| CMA-ES (hard training), STREAM-ro30+sp10 | +1.8 [-1.3, +5.1] | +0.77 [-2.05, +3.85] | **-1.74 [-2.08, -1.41]** | +0.005 [-0.016, +0.023] | +0.019 [-0.066, +0.103] |
| Old v4 (reference, no training here) | +1.3 [-3.6, +6.4] | +0.51 [-3.08, +3.85] | -0.14 [-0.62, +0.30] | **-0.025 [-0.047, -0.005]** | +0.006 [-0.099, +0.116] |

### CMA-ES (hard training), STREAM-ro30+sp10 minus other rows, evaluated in Replay on the 130 recorded scenes

Replay is the training crowd of the Replay rows (not held out for them). Bold = CI excludes 0.

| vs | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| CMA-ES, Replay | -2.1 [-6.4, +2.1] | +0.77 [-2.56, +4.10] | **+1.13 [+0.67, +1.55]** | **-0.088 [-0.123, -0.056]** | -0.053 [-0.148, +0.040] |
| CMA-ES, SFM | -3.3 [-7.9, +1.3] | -1.03 [-4.36, +2.31] | **+0.86 [+0.37, +1.34]** | **-0.129 [-0.164, -0.096]** | +0.006 [-0.106, +0.119] |
| CMA-ES, ORCA | **+6.4 [+2.3, +10.8]** | +1.03 [-1.03, +3.08] | -0.54 [-1.20, +0.04] | **-0.065 [-0.099, -0.038]** | +0.015 [-0.057, +0.087] |
| CMA-ES, SocialVAE | **+17.7 [+10.8, +24.9]** | +0.51 [-2.56, +3.59] | **-2.69 [-3.57, -1.86]** | **-0.230 [-0.278, -0.186]** | **+0.134 [+0.024, +0.243]** |
| CMA-ES, STREAM† | **-5.9 [-10.3, -1.5]** | +0.77 [-2.31, +4.10] | **+1.58 [+1.15, +1.98]** | **-0.045 [-0.072, -0.021]** | -0.062 [-0.165, +0.036] |
| CMA-ES, STREAM goal-free | -3.1 [-7.2, +0.8] | -0.51 [-3.59, +2.82] | **+1.02 [+0.64, +1.38]** | **-0.076 [-0.104, -0.050]** | -0.026 [-0.128, +0.069] |
| PPO-subgoal, Replay | -3.3 [-7.4, +0.8] | +0.77 [-2.31, +3.85] | **+1.06 [+0.47, +1.59]** | **-0.078 [-0.108, -0.051]** | -0.044 [-0.133, +0.044] |
| PPO-subgoal, SFM | -1.3 [-5.9, +3.1] | -0.26 [-3.33, +2.82] | **+1.24 [+0.66, +1.74]** | **-0.064 [-0.094, -0.037]** | -0.007 [-0.098, +0.084] |
| PPO-subgoal, ORCA | +0.8 [-4.1, +5.6] | +0.00 [-3.33, +3.08] | **+1.56 [+1.12, +1.98]** | **-0.043 [-0.067, -0.022]** | -0.003 [-0.098, +0.096] |
| PPO-subgoal, SocialVAE | -2.3 [-6.7, +1.8] | +0.26 [-3.33, +3.59] | **+0.82 [+0.11, +1.44]** | **-0.075 [-0.110, -0.043]** | -0.018 [-0.116, +0.083] |
| PPO-subgoal, STREAM† | -1.3 [-5.9, +3.6] | -0.77 [-4.62, +2.82] | **+1.10 [+0.50, +1.64]** | **-0.060 [-0.090, -0.033]** | +0.003 [-0.108, +0.118] |
| PPO-subgoal, STREAM goal-free | -2.3 [-6.7, +2.1] | +0.00 [-3.08, +3.08] | **+1.21 [+0.64, +1.73]** | **-0.069 [-0.101, -0.041]** | -0.020 [-0.108, +0.068] |
| CMA-ES (hard training), Replay | **-3.8 [-6.7, -1.0]** | +1.79 [-1.03, +4.62] | **+1.71 [+1.40, +2.04]** | **-0.036 [-0.057, -0.015]** | **-0.081 [-0.159, -0.007]** |
| CMA-ES (hard training), SFM | **-5.4 [-10.0, -0.8]** | -1.54 [-5.13, +2.05] | **+1.44 [+1.02, +1.86]** | **-0.077 [-0.105, -0.051]** | +0.011 [-0.098, +0.121] |
| CMA-ES (hard training), ORCA | +0.5 [-2.8, +3.8] | -0.77 [-3.85, +2.05] | **+0.90 [+0.49, +1.30]** | -0.013 [-0.027, +0.000] | +0.017 [-0.069, +0.108] |
| CMA-ES (hard training), SocialVAE | -2.8 [-7.4, +1.5] | +1.28 [-1.79, +4.62] | +0.41 [-0.10, +0.87] | **-0.130 [-0.165, -0.097]** | -0.055 [-0.153, +0.039] |
| CMA-ES (hard training), STREAM† | **-8.2 [-12.1, -4.6]** | +1.03 [-1.79, +3.85] | **+2.18 [+1.80, +2.56]** | **-0.036 [-0.064, -0.010]** | **-0.109 [-0.195, -0.028]** |
| CMA-ES (hard training), STREAM goal-free | **-4.6 [-8.2, -1.3]** | -0.77 [-4.10, +2.56] | **+1.98 [+1.65, +2.33]** | **-0.021 [-0.042, -0.001]** | -0.037 [-0.130, +0.054] |
| CMA-ES (hard training), STREAM-rf+sp10 | -1.8 [-5.1, +1.3] | -0.77 [-3.85, +2.05] | **+1.74 [+1.41, +2.08]** | -0.005 [-0.023, +0.016] | -0.019 [-0.103, +0.066] |
| Old v4 (reference, no training here) | -0.5 [-5.9, +4.9] | -0.26 [-4.36, +3.59] | **+1.56 [+1.06, +2.00]** | **-0.028 [-0.048, -0.010]** | -0.013 [-0.129, +0.108] |

### CMA-ES minus PPO-subgoal, same training crowd: original 270 test scenes

| Trained in (held-out crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| Replay | +0.3 [-0.6, +1.4] | -0.14 [-0.76, +0.26] | **+0.28 [+0.12, +0.45]** | +0.014 [-0.000, +0.029] | **+0.026 [+0.004, +0.051]** |
| SFM | +0.3 [-0.7, +1.3] | +0.30 [-0.44, +1.02] | **+0.50 [+0.33, +0.67]** | **+0.056 [+0.042, +0.071]** | **+0.048 [+0.012, +0.083]** |
| ORCA | -0.1 [-1.1, +1.0] | +0.18 [-0.28, +0.63] | **+0.88 [+0.66, +1.11]** | -0.012 [-0.027, +0.005] | **+0.033 [+0.007, +0.058]** |
| SocialVAE | **-4.1 [-6.3, -2.0]** | +0.53 [-0.28, +1.34] | **+2.69 [+2.34, +3.05]** | **+0.116 [+0.093, +0.142]** | -0.043 [-0.088, +0.000] |
| STREAM† | +0.7 [-0.2, +1.8] | +0.31 [-0.52, +1.02] | -0.09 [-0.25, +0.05] | **-0.026 [-0.038, -0.015]** | **+0.068 [+0.038, +0.099]** |
| STREAM goal-free | +0.4 [-0.6, +1.5] | +0.25 [-0.62, +1.02] | +0.09 [-0.06, +0.23] | **-0.017 [-0.028, -0.005]** | **+0.053 [+0.023, +0.085]** |

### CMA-ES minus PPO-subgoal, same training crowd: 160 hard scenes (4 kinds x 40)

| Trained in (held-out crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| Replay | **-5.4 [-8.5, -2.5]** | +0.21 [-1.37, +1.82] | **+0.59 [+0.04, +1.12]** | +0.041 [-0.006, +0.088] | -0.010 [-0.071, +0.049] |
| SFM | +1.5 [-1.7, +4.9] | **+7.41 [+4.49, +10.48]** | +0.41 [-0.19, +0.99] | +0.022 [-0.034, +0.074] | **-0.158 [-0.247, -0.071]** |
| ORCA | **-9.0 [-13.3, -4.9]** | **+2.11 [+0.48, +3.84]** | **+2.30 [+1.66, +2.95]** | +0.009 [-0.035, +0.052] | **-0.100 [-0.168, -0.035]** |
| SocialVAE | **-30.9 [-36.1, -25.8]** | **+4.46 [+2.38, +6.79]** | **+5.43 [+4.65, +6.22]** | **+0.238 [+0.179, +0.302]** | **-0.351 [-0.432, -0.275]** |
| STREAM† | **+2.8 [+0.1, +5.6]** | **+6.04 [+3.91, +8.23]** | **-0.94 [-1.40, -0.50]** | **-0.122 [-0.164, -0.084]** | -0.062 [-0.130, +0.005] |
| STREAM goal-free | +1.0 [-1.7, +3.9] | **+4.11 [+2.19, +6.09]** | -0.14 [-0.61, +0.33] | **-0.069 [-0.108, -0.032]** | -0.036 [-0.104, +0.030] |

### CMA-ES minus PPO-subgoal, same training crowd: 130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)

| Trained in (held-out crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| Replay | +0.8 [-2.1, +3.7] | -0.59 [-2.16, +0.99] | +0.12 [-0.24, +0.47] | +0.016 [-0.010, +0.042] | +0.047 [-0.008, +0.103] |
| SFM | +1.1 [-1.7, +4.0] | -0.11 [-1.83, +1.36] | **+0.67 [+0.19, +1.15]** | **+0.072 [+0.040, +0.105]** | -0.007 [-0.064, +0.051] |
| ORCA | **-8.5 [-13.0, -4.0]** | +0.48 [-1.03, +2.05] | **+1.98 [+1.39, +2.57]** | +0.006 [-0.018, +0.031] | **-0.083 [-0.145, -0.024]** |
| SocialVAE | **-22.2 [-28.8, -15.8]** | +0.22 [-1.54, +1.98] | **+4.19 [+3.50, +4.91]** | **+0.168 [+0.128, +0.209]** | **-0.199 [-0.285, -0.113]** |
| STREAM† | **+2.2 [+0.3, +4.4]** | -0.58 [-2.56, +1.09] | -0.12 [-0.56, +0.28] | -0.002 [-0.025, +0.021] | +0.037 [-0.016, +0.097] |
| STREAM goal-free | +0.4 [-2.2, +3.0] | -0.51 [-2.24, +0.96] | **+0.49 [+0.12, +0.84]** | +0.022 [-0.002, +0.047] | +0.033 [-0.021, +0.092] |

### CMA-ES hard-trained minus CMA-ES base-trained, same training crowd: original 270 test scenes

| Trained in (held-out crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| Replay | +0.1 [-0.6, +0.8] | +0.09 [-0.18, +0.32] | **-0.37 [-0.54, -0.22]** | **-0.039 [-0.054, -0.025]** | +0.000 [-0.016, +0.018] |
| SFM | +0.6 [-0.2, +1.4] | -0.07 [-0.85, +0.71] | **-0.61 [-0.74, -0.49]** | **-0.067 [-0.079, -0.056]** | **+0.031 [+0.001, +0.062]** |
| ORCA | +0.2 [-0.4, +1.0] | +0.23 [-0.23, +0.69] | **-0.71 [-0.92, -0.54]** | **-0.031 [-0.048, -0.018]** | -0.023 [-0.045, +0.000] |
| SocialVAE | **+3.4 [+1.5, +5.5]** | **-0.83 [-1.50, -0.28]** | **-2.19 [-2.54, -1.86]** | **-0.100 [-0.124, -0.078]** | **+0.070 [+0.038, +0.106]** |
| STREAM† | +0.3 [-0.3, +0.9] | -0.40 [-0.99, +0.12] | **-0.24 [-0.33, -0.14]** | +0.001 [-0.008, +0.012] | -0.020 [-0.045, +0.006] |
| STREAM goal-free | **+0.6 [+0.1, +1.3]** | -0.49 [-1.05, +0.03] | **-0.35 [-0.45, -0.26]** | **-0.012 [-0.021, -0.004]** | -0.006 [-0.029, +0.018] |

### CMA-ES hard-trained minus CMA-ES base-trained, same training crowd: 160 hard scenes (4 kinds x 40)

| Trained in (held-out crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| Replay | **+10.2 [+7.3, +13.1]** | -0.09 [-1.52, +1.31] | **-1.40 [-1.85, -0.97]** | **-0.130 [-0.171, -0.090]** | **+0.085 [+0.031, +0.140]** |
| SFM | **+4.3 [+1.5, +7.2]** | -1.70 [-4.55, +1.10] | **-2.01 [-2.40, -1.61]** | **-0.177 [-0.209, -0.146]** | **+0.121 [+0.031, +0.214]** |
| ORCA | **+13.9 [+10.6, +17.4]** | +0.95 [-1.31, +3.24] | **-3.12 [-3.67, -2.59]** | **-0.165 [-0.199, -0.133]** | **+0.110 [+0.038, +0.183]** |
| SocialVAE | **+25.7 [+21.5, +30.1]** | **-4.05 [-6.25, -1.96]** | **-4.13 [-4.79, -3.50]** | **-0.151 [-0.201, -0.105]** | **+0.322 [+0.253, +0.393]** |
| STREAM† | +1.9 [-0.6, +4.5] | **-4.79 [-6.82, -2.86]** | **-0.31 [-0.61, -0.01]** | **+0.050 [+0.022, +0.080]** | **+0.114 [+0.049, +0.180]** |
| STREAM goal-free | **+4.1 [+2.1, +6.1]** | **-1.98 [-3.49, -0.52]** | **-1.26 [-1.54, -0.98]** | **-0.055 [-0.077, -0.033]** | **+0.083 [+0.031, +0.133]** |

### CMA-ES hard-trained minus CMA-ES base-trained, same training crowd: 130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)

| Trained in (held-out crowds) | Success Δ pt | Collision Δ pt | Time Δ s | Path eff. Δ | J Δ |
| --- | --- | --- | --- | --- | --- |
| Replay | -0.8 [-3.0, +1.4] | +0.04 [-1.32, +0.99] | **-0.37 [-0.65, -0.11]** | **-0.052 [-0.075, -0.031]** | -0.024 [-0.062, +0.023] |
| SFM | +1.9 [-0.3, +4.1] | +1.21 [-0.40, +3.04] | **-0.65 [-0.96, -0.34]** | **-0.058 [-0.083, -0.035]** | -0.015 [-0.079, +0.046] |
| ORCA | **+8.8 [+5.8, +12.1]** | -0.77 [-2.20, +0.44] | **-1.53 [-2.02, -1.05]** | **-0.040 [-0.064, -0.016]** | **+0.087 [+0.037, +0.144]** |
| SocialVAE | **+22.7 [+17.2, +28.3]** | -0.84 [-2.31, +0.37] | **-3.44 [-4.09, -2.85]** | **-0.108 [-0.146, -0.071]** | **+0.217 [+0.155, +0.281]** |
| STREAM† | **+2.3 [+0.4, +4.4]** | -0.58 [-1.60, +0.51] | **-0.58 [-0.84, -0.32]** | -0.005 [-0.025, +0.018] | **+0.042 [+0.002, +0.082]** |
| STREAM goal-free | **+2.2 [+0.4, +4.2]** | +0.19 [-0.83, +1.22] | **-1.07 [-1.34, -0.83]** | **-0.061 [-0.084, -0.041]** | +0.015 [-0.023, +0.053] |

