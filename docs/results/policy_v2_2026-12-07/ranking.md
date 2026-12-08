# policy-v2 ranking agreement

### Ranking by J: 38 policies (36 trained seeds + v4 + default)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.40 [0.17, 0.61]** | 0.22 [-0.07, 0.43] | 1 (reference) | **0.55 [0.23, 0.79]** | 0.32 [-0.09, 0.61] | 1 (reference) |
| SFM | **0.35 [0.03, 0.53]** | 0.33 [-0.02, 0.51] | **0.28 [0.07, 0.47]** | **0.48 [0.07, 0.71]** | **0.47 [0.01, 0.69]** | **0.40 [0.12, 0.63]** |
| ORCA | **0.28 [0.06, 0.45]** | 0.16 [-0.04, 0.35] | **0.41 [0.18, 0.56]** | **0.40 [0.10, 0.61]** | 0.22 [-0.05, 0.50] | **0.56 [0.26, 0.74]** |
| SocialVAE | 0.05 [-0.11, 0.34] | 0.02 [-0.18, 0.22] | **0.25 [0.09, 0.48]** | 0.08 [-0.15, 0.48] | 0.02 [-0.25, 0.30] | **0.38 [0.12, 0.65]** |
| STREAM† | **0.33 [0.11, 0.50]** | **0.28 [0.02, 0.41]** | **0.28 [0.12, 0.55]** | **0.46 [0.16, 0.66]** | **0.40 [0.05, 0.56]** | **0.40 [0.19, 0.73]** |
| STREAM goal-free | **0.34 [0.07, 0.47]** | **0.24 [0.02, 0.39]** | **0.37 [0.14, 0.56]** | **0.47 [0.11, 0.65]** | **0.34 [0.03, 0.53]** | **0.48 [0.22, 0.73]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.20, ρ = 0.27 (mean of 500 splits).

### Ranking by SPL − 2·collision (no disruption term): 38 policies (36 trained seeds + v4 + default)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.44 [0.21, 0.64]** | 0.30 [-0.02, 0.48] | 1 (reference) | **0.62 [0.30, 0.81]** | 0.45 [-0.00, 0.66] | 1 (reference) |
| SFM | **0.29 [0.07, 0.43]** | **0.31 [0.05, 0.41]** | **0.28 [0.06, 0.40]** | **0.40 [0.10, 0.56]** | **0.41 [0.08, 0.54]** | **0.37 [0.10, 0.53]** |
| ORCA | **0.24 [0.04, 0.40]** | 0.19 [-0.03, 0.33] | **0.52 [0.22, 0.60]** | **0.33 [0.06, 0.53]** | 0.25 [-0.03, 0.44] | **0.70 [0.31, 0.77]** |
| SocialVAE | **0.28 [0.03, 0.51]** | 0.24 [-0.04, 0.48] | **0.35 [0.12, 0.52]** | **0.42 [0.06, 0.69]** | 0.39 [-0.05, 0.66] | **0.48 [0.18, 0.69]** |
| STREAM† | **0.31 [0.06, 0.48]** | 0.23 [-0.02, 0.41] | **0.29 [0.08, 0.52]** | **0.43 [0.10, 0.64]** | 0.32 [-0.02, 0.55] | **0.39 [0.13, 0.69]** |
| STREAM goal-free | **0.26 [0.04, 0.47]** | 0.23 [-0.01, 0.41] | **0.33 [0.12, 0.53]** | **0.37 [0.06, 0.64]** | 0.32 [-0.01, 0.55] | **0.43 [0.18, 0.70]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.22, ρ = 0.32 (mean of 500 splits).

### Ranking by success: 38 policies (36 trained seeds + v4 + default)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.58 [0.42, 0.74]** | **0.28 [0.08, 0.45]** | 1 (reference) | **0.72 [0.54, 0.88]** | **0.39 [0.13, 0.58]** | 1 (reference) |
| SFM | **0.52 [0.26, 0.55]** | **0.46 [0.20, 0.50]** | **0.59 [0.32, 0.61]** | **0.64 [0.35, 0.68]** | **0.56 [0.27, 0.62]** | **0.73 [0.41, 0.75]** |
| ORCA | **0.58 [0.29, 0.63]** | **0.47 [0.18, 0.51]** | **0.61 [0.34, 0.69]** | **0.71 [0.38, 0.78]** | **0.57 [0.25, 0.64]** | **0.73 [0.44, 0.82]** |
| SocialVAE | **0.25 [0.10, 0.50]** | 0.19 [-0.00, 0.42] | **0.45 [0.24, 0.61]** | **0.33 [0.15, 0.63]** | **0.23 [0.01, 0.54]** | **0.54 [0.33, 0.75]** |
| STREAM† | **0.47 [0.26, 0.60]** | **0.33 [0.11, 0.45]** | **0.62 [0.37, 0.68]** | **0.61 [0.37, 0.75]** | **0.45 [0.17, 0.59]** | **0.75 [0.49, 0.82]** |
| STREAM goal-free | **0.54 [0.30, 0.64]** | **0.45 [0.18, 0.52]** | **0.64 [0.40, 0.69]** | **0.68 [0.42, 0.79]** | **0.58 [0.25, 0.66]** | **0.79 [0.52, 0.83]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.45, ρ = 0.55 (mean of 500 splits).

### Ranking by collision (lower better): 38 policies (36 trained seeds + v4 + default)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | 0.26 [-0.01, 0.53] | 0.10 [-0.24, 0.39] | 1 (reference) | 0.34 [-0.04, 0.67] | 0.14 [-0.33, 0.51] | 1 (reference) |
| SFM | 0.09 [-0.17, 0.34] | -0.10 [-0.29, 0.17] | 0.17 [-0.12, 0.42] | 0.11 [-0.22, 0.44] | -0.12 [-0.35, 0.21] | 0.20 [-0.14, 0.52] |
| ORCA | -0.12 [-0.27, 0.24] | -0.23 [-0.37, 0.17] | 0.28 [-0.04, 0.56] | -0.15 [-0.36, 0.31] | -0.32 [-0.50, 0.22] | 0.33 [-0.05, 0.66] |
| SocialVAE | 0.17 [-0.10, 0.40] | 0.16 [-0.17, 0.40] | 0.17 [-0.07, 0.46] | 0.22 [-0.13, 0.51] | 0.21 [-0.22, 0.51] | 0.21 [-0.09, 0.58] |
| STREAM† | 0.07 [-0.24, 0.37] | 0.01 [-0.29, 0.33] | 0.12 [-0.13, 0.51] | 0.10 [-0.33, 0.49] | 0.02 [-0.39, 0.44] | 0.14 [-0.17, 0.63] |
| STREAM goal-free | 0.02 [-0.27, 0.34] | -0.02 [-0.30, 0.30] | 0.07 [-0.15, 0.50] | 0.01 [-0.36, 0.45] | -0.02 [-0.41, 0.39] | 0.09 [-0.18, 0.62] |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.09, ρ = 0.10 (mean of 500 splits).

### Ranking by time to goal (successes; lower better): 38 policies (36 trained seeds + v4 + default)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.64 [0.47, 0.75]** | **0.42 [0.26, 0.53]** | 1 (reference) | **0.78 [0.62, 0.89]** | **0.58 [0.37, 0.68]** | 1 (reference) |
| SFM | **0.68 [0.41, 0.71]** | **0.62 [0.37, 0.67]** | **0.60 [0.35, 0.66]** | **0.84 [0.55, 0.87]** | **0.78 [0.51, 0.84]** | **0.78 [0.48, 0.84]** |
| ORCA | **0.50 [0.33, 0.59]** | **0.45 [0.28, 0.54]** | **0.66 [0.35, 0.70]** | **0.65 [0.45, 0.74]** | **0.60 [0.40, 0.69]** | **0.82 [0.47, 0.85]** |
| SocialVAE | **0.50 [0.34, 0.60]** | **0.43 [0.27, 0.54]** | **0.64 [0.38, 0.69]** | **0.66 [0.46, 0.77]** | **0.55 [0.36, 0.70]** | **0.79 [0.52, 0.85]** |
| STREAM† | **0.63 [0.39, 0.70]** | **0.52 [0.33, 0.61]** | **0.71 [0.43, 0.74]** | **0.79 [0.52, 0.86]** | **0.67 [0.46, 0.77]** | **0.86 [0.57, 0.89]** |
| STREAM goal-free | **0.63 [0.41, 0.68]** | **0.48 [0.33, 0.58]** | **0.68 [0.42, 0.74]** | **0.80 [0.55, 0.85]** | **0.64 [0.45, 0.74]** | **0.86 [0.56, 0.90]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.51, ρ = 0.65 (mean of 500 splits).

### Ranking by J: 18 CMA-ES policies

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.59 [0.27, 0.74]** | **0.41 [0.06, 0.59]** | 1 (reference) | **0.76 [0.39, 0.89]** | **0.56 [0.07, 0.77]** | 1 (reference) |
| SFM | **0.45 [0.14, 0.63]** | **0.42 [0.11, 0.61]** | **0.41 [0.15, 0.61]** | **0.61 [0.17, 0.79]** | **0.61 [0.17, 0.78]** | **0.57 [0.20, 0.76]** |
| ORCA | **0.40 [0.10, 0.61]** | **0.35 [0.05, 0.56]** | **0.54 [0.24, 0.65]** | **0.51 [0.15, 0.79]** | **0.44 [0.07, 0.72]** | **0.72 [0.33, 0.82]** |
| SocialVAE | 0.05 [-0.24, 0.40] | -0.01 [-0.32, 0.23] | **0.36 [0.03, 0.59]** | 0.03 [-0.34, 0.56] | -0.08 [-0.44, 0.29] | **0.47 [0.06, 0.76]** |
| STREAM† | **0.53 [0.20, 0.65]** | **0.44 [0.12, 0.56]** | **0.48 [0.23, 0.70]** | **0.68 [0.28, 0.82]** | **0.55 [0.17, 0.72]** | **0.69 [0.32, 0.85]** |
| STREAM goal-free | **0.40 [0.15, 0.63]** | **0.33 [0.08, 0.54]** | **0.53 [0.25, 0.69]** | **0.59 [0.23, 0.81]** | **0.52 [0.12, 0.70]** | **0.68 [0.37, 0.84]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.37, ρ = 0.50 (mean of 500 splits).

### Ranking by SPL − 2·collision (no disruption term): 18 CMA-ES policies

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.63 [0.36, 0.75]** | **0.52 [0.16, 0.62]** | 1 (reference) | **0.82 [0.51, 0.90]** | **0.69 [0.25, 0.79]** | 1 (reference) |
| SFM | **0.49 [0.25, 0.69]** | **0.44 [0.22, 0.62]** | **0.58 [0.33, 0.71]** | **0.66 [0.36, 0.84]** | **0.58 [0.31, 0.79]** | **0.75 [0.46, 0.86]** |
| ORCA | **0.48 [0.22, 0.66]** | **0.46 [0.18, 0.61]** | **0.63 [0.37, 0.73]** | **0.62 [0.30, 0.82]** | **0.59 [0.25, 0.77]** | **0.80 [0.49, 0.87]** |
| SocialVAE | **0.50 [0.16, 0.66]** | **0.40 [0.06, 0.56]** | **0.49 [0.19, 0.66]** | **0.67 [0.24, 0.84]** | **0.56 [0.09, 0.75]** | **0.66 [0.27, 0.81]** |
| STREAM† | **0.57 [0.31, 0.66]** | **0.53 [0.23, 0.59]** | **0.57 [0.29, 0.71]** | **0.75 [0.43, 0.83]** | **0.68 [0.32, 0.75]** | **0.76 [0.40, 0.87]** |
| STREAM goal-free | **0.50 [0.29, 0.65]** | **0.50 [0.24, 0.59]** | **0.62 [0.33, 0.74]** | **0.70 [0.41, 0.83]** | **0.67 [0.33, 0.75]** | **0.77 [0.47, 0.88]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.47, ρ = 0.61 (mean of 500 splits).

### Ranking by success: 18 CMA-ES policies

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.72 [0.55, 0.85]** | **0.57 [0.26, 0.68]** | 1 (reference) | **0.83 [0.71, 0.95]** | **0.73 [0.35, 0.82]** | 1 (reference) |
| SFM | **0.83 [0.52, 0.86]** | **0.68 [0.41, 0.75]** | **0.85 [0.57, 0.88]** | **0.91 [0.66, 0.95]** | **0.79 [0.53, 0.88]** | **0.93 [0.71, 0.96]** |
| ORCA | **0.80 [0.48, 0.84]** | **0.73 [0.42, 0.78]** | **0.81 [0.51, 0.85]** | **0.91 [0.63, 0.95]** | **0.85 [0.54, 0.91]** | **0.90 [0.66, 0.94]** |
| SocialVAE | **0.60 [0.33, 0.73]** | **0.34 [0.07, 0.57]** | **0.58 [0.39, 0.77]** | **0.71 [0.43, 0.86]** | **0.43 [0.10, 0.72]** | **0.69 [0.53, 0.89]** |
| STREAM† | **0.76 [0.51, 0.84]** | **0.58 [0.35, 0.70]** | **0.79 [0.58, 0.87]** | **0.88 [0.67, 0.94]** | **0.75 [0.48, 0.84]** | **0.90 [0.73, 0.96]** |
| STREAM goal-free | **0.79 [0.53, 0.86]** | **0.66 [0.38, 0.73]** | **0.83 [0.61, 0.89]** | **0.91 [0.68, 0.96]** | **0.80 [0.51, 0.87]** | **0.93 [0.76, 0.96]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.61, ρ = 0.74 (mean of 500 splits).

### Ranking by collision (lower better): 18 CMA-ES policies

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | 0.42 [0.00, 0.58] | 0.24 [-0.19, 0.42] | 1 (reference) | 0.54 [-0.00, 0.73] | 0.32 [-0.26, 0.56] | 1 (reference) |
| SFM | -0.16 [-0.33, 0.18] | -0.16 [-0.36, 0.17] | 0.06 [-0.26, 0.33] | -0.22 [-0.41, 0.23] | -0.20 [-0.43, 0.19] | 0.07 [-0.31, 0.39] |
| ORCA | -0.25 [-0.44, 0.23] | -0.28 [-0.46, 0.19] | 0.18 [-0.21, 0.39] | -0.30 [-0.57, 0.30] | -0.36 [-0.59, 0.26] | 0.21 [-0.25, 0.45] |
| SocialVAE | 0.34 [-0.07, 0.51] | 0.41 [-0.05, 0.53] | 0.01 [-0.31, 0.37] | 0.46 [-0.09, 0.66] | 0.51 [-0.06, 0.68] | -0.00 [-0.41, 0.49] |
| STREAM† | 0.16 [-0.19, 0.40] | 0.15 [-0.20, 0.38] | 0.03 [-0.22, 0.49] | 0.23 [-0.27, 0.54] | 0.20 [-0.29, 0.53] | 0.03 [-0.27, 0.61] |
| STREAM goal-free | 0.01 [-0.29, 0.38] | -0.01 [-0.33, 0.33] | 0.04 [-0.23, 0.50] | -0.00 [-0.40, 0.48] | -0.02 [-0.44, 0.43] | 0.05 [-0.29, 0.61] |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.18, ρ = 0.21 (mean of 500 splits).

### Ranking by time to goal (successes; lower better): 18 CMA-ES policies

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.73 [0.49, 0.80]** | **0.66 [0.40, 0.74]** | 1 (reference) | **0.86 [0.64, 0.93]** | **0.80 [0.54, 0.88]** | 1 (reference) |
| SFM | **0.74 [0.48, 0.79]** | **0.63 [0.44, 0.74]** | **0.75 [0.48, 0.83]** | **0.87 [0.62, 0.92]** | **0.80 [0.57, 0.87]** | **0.89 [0.63, 0.94]** |
| ORCA | **0.75 [0.48, 0.82]** | **0.71 [0.45, 0.77]** | **0.82 [0.50, 0.86]** | **0.89 [0.62, 0.92]** | **0.86 [0.58, 0.90]** | **0.94 [0.65, 0.95]** |
| SocialVAE | **0.67 [0.41, 0.78]** | **0.61 [0.35, 0.73]** | **0.80 [0.53, 0.83]** | **0.83 [0.55, 0.90]** | **0.75 [0.48, 0.87]** | **0.91 [0.68, 0.94]** |
| STREAM† | **0.79 [0.53, 0.84]** | **0.75 [0.48, 0.80]** | **0.82 [0.56, 0.86]** | **0.91 [0.68, 0.94]** | **0.87 [0.63, 0.92]** | **0.94 [0.72, 0.96]** |
| STREAM goal-free | **0.73 [0.53, 0.82]** | **0.67 [0.45, 0.76]** | **0.83 [0.57, 0.87]** | **0.87 [0.67, 0.93]** | **0.83 [0.60, 0.89]** | **0.93 [0.72, 0.96]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.63, ρ = 0.77 (mean of 500 splits).

### Ranking by J: 18 PPO-subgoal policies

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.31 [0.08, 0.58]** | 0.06 [-0.22, 0.27] | 1 (reference) | **0.44 [0.12, 0.76]** | 0.09 [-0.31, 0.37] | 1 (reference) |
| SFM | -0.06 [-0.24, 0.29] | 0.08 [-0.23, 0.29] | -0.07 [-0.28, 0.24] | -0.06 [-0.33, 0.40] | 0.10 [-0.32, 0.42] | -0.12 [-0.40, 0.33] |
| ORCA | 0.10 [-0.22, 0.36] | -0.03 [-0.27, 0.27] | 0.25 [-0.11, 0.57] | 0.16 [-0.31, 0.50] | -0.03 [-0.38, 0.37] | 0.38 [-0.16, 0.77] |
| SocialVAE | -0.12 [-0.27, 0.28] | -0.11 [-0.32, 0.24] | -0.02 [-0.15, 0.46] | -0.10 [-0.37, 0.39] | -0.14 [-0.46, 0.35] | 0.01 [-0.23, 0.63] |
| STREAM† | 0.01 [-0.28, 0.35] | 0.05 [-0.31, 0.31] | -0.06 [-0.32, 0.46] | -0.00 [-0.39, 0.48] | 0.09 [-0.42, 0.44] | -0.07 [-0.43, 0.66] |
| STREAM goal-free | 0.01 [-0.27, 0.36] | -0.01 [-0.29, 0.29] | 0.07 [-0.28, 0.53] | 0.02 [-0.38, 0.49] | 0.02 [-0.40, 0.40] | 0.08 [-0.40, 0.73] |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.03, ρ = 0.05 (mean of 500 splits).

### Ranking by J: 36 CMA-ES policies (base- and hard-trained)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.56 [0.29, 0.67]** | **0.43 [0.10, 0.52]** | 1 (reference) | **0.73 [0.40, 0.85]** | **0.59 [0.16, 0.70]** | 1 (reference) |
| SFM | **0.27 [0.06, 0.44]** | **0.24 [0.03, 0.42]** | **0.31 [0.09, 0.47]** | **0.37 [0.07, 0.61]** | **0.36 [0.05, 0.59]** | **0.43 [0.12, 0.62]** |
| ORCA | 0.19 [-0.01, 0.41] | 0.09 [-0.10, 0.34] | **0.49 [0.21, 0.56]** | 0.26 [-0.01, 0.58] | 0.12 [-0.14, 0.48] | **0.66 [0.30, 0.74]** |
| SocialVAE | 0.19 [-0.07, 0.38] | 0.11 [-0.17, 0.27] | **0.37 [0.14, 0.55]** | 0.27 [-0.11, 0.54] | 0.13 [-0.25, 0.36] | **0.53 [0.21, 0.73]** |
| STREAM† | **0.37 [0.09, 0.54]** | **0.28 [0.01, 0.44]** | **0.48 [0.29, 0.63]** | **0.51 [0.13, 0.72]** | **0.40 [0.00, 0.60]** | **0.65 [0.40, 0.80]** |
| STREAM goal-free | **0.37 [0.11, 0.55]** | **0.27 [0.03, 0.45]** | **0.51 [0.29, 0.61]** | **0.52 [0.18, 0.73]** | **0.39 [0.04, 0.62]** | **0.68 [0.41, 0.79]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.29, ρ = 0.41 (mean of 500 splits).

### Ranking by SPL − 2·collision (no disruption term): 36 CMA-ES policies (base- and hard-trained)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.57 [0.33, 0.70]** | **0.49 [0.19, 0.59]** | 1 (reference) | **0.76 [0.47, 0.87]** | **0.68 [0.27, 0.77]** | 1 (reference) |
| SFM | **0.43 [0.16, 0.58]** | **0.40 [0.13, 0.54]** | **0.49 [0.21, 0.61]** | **0.60 [0.23, 0.77]** | **0.56 [0.20, 0.74]** | **0.66 [0.29, 0.78]** |
| ORCA | **0.34 [0.08, 0.52]** | **0.24 [0.02, 0.45]** | **0.50 [0.25, 0.60]** | **0.48 [0.12, 0.71]** | **0.35 [0.04, 0.63]** | **0.68 [0.36, 0.78]** |
| SocialVAE | **0.45 [0.16, 0.58]** | **0.36 [0.08, 0.49]** | **0.45 [0.15, 0.60]** | **0.61 [0.23, 0.76]** | **0.53 [0.13, 0.68]** | **0.59 [0.22, 0.77]** |
| STREAM† | **0.46 [0.19, 0.61]** | **0.41 [0.12, 0.54]** | **0.53 [0.29, 0.66]** | **0.63 [0.27, 0.79]** | **0.57 [0.18, 0.71]** | **0.73 [0.41, 0.83]** |
| STREAM goal-free | **0.46 [0.19, 0.63]** | **0.41 [0.13, 0.54]** | **0.56 [0.32, 0.66]** | **0.65 [0.27, 0.80]** | **0.58 [0.19, 0.71]** | **0.74 [0.44, 0.84]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.32, ρ = 0.45 (mean of 500 splits).

### Ranking by success: 36 CMA-ES policies (base- and hard-trained)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.58 [0.41, 0.69]** | **0.38 [0.17, 0.47]** | 1 (reference) | **0.70 [0.54, 0.83]** | **0.48 [0.24, 0.61]** | 1 (reference) |
| SFM | **0.57 [0.35, 0.67]** | **0.41 [0.22, 0.54]** | **0.70 [0.44, 0.76]** | **0.73 [0.47, 0.83]** | **0.55 [0.30, 0.70]** | **0.83 [0.57, 0.88]** |
| ORCA | **0.52 [0.28, 0.63]** | **0.34 [0.14, 0.49]** | **0.69 [0.42, 0.72]** | **0.69 [0.40, 0.80]** | **0.46 [0.21, 0.64]** | **0.83 [0.55, 0.87]** |
| SocialVAE | **0.51 [0.27, 0.61]** | **0.28 [0.07, 0.43]** | **0.63 [0.36, 0.72]** | **0.65 [0.36, 0.77]** | **0.37 [0.09, 0.58]** | **0.76 [0.48, 0.86]** |
| STREAM† | **0.59 [0.38, 0.69]** | **0.36 [0.18, 0.49]** | **0.77 [0.57, 0.79]** | **0.76 [0.51, 0.85]** | **0.48 [0.26, 0.64]** | **0.90 [0.72, 0.92]** |
| STREAM goal-free | **0.63 [0.40, 0.71]** | **0.35 [0.18, 0.51]** | **0.78 [0.58, 0.80]** | **0.79 [0.53, 0.87]** | **0.46 [0.24, 0.65]** | **0.91 [0.74, 0.93]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.57, ρ = 0.69 (mean of 500 splits).

### Ranking by collision (lower better): 36 CMA-ES policies (base- and hard-trained)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.51 [0.15, 0.60]** | 0.40 [-0.03, 0.46] | 1 (reference) | **0.63 [0.21, 0.75]** | 0.50 [-0.05, 0.60] | 1 (reference) |
| SFM | 0.05 [-0.19, 0.25] | -0.02 [-0.24, 0.18] | 0.22 [-0.11, 0.34] | 0.06 [-0.24, 0.31] | -0.02 [-0.29, 0.22] | 0.25 [-0.13, 0.41] |
| ORCA | -0.11 [-0.27, 0.20] | -0.26 [-0.34, 0.13] | 0.27 [-0.08, 0.42] | -0.14 [-0.37, 0.27] | -0.33 [-0.45, 0.17] | 0.33 [-0.10, 0.50] |
| SocialVAE | **0.41 [0.04, 0.47]** | **0.46 [0.05, 0.47]** | 0.14 [-0.12, 0.36] | **0.53 [0.06, 0.62]** | **0.57 [0.07, 0.62]** | 0.18 [-0.15, 0.47] |
| STREAM† | 0.21 [-0.12, 0.38] | 0.19 [-0.17, 0.35] | 0.17 [-0.01, 0.47] | 0.27 [-0.16, 0.51] | 0.24 [-0.23, 0.47] | 0.21 [-0.02, 0.58] |
| STREAM goal-free | 0.21 [-0.11, 0.39] | 0.17 [-0.17, 0.35] | **0.23 [0.02, 0.45]** | 0.25 [-0.16, 0.50] | 0.21 [-0.23, 0.46] | **0.29 [0.03, 0.56]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.11, ρ = 0.13 (mean of 500 splits).

### Ranking by time to goal (successes; lower better): 36 CMA-ES policies (base- and hard-trained)

Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); [95% CI]. Bold = CI excludes 0.

| Evaluation crowd | τ all scenes | τ procedural scenes only | τ recorded scenes only | ρ all scenes | ρ procedural scenes only | ρ recorded scenes only |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | **0.77 [0.60, 0.80]** | **0.64 [0.44, 0.68]** | 1 (reference) | **0.90 [0.77, 0.93]** | **0.79 [0.59, 0.85]** | 1 (reference) |
| SFM | **0.81 [0.60, 0.81]** | **0.73 [0.56, 0.76]** | **0.76 [0.51, 0.79]** | **0.93 [0.77, 0.94]** | **0.89 [0.73, 0.91]** | **0.91 [0.67, 0.93]** |
| ORCA | **0.77 [0.57, 0.78]** | **0.68 [0.49, 0.71]** | **0.84 [0.59, 0.82]** | **0.91 [0.73, 0.92]** | **0.84 [0.65, 0.87]** | **0.96 [0.77, 0.94]** |
| SocialVAE | **0.73 [0.54, 0.76]** | **0.63 [0.44, 0.69]** | **0.84 [0.63, 0.84]** | **0.88 [0.70, 0.91]** | **0.80 [0.59, 0.86]** | **0.94 [0.80, 0.95]** |
| STREAM† | **0.78 [0.58, 0.79]** | **0.71 [0.51, 0.73]** | **0.79 [0.57, 0.80]** | **0.91 [0.75, 0.93]** | **0.86 [0.67, 0.89]** | **0.92 [0.74, 0.94]** |
| STREAM goal-free | **0.81 [0.62, 0.81]** | **0.72 [0.52, 0.74]** | **0.86 [0.63, 0.84]** | **0.92 [0.78, 0.94]** | **0.88 [0.68, 0.90]** | **0.96 [0.79, 0.96]** |

Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree with τ = 0.65, ρ = 0.81 (mean of 500 splits).

### Crowd-to-crowd agreement (38 policies, J, all scenes): Kendall tau-b

| | Replay | SFM | ORCA | SocialVAE | STREAM† | STREAM goal-free |
| --- | --- | --- | --- | --- | --- | --- |
| Replay | 1.00 | 0.01 | 0.19 | 0.02 | 0.45 | 0.49 |
| SFM | 0.01 | 1.00 | 0.49 | -0.03 | 0.32 | 0.27 |
| ORCA | 0.19 | 0.49 | 1.00 | -0.23 | 0.47 | 0.44 |
| SocialVAE | 0.02 | -0.03 | -0.23 | 1.00 | -0.15 | -0.16 |
| STREAM† | 0.45 | 0.32 | 0.47 | -0.15 | 1.00 | 0.68 |
| STREAM goal-free | 0.49 | 0.27 | 0.44 | -0.16 | 0.68 | 1.00 |

### Per-policy J (each seed): Replay on recorded scenes vs every crowd on all scenes

| Policy | Replay, recorded | Replay, all | SFM, all | ORCA, all | SocialVAE, all | STREAM†, all | STREAM goal-free, all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4 | 0.357 | 0.453 | 0.337 | 0.495 | 0.138 | 0.399 | 0.381 |
| default | -0.124 | 0.134 | 0.253 | 0.367 | -0.285 | 0.217 | 0.171 |
| cmaes_replay_s0 | 0.432 | 0.464 | 0.365 | 0.499 | 0.200 | 0.391 | 0.352 |
| cmaes_replay_s1 | 0.413 | 0.459 | 0.368 | 0.503 | 0.174 | 0.431 | 0.364 |
| cmaes_replay_s2 | 0.346 | 0.390 | 0.346 | 0.460 | 0.193 | 0.364 | 0.312 |
| cmaes_social_force_s0 | 0.275 | 0.331 | 0.417 | 0.529 | 0.147 | 0.346 | 0.324 |
| cmaes_social_force_s1 | 0.373 | 0.313 | 0.386 | 0.464 | 0.162 | 0.318 | 0.279 |
| cmaes_social_force_s2 | 0.366 | 0.350 | 0.421 | 0.503 | 0.178 | 0.311 | 0.299 |
| cmaes_orca_s0 | 0.393 | 0.416 | 0.364 | 0.480 | 0.183 | 0.351 | 0.284 |
| cmaes_orca_s1 | 0.353 | 0.399 | 0.348 | 0.504 | 0.177 | 0.347 | 0.295 |
| cmaes_orca_s2 | 0.240 | 0.386 | 0.316 | 0.484 | 0.091 | 0.373 | 0.308 |
| cmaes_socialvae_s0 | 0.219 | 0.288 | 0.215 | 0.363 | 0.220 | 0.203 | 0.114 |
| cmaes_socialvae_s1 | 0.155 | 0.230 | 0.166 | 0.300 | 0.184 | 0.163 | 0.085 |
| cmaes_socialvae_s2 | 0.256 | 0.270 | 0.292 | 0.395 | 0.209 | 0.271 | 0.209 |
| cmaes_stream_s0 | 0.354 | 0.370 | 0.430 | 0.586 | 0.068 | 0.410 | 0.394 |
| cmaes_stream_s1 | 0.381 | 0.369 | 0.437 | 0.559 | 0.153 | 0.417 | 0.363 |
| cmaes_stream_s2 | 0.484 | 0.432 | 0.423 | 0.575 | 0.193 | 0.422 | 0.342 |
| cmaes_stream_nogoal_s0 | 0.419 | 0.411 | 0.422 | 0.568 | 0.169 | 0.463 | 0.391 |
| cmaes_stream_nogoal_s1 | 0.318 | 0.334 | 0.387 | 0.559 | 0.076 | 0.405 | 0.326 |
| cmaes_stream_nogoal_s2 | 0.372 | 0.459 | 0.395 | 0.551 | 0.137 | 0.425 | 0.380 |
| ppo_replay_s0 | 0.378 | 0.452 | 0.328 | 0.472 | 0.183 | 0.379 | 0.337 |
| ppo_replay_s1 | 0.393 | 0.433 | 0.338 | 0.478 | 0.170 | 0.388 | 0.339 |
| ppo_replay_s2 | 0.392 | 0.456 | 0.342 | 0.493 | 0.205 | 0.409 | 0.342 |
| ppo_social_force_s0 | 0.364 | 0.424 | 0.351 | 0.450 | 0.194 | 0.371 | 0.328 |
| ppo_social_force_s1 | 0.373 | 0.414 | 0.343 | 0.482 | 0.173 | 0.380 | 0.326 |
| ppo_social_force_s2 | 0.316 | 0.396 | 0.325 | 0.470 | 0.136 | 0.369 | 0.335 |
| ppo_orca_s0 | 0.351 | 0.445 | 0.342 | 0.476 | 0.155 | 0.403 | 0.360 |
| ppo_orca_s1 | 0.339 | 0.466 | 0.337 | 0.516 | 0.168 | 0.401 | 0.339 |
| ppo_orca_s2 | 0.350 | 0.454 | 0.332 | 0.477 | 0.177 | 0.400 | 0.338 |
| ppo_socialvae_s0 | 0.396 | 0.447 | 0.320 | 0.520 | 0.141 | 0.393 | 0.327 |
| ppo_socialvae_s1 | 0.304 | 0.406 | 0.347 | 0.480 | 0.186 | 0.379 | 0.315 |
| ppo_socialvae_s2 | 0.386 | 0.451 | 0.355 | 0.500 | 0.173 | 0.395 | 0.358 |
| ppo_stream_s0 | 0.307 | 0.435 | 0.333 | 0.497 | 0.140 | 0.405 | 0.354 |
| ppo_stream_s1 | 0.325 | 0.424 | 0.344 | 0.498 | 0.207 | 0.412 | 0.356 |
| ppo_stream_s2 | 0.390 | 0.462 | 0.341 | 0.501 | 0.137 | 0.403 | 0.387 |
| ppo_stream_nogoal_s0 | 0.385 | 0.443 | 0.327 | 0.462 | 0.149 | 0.397 | 0.334 |
| ppo_stream_nogoal_s1 | 0.365 | 0.432 | 0.323 | 0.501 | 0.153 | 0.352 | 0.341 |
| ppo_stream_nogoal_s2 | 0.340 | 0.438 | 0.317 | 0.498 | 0.201 | 0.393 | 0.362 |
| cmaeshard_replay_s0 | 0.388 | 0.451 | 0.401 | 0.545 | 0.153 | 0.431 | 0.383 |
| cmaeshard_replay_s1 | 0.386 | 0.495 | 0.364 | 0.500 | 0.044 | 0.449 | 0.373 |
| cmaeshard_replay_s2 | 0.501 | 0.518 | 0.408 | 0.543 | 0.233 | 0.468 | 0.404 |
| cmaeshard_social_force_s0 | 0.274 | 0.349 | 0.424 | 0.547 | 0.118 | 0.415 | 0.335 |
| cmaeshard_social_force_s1 | 0.379 | 0.421 | 0.438 | 0.557 | 0.133 | 0.413 | 0.377 |
| cmaeshard_social_force_s2 | 0.345 | 0.388 | 0.441 | 0.565 | 0.156 | 0.445 | 0.376 |
| cmaeshard_orca_s0 | 0.345 | 0.354 | 0.426 | 0.585 | 0.089 | 0.459 | 0.382 |
| cmaeshard_orca_s1 | 0.331 | 0.454 | 0.348 | 0.552 | 0.088 | 0.453 | 0.398 |
| cmaeshard_orca_s2 | 0.304 | 0.425 | 0.368 | 0.536 | -0.003 | 0.437 | 0.357 |
| cmaeshard_socialvae_s0 | 0.379 | 0.428 | 0.339 | 0.481 | 0.228 | 0.373 | 0.311 |
| cmaeshard_socialvae_s1 | 0.380 | 0.433 | 0.387 | 0.504 | 0.264 | 0.403 | 0.341 |
| cmaeshard_socialvae_s2 | 0.436 | 0.442 | 0.368 | 0.480 | 0.265 | 0.386 | 0.363 |
| cmaeshard_stream_s0 | 0.453 | 0.530 | 0.419 | 0.569 | 0.168 | 0.474 | 0.422 |
| cmaeshard_stream_s1 | 0.456 | 0.501 | 0.412 | 0.548 | 0.153 | 0.462 | 0.403 |
| cmaeshard_stream_s2 | 0.449 | 0.493 | 0.441 | 0.552 | 0.193 | 0.464 | 0.395 |
| cmaeshard_stream_nogoal_s0 | 0.344 | 0.458 | 0.390 | 0.560 | 0.193 | 0.426 | 0.387 |
| cmaeshard_stream_nogoal_s1 | 0.355 | 0.470 | 0.411 | 0.543 | 0.188 | 0.485 | 0.428 |
| cmaeshard_stream_nogoal_s2 | 0.443 | 0.504 | 0.404 | 0.557 | 0.126 | 0.487 | 0.446 |

