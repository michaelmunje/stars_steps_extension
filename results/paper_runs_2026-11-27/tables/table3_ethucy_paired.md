**Table 3E (A) zero-shot ETH/UCY: paired differences STREAM-goal − baseline (ADE/FDE in m, rates in points), mean of the 3 per-training-seed differences; bold = the paired 95% block-bootstrap CI excludes 0 with the same sign in all 3 seeds.** Source: `results/paper_runs_2026-11-27/ethucy/metrics/` (stats.csv, paired.csv, kinematics_8s.csv, diversity.csv).

| STREAM-goal − b | ADE 4.8 | ADE 8 | ADE 12 | FDE 8 | ADE 8 dense | c<0.2 m 8 s | c<0.4 m 8 s | goal reached | freezing |
|---|---|---|---|---|---|---|---|---|---|
| Constant velocity | **-0.077** | **-0.189** | **-0.380** | **-0.660** | **-0.210** | **-14.6** | **-9.4** | **+39.6** | **+3.4** |
| SFM (CV goal) | **-0.195** | **-0.338** | **-0.502** | **-0.817** | **-0.360** | **-1.2** | **+5.2** | **+42.7** | **-5.0** |
| ORCA (CV goal) | **-0.148** | **-0.275** | **-0.437** | **-0.747** | **-0.297** | n.s. (+0.0) | **+19.4** | **+40.5** | **-11.7** |
| SFM (true goal) † | **-0.155** | **-0.250** | **-0.307** | **-0.348** | **-0.273** | **-1.1** | **+5.1** | **-3.6** | **+5.0** |
| ORCA (true goal) † | **-0.140** | **-0.179** | **-0.188** | **-0.168** | **-0.198** | n.s. (+0.0) | **+18.7** | **-6.3** | **+4.5** |
| SocialVAE (iterative closed loop) | **-0.219** | **-0.416** | **-0.640** | **-1.108** | **-0.443** | **-15.8** | **-11.8** | **+46.5** | n.s. (-3.2) |
| STREAM (goal-free) | **-0.071** | **-0.150** | **-0.265** | **-0.492** | **-0.162** | n.s. (+0.0) | **+4.4** | **+39.3** | **-7.0** |
| SocialVAE (iterative) + soft ORCA | **-0.213** | **-0.405** | **-0.625** | **-1.088** | **-0.428** | n.s. (+0.0) | **-9.1** | **+46.2** | n.s. (-3.2) |
| STREAM (goal-conditioned) † without soft ORCA | **+0.005** | **+0.010** | **+0.016** | **+0.028** | **+0.014** | **-8.0** | n.s. (-0.4) | n.s. (-0.2) | n.s. (-0.1) |
| STREAM-goal † without RFT (ablation) | **-0.098** | **-0.258** | **-0.483** | **-0.658** | **-0.304** | n.s. (+0.0) | **-4.7** | **+5.7** | n.s. (-3.2) |
