**Table 3S (B) held-out STEPS (test split): paired differences STREAM goal-free − baseline (as above).** Source: `results/paper_runs_2026-11-27/steps/metrics/` (stats.csv, paired.csv, kinematics_8s.csv, diversity.csv).

| STREAM goal-free − b | ADE 4.8 | ADE 8 | ADE 12 | FDE 8 | ADE 8 dense | c<0.2 m 8 s | c<0.4 m 8 s | goal reached | freezing |
|---|---|---|---|---|---|---|---|---|---|
| Constant velocity | **-0.147** | **-0.245** | **-0.371** | **-0.498** | **-0.259** | **-2.9** | **-6.0** | n.s. (+2.0) | **+3.8** |
| SFM (CV goal) | **-0.155** | **-0.225** | **-0.295** | **-0.390** | **-0.237** | **-0.1** | **-0.7** | n.s. (+1.6) | **+1.5** |
| ORCA (CV goal) | **-0.110** | **-0.169** | **-0.230** | **-0.316** | **-0.177** | n.s. (+0.0) | **+0.2** | **+2.7** | **+0.7** |
| SocialVAE (iterative closed loop) | **-0.100** | **-0.199** | **-0.366** | **-0.480** | **-0.205** | **-2.4** | **-5.6** | **+3.9** | **+2.6** |
