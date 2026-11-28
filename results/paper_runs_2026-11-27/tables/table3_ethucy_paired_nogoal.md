**Table 3E (A) zero-shot ETH/UCY: paired differences STREAM goal-free − baseline (as above).** Source: `results/paper_runs_2026-11-27/ethucy/metrics/` (stats.csv, paired.csv, kinematics_8s.csv, diversity.csv).

| STREAM goal-free − b | ADE 4.8 | ADE 8 | ADE 12 | FDE 8 | ADE 8 dense | c<0.2 m 8 s | c<0.4 m 8 s | goal reached | freezing |
|---|---|---|---|---|---|---|---|---|---|
| Constant velocity | n.s. (-0.007) | **-0.040** | **-0.115** | **-0.168** | **-0.048** | **-14.6** | **-13.8** | n.s. (+0.3) | **+10.4** |
| SFM (CV goal) | **-0.124** | **-0.188** | **-0.236** | **-0.324** | **-0.198** | **-1.2** | n.s. (+0.8) | **+3.4** | n.s. (+2.0) |
| ORCA (CV goal) | **-0.077** | **-0.126** | **-0.171** | **-0.254** | **-0.135** | n.s. (+0.0) | **+15.0** | n.s. (+1.2) | n.s. (-4.7) |
| SocialVAE (iterative closed loop) | **-0.148** | **-0.266** | **-0.374** | **-0.616** | **-0.281** | **-15.8** | **-16.2** | **+7.2** | n.s. (+3.8) |
