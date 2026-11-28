**Table 3S (B) held-out STEPS (test split): paired differences STREAM-goal − baseline (ADE/FDE in m, rates in points), mean of the 3 per-training-seed differences; bold = the paired 95% block-bootstrap CI excludes 0 with the same sign in all 3 seeds.** Source: `results/paper_runs_2026-11-27/steps/metrics/` (stats.csv, paired.csv, kinematics_8s.csv, diversity.csv).

| STREAM-goal − b | ADE 4.8 | ADE 8 | ADE 12 | FDE 8 | ADE 8 dense | c<0.2 m 8 s | c<0.4 m 8 s | goal reached | freezing |
|---|---|---|---|---|---|---|---|---|---|
| Constant velocity | **-0.155** | **-0.262** | **-0.396** | **-0.547** | **-0.274** | **-2.9** | **-5.9** | **+24.5** | **+3.3** |
| SFM (CV goal) | **-0.164** | **-0.241** | **-0.321** | **-0.439** | **-0.252** | **-0.1** | **-0.6** | **+24.2** | **+1.0** |
| ORCA (CV goal) | **-0.119** | **-0.186** | **-0.255** | **-0.365** | **-0.192** | n.s. (+0.0) | **+0.3** | **+25.3** | n.s. (+0.2) |
| SFM (true goal) † | **-0.122** | **-0.166** | **-0.205** | **-0.256** | **-0.176** | n.s. (-0.0) | **-0.7** | **-12.7** | **+3.9** |
| ORCA (true goal) † | **-0.080** | **-0.112** | **-0.145** | **-0.182** | **-0.114** | n.s. (+0.0) | **+0.3** | **-14.5** | **+4.1** |
| SocialVAE (iterative closed loop) | **-0.109** | **-0.216** | **-0.392** | **-0.529** | **-0.220** | **-2.4** | **-5.6** | **+26.4** | **+2.1** |
| STREAM (goal-free) | **-0.009** | **-0.017** | **-0.026** | **-0.049** | **-0.015** | n.s. (+0.0) | n.s. (+0.1) | **+22.6** | **-0.5** |
| SocialVAE (iterative) + soft ORCA | **-0.109** | **-0.214** | **-0.388** | **-0.524** | **-0.218** | n.s. (+0.0) | **-4.7** | **+26.5** | **+2.2** |
| STREAM (goal-conditioned) † without soft ORCA | **+0.001** | **+0.001** | **+0.001** | **+0.001** | **+0.001** | n.s. (-0.1) | n.s. (-0.0) | n.s. (-0.1) | n.s. (-0.0) |
| STREAM-goal † without RFT (ablation) | **-0.009** | **-0.013** | **-0.018** | **-0.029** | **-0.013** | n.s. (+0.0) | n.s. (-0.2) | n.s. (+3.4) | **-0.6** |
