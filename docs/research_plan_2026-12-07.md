# Research plan after the RSS submission (started 2026-12-07)

Goal: test the central hypothesis directly — STREAM, trained on human trajectories only, is a crowd simulator that responds realistically to a controlled agent / robot and yields better navigation policies.

| # | Direction | Worktree / branch | Status |
|---|---|---|---|
| D1 | Controlled-agent test (a recorded human replayed as the "robot") + perturbation probe | `/scratch/09865/mmunje/stars-controlled` / `controlled-agent` | done: STREAM responds only near the controlled agent (−7.6% / −18% 8 s ADE within 1 m, claim), same as SocialVAE+RFT; under-reacts to abrupt moves (probe). Branch pushed |
| D2 | PeRoI: convert, zero-shot eval (robot as replayed node, robot-blind ablation, by avoid/neutral/attract), then fine-tuning scaling | `/scratch/09865/mmunje/stars-peroi` / `peroi` | zero-shot: no measurable robot response in 2+ ped windows (seen≈blind≈mirrored robot); apparent gain = lone-pedestrian slowdown fixed by any extra node (new weakness, sent to D7). Fine-tuning: 8 s ADE 0.94→0.61 at 100%, pretrained beats scratch (~2–3× data saving); after FT the robot position matters (real < mirrored/blind, all seeds) but a phantom node at the usual robot spot gives the same gain on no-robot recordings → landmark effect, not a robot response. Branch pushed |
| D3 | Policy matrix, stronger: PPO rows, Replay row, harder/denser scenes, ranking agreement with recorded crowds | `/scratch/09865/mmunje/stars-policy2` / `policy-v2` | launched |
| D4 | Pretraining data-scaling curve (fractions of the 218.6 h) | `/scratch/09865/mmunje/stars-scaling` / `data-scaling` | launched |
| D5 | RQ3 prerequisites: floor-plan STREAM inside SimpleNavSim, long episodes (≥ 60 s) with entry/exit spawning, stationary-crowd fidelity | `/scratch/09865/mmunje/stars-longsim` / `long-episodes` | crowd-level done (STREAM right make-up, but freezes over minutes); robot-aware entry done (0 warm-up collisions), atrium CMA-ES pipeline works (~1.5 GPU-day per full run); full atrium policy training on hold until D7 fixes freezing. Branch pushed |
| D6 | Human preference study labels | user (needs participants / Prolific) | waiting on user |
| D7 | Model weaknesses: scorecard, diagnoses, one-change fixes (docs/model_weaknesses_2026-12-07.md) | `/scratch/09865/mmunje/stars-fixes` / `model-fixes` | diagnoses done (overlaps = grazes by standing agents in dense windows; under-speed + freezing = standing agents fail to start walking, caused by RFT; RFT collapses rollout spread 1.23→0.15 m); open loop: final model better than old checkpoint; fixes ovl/spd/kl/es + waypoints running |
| D8 | Data-derived obstacle maps (where people don't walk): tune vs the GDC floor plan, per-timespan maps, train from the start, compare to floor plan / no map | `/scratch/09865/mmunje/stars-obstmaps` / `obstacle-maps` | launched |

Each agent writes `results/<topic>_2026-12-07/README.md` in its worktree and keeps a one-line status in `STATUS` there.
