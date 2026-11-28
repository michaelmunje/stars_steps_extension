# Paper preliminary runs (2026-11-27)

Closed-loop crowd simulation for the RSS Stage-1 extended abstract. Everything in this folder comes from
`simplenavsim/scripts/paper_bench.py` (simulation, metrics, stats), `paper_tables.py` (Table 3),
`paper_openloop.py`, `paper_probe.py`, `paper_diag.py` and `paper_clips.py`; queue scripts in `runs/paper_runs/`.

## Setup
- **STREAM** = STARS SSL encoder (two-stage, fine-tuned) + node motion features, 24-NN / 10 m graph, CVAE decoder
  (KL 0.0799), trained on STEPS / PTDPES / MADRAS / Grand Central train splits (no ETH/UCY, no ATC), 60 epochs,
  then zero-shot rollout fine-tuning (RFT); executed through the soft ORCA filter (r = 0.15 m, gap 0.4 m).
  Goal-conditioned (†) and goal-free variants; 3 training seeds × 5 rollout seeds.
- Goals = each track's last recorded position (the same oracle goal SFM† / ORCA† receive). No `--goal-beyond-horizon`.
- **Window sets:** ETH/UCY zero-shot (549 windows, 5 scenes); STEPS held-out (600 of 2,490 windows from the 20
  test-split recordings, seed 0).
- Closed loop: re-plan every 0.4 s (predict 4.8 s, execute one step); SocialVAE predict 12 / execute 4.
- CIs: paired 95% block bootstrap (blocks of 50 steps of one recording, stratified by scene, 2,000 reps). Claims
  need the CI to exclude 0 with the same sign in all 3 training seeds.

## Files
- `tables/`: Table 3 main / realism / density / extended (16–20 s) / paired, for `ethucy` and `steps` (.md + .tex).
- `ethucy/metrics`, `steps/metrics`: per-window metrics, stats, paired, kinematics. Trajectories are not committed
  (regenerate with `paper_bench.py sim`).
- `openloop/`: open-loop scoring of both STREAM variants (goal rows split into goal beyond / within the horizon).
- `probe/`: agent-perturbation probe (head-on, crossing, abrupt stop; 100 scenes).
- `diagnostics/`: soft/hard filter corrections, throughput (NVIDIA GB200).
- `figures/qualitative/`: qualitative row figure (`paper_figure_qual.py`).

## Metric definitions (Table 3 notes)
- Contacts: share of scored agents within 0.2 / 0.4 m of another simulated agent at some step up to 8 s,
  observed walking groups excluded.
- Goal reached: agents with a full 3.2 s history whose recorded track ends strictly after the last observed step,
  inside the simulated window and not at the recording end; reached if within 0.5 m of the goal at any step.
- Freezing: ≥ 5 consecutive steps (2 s) with simulated speed < 0.05 m/s, > 1 m from the goal, while the recorded
  pedestrian moves > 0.2 m/s.
- STEPS turning-rate W1 is dominated by heading jitter in the recorded data (~100–125 deg/s for every method); not
  reported.
