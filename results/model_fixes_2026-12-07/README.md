# D7 model fixes: STREAM † weaknesses, diagnoses, one-change fixes (ledger, started 2026-12-07)

Plan: `docs/model_weaknesses_2026-12-07.md`. Default model: STREAM † = `ep_rft_tsg_s{1,2,3}`.
Rule: a change is adopted only if the paired block-bootstrap 95 % CI excludes 0 with the same sign in all 3 training
seeds (on the metric it targets) **and** ADE is not worse; one change at a time against a matched control.
Branch `model-fixes`, worktree `/scratch/09865/mmunje/stars-fixes`.

## 0. Tools

* `simplenavsim/scripts/scorecard.py` — the scorecard for any checkpoint (`--runs <run stem>` →
  `experiments/stars_ma/runs/<stem>_s{1,2,3}`; closed loop without filter through `paper_bench`, method
  `stream_ck_<stem>_s<k>`). Held-out ETH/UCY (549 windows) + STEPS test (600), 3 seeds × 5 rollouts. Metrics: ADE
  4.8/8/12 s, FDE 8 s, overlap < 0.2 m and close pass < 0.4 m (% scored agents, 8 s, groups excluded), speed ratio
  (sim / recorded speed over the same agent-steps, 8 s), mean speed, speed W1, NN-distance W1, goal reached,
  freezing, spread across rollouts at 4.8 / 8 s and spread / error (1 = as spread as a calibrated sampler, < 1
  under-dispersed), energy score at 8 s (proper; lower better), walking-group cohesion (observed group pairs that
  stay < 1.5 m for 8 s). `compare --pairs a:b` gives paired per-seed CIs and the claim.
  Trajectories in `experiments/model_fixes/scorecard` (git-ignored); tables in `scorecard/`.
* `simplenavsim/scripts/mf_diagnose.py` — W1 overlap classes, W2 speed per horizon / observed-speed bucket,
  open-loop speed and spread per forecast step, W3 freezing classes (`diag/`).
* Code changes (all off by default, existing checkpoints / runs unchanged): `train_stars_ma.py`
  `--rft-overlap-weight/--rft-overlap-radius` (W1), `--rft-speed-dist-weight` (W2b), `--rft-energy` (W5/W2);
  `sim.Stars.with_goal_fn` + `floorplan.WaypointGoals` (W4); `paper_bench` method `stream_ck_*`;
  `floorplan_bench` methods `fp_*_wp_s<k>`.
* Jobs: `runs/model_fixes/` (queue + keeper, IRI26025, ≤ 2 nodes). Fine-tunes: `runs/model_fixes/ft.sh` = the
  walkability control recipe (6 more RFT epochs of `ep_rft_tsg_s<k>`, 12-step rollouts, LR 5e-5, closed-loop val
  selection) + one change → `mf_<name>_s<k>`. Matched control = `wm_ft_nomap_s<k>` (that exact recipe, no change).

(results below)
