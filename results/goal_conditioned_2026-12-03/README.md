# Goal-conditioned STREAM † evidence (2026-12-03)

**Status: gap inventory written, all runs queued; no results / conclusions yet** (conclusions only once all 3 training
seeds of every row are complete).

Goal: the same body of evidence for **STREAM †** (goal-conditioned decoder, goal = each agent's track end; two-stage
SSL-initialised encoder; STEPS / PTDPES / MADRAS / Grand Central train splits; CVAE KL 0.0799; 60 epochs + zero-shot
RFT; checkpoints `ep_tsg_pre4_s{1,2,3}` → `ep_rft_tsg_s{1,2,3}`) as exists for goal-free STREAM. The soft ORCA filter is
dropped from the main method: the main STREAM † rows are **`stream_goal_nofilter_s{1,2,3}`**; every new closed-loop row
is without the filter.

Paths relative to `/scratch/09865/mmunje/` unless absolute. `PR` = `stars-final/results/paper_runs_2026-11-27`,
`EV` = `stars-final/results/paper_revision_2026-11-30/eval_runs`, `LA` = `stars-final/results/paper_revision_2026-11-30`,
`EX` = `stars-final/results/paper_export_2026-11-27`, `EP` = `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18`,
`ABL` = `stars-final/results/stars_ablation_2026-11-18`, `DIV` = `stars-final/results/stars_diversity_2026-11-23`,
`FIN` = `stars-final/results/stars_final_2026-11-24`.

## Gap inventory: goal-free evidence → STREAM † counterpart

Status: **exists** (collect only), **new** (queued / computing here), **n/a** (not applicable or deliberately not
replicated, reason given).

| # | Evidence item | Goal-free | STREAM † | Status | Source / plan |
|---|---|---|---|---|---|
| 1 | Closed loop ETH/UCY (549 windows), ADE/FDE 4.8–20 s, contacts, goal reached, freezing, paired vs baselines | `stream_nogoal_nofilter` (EV exp1) | `stream_goal_nofilter` | exists | `EV/exp1_nofilter_ethucy.md`, `EV/ethucy/metrics` |
| 2 | Closed loop held-out STEPS (600 windows) | `stream_nogoal_nofilter` | `stream_goal_nofilter` | exists | `EV/exp1_nofilter_steps.md` |
| 3 | Density slices, 16–20 s horizons, kinematics W1, diversity | both in `EV/*/metrics/stats.csv`, `kinematics_*.csv` | same | exists (re-tabulated here) | `EV/{ethucy,steps}/metrics` |
| 4 | Realism (mean speed, W1 speed / NN, stall, diversity) | ETH/UCY | ETH/UCY | exists; **STEPS new** (CPU, from saved rollouts) | `EV/exp11_realism.md` |
| 5 | i.i.d. latent control | yes | yes | exists | `EV/exp10_iid_nofilter.md` |
| 6 | Per-scene closed-loop ADE | filtered `stream_nogoal` only | filtered `stream_goal` only | **new** for the no-filter rows (CPU) | `LA/logs_audits_computed/per_scene.csv` |
| 7 | Simple goal-directed baseline in closed loop | (CV, SFM/ORCA with CV goal) | `goal_straight` † (straight to the goal at the mean observed speed, stops within 0.3 m) | **new** (simulated, deterministic) | `paper_bench.py` `goal_straight` |
| 8 | Without RFT | S4: A+RFT vs A (end-to-end, goal-free) | `stream_goal_norft` (with filter) | exists (filtered); **no-filter row new** (`stream_goal_norft_nofilter`), open loop `ep_zs_tsg` new | `LA/logs_and_audits.md` Q2; `PR/tables` |
| 9 | Open loop vs published forecasters (Table II: 1-sample ADE/FDE, ADE_ML, minADE20, scene best-of-20, contacts; paired CIs) | B (4 seeds), A (4 seeds) | zero-shot `ep_zs_rft_tsg` (3 seeds): only ss/ML ADE and NLL in `PR/openloop`, no minADE / contacts / paired CIs on the leak-free subset | **new** (CPU, existing predictions): leak-free subset (goal beyond 12 steps) + all agents † | `EP/ci.csv`, `ci_paired.csv`, `EX/computed/ml_baselines*.csv`, `PR/openloop` |
| 10 | LOSO fine-tuned model (protocol B) | B = A + LOSO (12-config sweep, selection val minADE20); B' (two-stage) | — | **new**: B'† = `ep_tsg_pre4` + the same 12-config LOSO sweep with goals, **selection on val single-sample ADE** | `EP/README.md`; `runs/goal_conditioned/loso.sh` |
| 11 | Open-loop per horizon (1.2–4.8 s), per held-out scene | A, B, A', B' | zero-shot all agents only (`PR/openloop`) | **new** (beyond-horizon subset, per fold) | `EP/primary*.csv` |
| 12 | Data scale: ETH/UCY only (LOSO from scratch) vs pretrained | scratch vs B, open loop | — | **new**: `scratch_tsg` (same STREAM † architecture re-initialised, scratch recipe, 3 configs, select val ss ADE) + per-fold RFT; open loop + ETH/UCY closed loop; reference B'† + per-fold RFT | `EX` Table 1 row 4 |
| 13 | Without SSL init (A' vs A) | open loop, 3 seeds | — | **new**: `gc_pre_nossl` (protocol A encoder from scratch + goal) + RFT | `EP/two_stage*.{md,csv}` |
| 14 | Without node motion features | S3 det. base, E3nf | — | **new**: `gc_pre_nonf` (E3nf SSL encoder, fine-tuned) + RFT | `DIV` |
| 15 | Deterministic vs CVAE decoder (open + closed loop with RFT) | S3 | — | **new**: `gc_pre_det` + RFT | `DIV`, `EX` rows 6a/6b |
| 16 | Frozen SSL encoder | A' frozen (1 seed), ladder L4 vs L5 | — | **new**: `gc_pre_frozen` + RFT with the encoder kept frozen (`--freeze-init-encoder`) | `EP/two_stage_paired.csv`, `ABL` |
| 17 | Speed deficit diagnosis | B closed-loop speed (EP README), RFT speed drift (EX row 7) | STREAM † 0.43 vs 0.47 m/s | **new**: diagnosis + 2 RFT variants (progress weight 3; `--goal-beyond-horizon` in RFT) | this folder |
| 18 | Runtime | — | STREAM no-filter step | exists | `EV/exp13_runtime.md` |
| 19 | Agent-perturbation probe | (none) | STREAM † ± filter | exists | `PR/probe`, `EV/exp9a_probe.md` |
| 20 | Robot-policy matrix crowd | — | STREAM † | exists | `stars-policy-transfer/docs/results/policy_matrix_2026-11-30` |
| 21 | Preference-study clips, qualitative figure | — | STREAM † | exists | `PR/figures/qualitative`, `stars-simulator-preference-study` |
| 22 | 20 s closed-loop contacts (Table 2b claim) | older STARS rows | `stream_goal_nofilter` at 20 s | exists (re-tabulated from `EV` stats at 20 s) | `EV/ethucy/metrics/stats.csv` |
| 23 | Soft-ORCA filter ablation, filter diagnostics, TTC / generic ORCA, CV blend | S4 | STREAM † | n/a (filter / blend dropped from the main method) | `EV` |
| 24 | Sampling-family study (ensembles, multi-hypothesis, MoE), KL trade-off, diffusion decoders, original-STARS ladder L0–L3 | S1 / S3 / STEPS-only base | — | n/a (design-space studies on other bases; the decisions they support are inherited; not re-run) | `DIV`, `ABL`, `EX` appendix |

## Runs (queue `runs/goal_conditioned/`)
All recipes are the existing ones with one change:
- `pretrain.sh ABL SEED` = `runs/paper_runs/pretrain_goal.sh` with one change (nossl / nonf / det / frozen); 60 epochs.
- `rft.sh NAME SEED` = `runs/paper_runs/rft.sh … tsg` (12 epochs × 300 batches, LR 5e-5, 4 → 12 curriculum, progress 1,
  closed-loop selection). Speed variants on `ep_tsg_pre4_s{k}`: `prog` (`--rft-speed-weight 3`), `gbh`
  (`--goal-beyond-horizon`: goals reached within 12 steps are invalid during RFT).
- `loso.sh` = `stars-ethucy-protocol/runs/ethucy_protocol/loso.sh` recipes (`loso_ts` sweep, `scratch`, `loso_rft`) with
  the goal-conditioned init and `--select mean_ade`; selection per fold by `goal_conditioned.py select`.
- Closed loop: `paper_bench.py sim` (5 rollout seeds, no filter), ETH/UCY + STEPS (LOSO rows: ETH/UCY only, the
  window's held-out-scene checkpoint). Open loop: `forecast_bench.predict` (K = 20 + `_mode`).
- Breadth-first: every seed-1 request sorts before seed 2's. 30-min `--exclusive` chunks, 2 workers per GPU,
  `gpu` (keeper max 3) + 1 `gpu-dev`.

**GPU-hour estimate (work):** 12 stage-A pretrainings × ~2.7 h ≈ 32; 18 RFT runs × ~1.2 h ≈ 22; LOSO sweeps
(180 B'† + 45 scratch runs) ≈ 10; 30 per-fold RFT runs ≈ 2.5; predictions + closed-loop sims ≈ 3 → **≈ 70 GPU-h**
(below 80), plus idle / restart overhead of exclusive nodes while dependencies wait.

## Code changes (additive; existing rows unchanged)
- `src/baselines/train_stars_ma.py`: `--freeze-init-encoder` (RFT of the frozen-encoder ablation; default off).
- `src/forecast_bench/predict.py`: kinds `zs_tsg` (STREAM † stage A) and `zs_gc_<name>` (`gc_rft_<name>`).
- `simplenavsim/scripts/paper_bench.py`: `goal_straight` row; `GC` variants (no filter; per-fold LOSO rows); paired rows
  vs `stream_goal_nofilter` and `goal_straight`.
- `simplenavsim/scripts/goal_conditioned.py`: LOSO selection, open-loop subset tables.

**Reproduction checks.** `cv` and `orca` re-simulated through the modified `paper_bench.py` are bit-identical to
`PR/ethucy/trajectories` (max |diff| 0). The open-loop code with subset "all" reproduces `EP/ci.csv` (every metric and
CI bound, all baselines, A and B) and `EX/computed/ml_baselines.csv` exactly (difference 0). A re-run of
`stream_goal_nofilter_s1` (`stream_goal_nofilter_repro`) is queued as the GPU noise-floor check.
