# Goal-conditioned STREAM † evidence (2026-12-03)

**Status: complete.** Every planned run finished for all 3 training seeds (closed loop: 3 training × 5 rollout seeds;
open loop: K = 20 per seed). Conclusions below use only these complete results. Claim rule: the paired 95% block-bootstrap
CI excludes 0 with the same sign in all 3 training seeds.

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

## Comparison table: goal-free evidence → STREAM † counterpart

Main rows: goal-free = `stream_nogoal_nofilter` (closed loop) / A, B (open loop); STREAM † = `stream_goal_nofilter`
(closed loop) / `ep_zs_rft_tsg` (open loop). Values: pooled point estimate [95% CI]; "claim" as defined above.

| Evidence item | Goal-free | STREAM † | Source |
|---|---|---|---|
| Closed loop ETH/UCY, ADE 4.8 / 8 / 12 s | 0.486 / 0.861 / 1.305 | 0.414 / 0.708 / 1.031; lower than goal-free at every horizon (claim: −0.07, −0.15, −0.27 m) | `closed_loop_main_ethucy.md` |
| Closed loop ETH/UCY, contact < 0.2 / < 0.4 m @ 8 s (real 1.2 / 15.6 %) | 6.1 / 16.5 % | 8.0 / 20.2 %; difference vs goal-free n.s. (seeds 1, 2 +, seed 3 ≈ 0) | same |
| Closed loop ETH/UCY, goal reached / freezing | 45.5 / 17.1 % | 85.1 / 10.1 % (claim vs goal-free: +37 to +42 pp; freezing −1.4 to −12.5 pp) | same |
| Closed loop STEPS (600 held-out windows), ADE 4.8 / 8 / 12 s | 0.106 / 0.140 / 0.169 | 0.097 / 0.123 / 0.143 | `closed_loop_main_steps.md` |
| STEPS contacts / goal reached / freezing | 0.0 / 0.2 %; 51.0 %; 6.9 % | 0.1 / 0.3 %; 73.7 %; 6.3 % | same |
| Straight-to-goal † baseline (new) | STREAM goal-free vs it: ADE 4.8 / 8 s lower (claim), 12 s n.s.; fewer contacts (claim); goal reached −46 pp | **STREAM † lower ADE than straight-to-goal † at 4.8 / 8 / 12 s (ETH/UCY −0.18 / −0.24 / −0.27 m; STEPS also, claim)**, fewer contacts (claim: −10 to −11 pp < 0.2 m on ETH/UCY), but goal reached lower (−4.7 to −8.9 pp) and freezing higher (+2.9 to +7.5 pp) (claims) | `closed_loop_main_{ethucy,steps}.md` |
| vs SFM † / ORCA † (oracle goal) | — | lower ADE at all horizons (claim); more contacts (claim); goal reached vs ORCA † lower (claim), vs SFM † n.s.; more freezing (claim) | same |
| vs SocialVAE, CV, SFM/ORCA with CV goal | lower ADE at 8 / 12 s (EV exp1) | lower ADE at all horizons, fewer contacts than CV / SocialVAE, more than SFM/ORCA-CV, higher goal reached (all claim) | same |
| Realism ETH/UCY (mean speed real 0.466; W1 speed; W1 NN; stall; diversity @ 8 s) | 0.411; 0.055; 0.030; 5.3 %; 0.244 | 0.428; 0.041; 0.035; 2.0 %; 0.134 (vs goal-free only diversity differs, claim; speed difference not consistent across seeds) | `closed_loop_main_ethucy.md` realism block |
| Realism STEPS (new; real 0.092 m/s, stall 27.4 %) | 0.036; 0.056; 0.008; 38.2 %; 0.069 | 0.039; 0.055; 0.007; 33.8 %; 0.036 | `closed_loop_main_steps.md` realism block |
| Long horizons ETH/UCY: ADE 16 / 20 s; contact < 0.4 m @ 20 s | 1.647 / 1.931; 8.7 % | 1.255 / 1.411; 15.4 % (ORCA † 1.449 / 1.590) | `closed_loop_extra.md` |
| Density slices ETH/UCY ADE 8 s sparse / medium / dense | 1.002 / 0.564 / 0.936 | 0.795 / 0.471 / 0.769 | same |
| Per-scene closed-loop ADE (no filter; new) | in `per_scene_ethucy.csv` | lower than ORCA † on eth, univ, zara1, zara2 at 8 s and univ, zara2 at 12 s (claim); hotel n.s.; lower than goal-free on all 5 scenes at 8 s (claim) | `closed_loop_extra.md`, `per_scene_ethucy.csv` |
| i.i.d. latent, runtime, probe, policy matrix, preference clips, qualitative figure | as before | exist (unchanged) | `EV/exp10_iid_nofilter.md`, `EV/exp13_runtime.md`, `PR/probe`, policy matrix |
| Open loop vs published (Table II), leak-free subset (goal beyond 12 steps, 32,942 agents) | B 0.567 ss ADE; A 0.571; goal-free STREAM 0.554 | **0.423 [0.380, 0.484]** ss ADE; FDE 0.772; ADE_ML 0.364; minADE20 0.212; scene best-of-20 0.282; contact < 0.2 m 4.5 % | `openloop.md` |
| Paired vs each published baseline (leak-free) | B: lower ss ADE than all 5 (EX Table 2) | lower ss ADE, ss FDE, ADE_ML than all 5 baselines and CV (claim); minADE20 lower than SocialVAE, Trajectron++, Social-GAN, CV (claim), n.s. vs MoFlow / AgentFormer; contacts n.s. vs all | `openloop.md` |
| Paired vs goal-free STREAM / A / B / B' (leak-free) | — | ss ADE −0.13 to −0.15, ss FDE −0.38 to −0.44, ADE_ML −0.08 to −0.10, minADE20 −0.02 to −0.04 m (all claim); contacts n.s. | `openloop.md` |
| All agents † (goal may lie inside the horizon) | B 0.574 | 0.423; same claims (`openloop_paired_all.csv`) | `openloop.md` |
| LOSO fine-tuned (B'†, new; selected on val ss ADE) | B 0.567 (leak-free) | B'† 0.405 [0.362, 0.466]; vs STREAM † zero-shot: ss ADE −0.020 (claim), minADE20 +0.024 (claim, worse), ADE_ML / FDE n.s.; vs B: ss ADE −0.17 (claim) | `openloop.md` |
| Per horizon 1.2–4.8 s, per held-out scene | `EP/primary*.csv` | `openloop.md` (leak-free) | |
| Ablation: ETH/UCY only (new) | open loop: scratch worse than B by +0.075 ss ADE | open loop: scratch † worse than B'† by +0.040 ss ADE, +0.064 ADE_ML, +0.071 minADE20 (claim); with per-fold RFT the same (claim). Closed loop: ETH/UCY-only † vs B'† + RFT ADE n.s., contacts +5 / +7 pp (claim), goal reached −11.7 pp (claim); both worse than zero-shot STREAM † (claim, ADE 8 s 0.93 vs 0.71) | `openloop.md`, `closed_loop_ablations_ethucy.md` |
| Ablation: without SSL init | A' − A: −0.009 ss ADE, n.s. by the claim rule | open loop: ss ADE n.s. (+0.009, 2/3 seeds), ADE_ML +0.013 / minADE20 +0.013 (claim, worse); closed loop ETH/UCY ADE 4.8 / 8 / 12 s worse (claim; 0.439 / 0.746 / 1.090), more freezing (claim); STEPS n.s. | same |
| Ablation: without node motion features | +0.018 ss ADE (S3, claim) | open loop ss ADE +0.052, ADE_ML +0.040 (claim); closed loop ETH/UCY ADE 4.8 s worse (claim), 8/12 s n.s., goal reached −7.7 pp and freezing +4.8 pp (claim); STEPS ADE 4.8 / 8 s worse (claim) | same |
| Ablation: deterministic decoder | open loop det. better; closed loop CVAE + RFT better (S3) | open loop det. ss ADE −0.061 (claim, better), minADE20 +0.150 (claim, worse), ADE_ML n.s.; closed loop ADE n.s. on both sets, contacts higher on ETH/UCY (claim: 11.1 vs 8.0 % < 0.2 m), diversity 0 | same |
| Ablation: frozen SSL encoder | A' frozen worse (1 seed) | open loop ss ADE +0.035 (claim); closed loop ETH/UCY ADE worse at all horizons, contacts higher (13.4 vs 8.0 %), freezing higher (claims); STEPS ADE 4.8 / 8 s and contacts worse (claim) | same |
| Ablation: without RFT (no filter, new row) | A+RFT − A: −0.11 m ADE 8 s (S4) | without RFT ADE 4.8 / 8 / 12 s worse (ETH/UCY 0.518 / 0.983 / 1.547; claim), contacts higher, goal reached −4.6 pp (claim); STEPS ADE worse (claim); open loop (STREAM † − without RFT): ss ADE n.s., ADE_ML / minADE20 +0.003–0.005 (claim, slightly worse with RFT) | `closed_loop_ablations_*.md`, `openloop.md` |
| Speed deficit (new) | goal-free 0.411 m/s @ 8 s | see "Speed investigation" | `speed_by_category.md`, `closed_loop_speed_*.md` |
| Noise floor | — | identical re-run of seed 1: ADE 8 s 0.70100 vs 0.70100, goal reached 87.06 vs 87.11 % | `closed_loop_repro_ethucy.md` |

## Speed investigation (descriptive diagnosis + 2 RFT variants; nothing adopted)

**Diagnosis** (`speed_by_category.md`; first 8 s, steps where the recorded track exists, agents with full history):
- ETH/UCY: STREAM † moves at 0.90× the recorded speed overall, the same ratio as goal-free STREAM. Moving agents are at
  0.93× (goal-free 0.95×), and the ratio is the same with near and medium goals (0.90×). Agents with far goals (> 12 s)
  are 1.04× (faster than recorded). Standing agents (recorded speed < 0.2 m/s) are at 0.43× (goal-free 0.19×).
  The first simulated step is already 4% slow for moving agents (0.961 vs 1.000 m/s).
- STEPS: 0.50× overall (goal-free 0.49×). The gap is about 2×, not 5×. Standing agents (83% of agents) are at 0.22×;
  their recorded motion is 0.07 m/s, mostly small drift. Moving agents are at 0.76× (goal-free 0.80×); the lowest is
  0.62× for moving agents whose goal is > 12 s away.
- **The deficit is not specific to the goal decoder.** Goal-free STREAM shows it at the same size. With near goals
  STREAM † is about 4% slower than goal-free (ETH/UCY 1.034 vs 1.077 m/s).

**Variants** (RFT only; one change each; all 3 seeds; `closed_loop_speed_{ethucy,steps}.md`). Values are vs STREAM †
(no filter), per seed.

| Variant | ETH/UCY mean speed @ 8 s (real 0.466) | W1 speed | ADE 4.8 / 8 / 12 s | goal reached | freezing | STEPS mean speed (real 0.092) | STEPS other |
|---|---|---|---|---|---|---|---|
| STREAM † | 0.428 | 0.041 | 0.414 / 0.708 / 1.031 | 85.1 % | 10.1 % | 0.039 | — |
| progress weight 3 (`prog`) | 0.438; +0.008 to +0.014 (claim) | n.s. | n.s. | n.s. | n.s. | 0.043, n.s. | ADE 4.8 / 8 s +1 to +6 mm (claim, worse); stall lower (claim) |
| no within-horizon goals in RFT (`gbh`) | 0.417; −0.003 to −0.018 (claim, slower) | +0.004 to +0.015 (claim, worse) | 4.8 / 8 s −7 to −28 mm (claim, better); 12 s n.s. | −3.5 to −9.2 pp (claim) | n.s. | 0.034, n.s. | goal reached −4.6 to −6.1 pp (claim) |

Neither variant closes the gap. The progress term closes about a quarter of the ETH/UCY mean-speed gap (0.428 → 0.438 vs 0.466 m/s), with no
ADE or W1 change, and does not change STEPS speed. Removing within-horizon goals makes agents slower and reach fewer goals. Open loop: `prog` n.s.;
`gbh` ss ADE +0.025 (claim, worse).

## Notes / caveats
- B'† used the same 12 configs as B / B'. Selection was on val single-sample ADE (B, B' used val minADE20), and it
  chose LR 3e-4 for 30 epochs on every fold and seed. That is the largest LR in the grid (`loso_selection/`). The
  ETH/UCY-only † scratch runs chose LR 1e-3, mostly 200 epochs (14/15).
- The ETH/UCY-only † model is the STREAM † architecture re-initialised. The goal-free scratch control used the
  `si_final_base_s2` architecture, so the goal-free and † scratch rows are not architecture-matched.
- LOSO rows in closed loop: each window is simulated with the checkpoint of its held-out scene (ETH/UCY only, no STEPS
  row). Per-fold RFT used the protocol's `loso_rft` recipe.
- Frozen-encoder ablation: during RFT the encoder stayed frozen (`--freeze-init-encoder`; checked: encoder weights
  identical to the SSL checkpoint).
- Realism W1 uses agents scored at 8 s. The category speeds use all agents with full history, so the numbers differ
  slightly.
- Two workers per GPU ran out of memory in RFT. 17 requests failed with OOM and were re-run (resumed) with one worker
  per GPU; their failed logs are in `runs/goal_conditioned/queue_failed/`. Two evaluation requests failed on a path
  bug (`experiments/stars_ma/runs` is a symlink to `stars-forecasting`, so `..` paths broke) and on a misplaced
  `__main__` guard; both were fixed and re-run. All 319 requests finished with exit 0.
- Checkpoints `gc_pre_*` / `gc_rft_*` are in `experiments/stars_ma/runs` (=
  `/scratch/09865/mmunje/stars-forecasting/experiments/stars_ma/runs`). LOSO runs are in
  `experiments/forecast_bench/loso/sweep/{loso,scratch,loso_rft,scratch_rft}_tsg_s*`.

## Files
- `openloop.md`, `openloop/*.csv`: open-loop tables (subsets beyond / all; paired pooled + per seed; per fold, per horizon).
- `closed_loop_main_{ethucy,steps}.md`: main closed-loop table + realism, incl. straight to goal †.
- `closed_loop_ablations_{ethucy,steps}.md`, `closed_loop_speed_{ethucy,steps}.md`, `closed_loop_repro_ethucy.md`.
- `closed_loop_extra.md`, `per_scene_ethucy.csv`: 16 / 20 s, density slices, per-scene.
- `speed_by_category.{md,csv}`, `loso_selection/`.
- `{ethucy,steps}/metrics/`: per_window, stats, paired, kinematics (methods scored in `EV` copied via `--reuse`);
  trajectories are symlinks / not committed.
- Pipeline: `runs/goal_conditioned/enqueue.sh` (queue), `finish.sh` (CPU post-processing), `goal_conditioned.py olmd`.

**Compute:** 47 Slurm jobs, 18.6 node-hours = **74.5 GPU-h** allocated (exclusive 4-GPU nodes, including idle and
restart time).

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
`stream_goal_nofilter_s1` (`stream_goal_nofilter_repro`) matches the original to < 0.1 mm ADE. All existing rows of
`EV/{ethucy,steps}/metrics/stats.csv` and `paired.csv` are reproduced by the new stats (max |diff| 2e-15).
