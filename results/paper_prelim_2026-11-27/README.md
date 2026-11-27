# Preliminary results for the RSS Stage-1 extended abstract (STREAM / STARS)

Branch `stars-final`, 2026-11-27. **No new training or simulation.** Every number here is copied from an existing
result file. `scripts/build_tables.py` reads the sources, writes `tables/*.md` and `tables/*.tex`, and logs every
value with its source file and line in `provenance.csv` (422 entries). Re-run it with
`python3 scripts/build_tables.py` from this directory.

- Claims we can and cannot make: [`claims.md`](claims.md).
- Inconsistencies between sources and which version is used here: [`inconsistencies.md`](inconsistencies.md).

Paths below are relative to `/scratch/09865/mmunje/`.

## Conventions

- **Metrics.**
  - Primary: single-sample ADE/FDE, i.e. one random sample, averaged over K = 20 draws.
  - Also reported: most-likely (prior-mean) ADE/FDE, KDE NLL, collisions or contacts at 0.2 / 0.4 m against the real rate, W1 realism, and rollout diversity.
  - minADE20 appears only in Table 3, the comparison with published methods.
- **Claim rule.** A difference is claimed only if the paired 95% block-bootstrap CI excludes 0 **and** the per-seed differences agree in sign. For the 3-seed closed-loop study, the CI must exclude 0 in each seed. Otherwise the result is "n.s." (no significant difference). Rows with n = 1 are marked and carry no claim.
- **† = oracle goal** (the track's end point), which is privileged information.
- **[LEAK]** marks a model trained on ETH/UCY test scenes (hotel, univ, zara1). These rows appear only as marked rows, never as results.
- **Model names.**
  - A: STARS pretrained on STEPS, PTDPES, Madras and Grand Central train splits only. No ETH/UCY and no ATC, so it is zero-shot on every ETH/UCY scene.
  - B: A fine-tuned leave-one-scene-out (LOSO).
  - A', B': the same with the SSL encoder as initialisation.
  - RFT: closed-loop rollout fine-tuning.
  - CV blend: 0.75 × STARS step + 0.25 × CV step.
  - Soft ORCA: ORCA with radius 0.15 m, applied only to agents whose proposed steps come within 0.4 m of each other.

## Inventory: paper experiment → available results → gaps

### P1 — joint all-pedestrian closed-loop rollouts, ETH/UCY (zero-shot and LOSO)

| Item | Status | Table / source |
|---|---|---|
| Closed loop to 12 s, 549 windows, 3 model seeds × 5 rollouts: CV, SFM†, ORCA†, SFM/ORCA with CV goal, STARS A/B, A+RFT, B+RFT, + soft ORCA, + CV blend, + blend + soft ORCA, ensemble | **complete (3 seeds)** | Table 1. `stars-final/results/stars_final_2026-11-24/tables.md` (rows), same file paired section (vs CV) |
| Goal-conditioned STARS† in the same simulator | available, **n = 1**, older model (trained with ATC, older recipe) | Table 1. `stars-improve/results/ethucy_2026-11-16_improved/metrics/aggregate.csv`, `report.md` |
| Learned published forecasters (SocialVAE, Trajectron++, AgentFormer, MoFlow, Social-GAN) rolled out in closed loop | available **only in a separate harness** (2 rollout seeds, n = 1, no CIs, to 20 s); its STARS rows are the older ATC models | Table 1b. `stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol/closed_loop_metrics.csv` |
| Realism W1 (speed, acceleration, turning, NN distance) and rollout diversity | complete for the Table 1 rows (diversity n/a for the goal-conditioned row) | Table 1 (md has all columns ± sd; tex shows speed and NN W1) |

**Gaps (P1, ETH/UCY)**
- No learned published baseline was run in the Table 1 simulator, so none has CIs or 3 seeds in closed loop.
- No goal-conditioned STARS† was trained with the current 4-dataset recipe. There is also no 3-seed goal-conditioned row.
- The closed loop of the A / B / RFT models stops at 12 s. Horizons of 16–20 s exist only in the Table 1b harness, for the older models.
- A+RFT vs B+RFT was never paired directly.
- No non-privileged row reaches ORCA†'s 12 s ADE.
- No configuration matches the real < 0.2 m contact rate: the soft filter gives 0% against a real 1.2%.

### P1 — held-out indoor (STEPS)

| Item | Status | Table / source |
|---|---|---|
| Closed-loop simulation on held-out STEPS (or any indoor dataset) | **does not exist** | none |
| Open-loop accuracy on the STEPS / PTDPES / Grand Central test splits | available, **in-domain** (the models trained on those datasets' train splits), n = 1, older pooled models (5 datasets incl. ATC) | Table 4. `…/forecasting_2026-11-19_ethucy_protocol/metrics.csv` (`pooled_*`) |
| Same for `stars_improved` (7 datasets) | available, n = 3 seeds macro / seed 2 per dataset, but **trained on ETH/UCY + ATC** | `stars-improve/results/stars_improve_2026-11-15/README.md` (not tabulated here) |

**Gaps (P1, indoor)**
- No held-out-environment STEPS experiment exists (no leave-recordings-out split, no closed loop).
- The current A / B / RFT models were never evaluated on the STEPS test split.
- Madras test numbers are excluded by agreement (4 test windows).
- ATC is dropped.

### P2 — architecture / training design space

| Item | Status | Table / source |
|---|---|---|
| Frozen vs fine-tuned encoder | ladder L4→L5 (3 seeds, seed-std criterion); A' frozen (n = 1, paired CI) | Table 2 |
| SSL vs end-to-end pretraining | A' vs A, B' vs B (3 seeds, paired CIs); ladder L5 vs scratch | Table 2 |
| Supervised multi-dataset pretraining vs scratch | B vs LOSO scratch (pooled paired CI; seeds not matched) | Table 2 |
| Linear vs GRU head; node features | 3 seeds, paired CIs (diversity study); ladder L1, L3→L4 | Table 2 |
| Decoder: deterministic / CVAE (KL) / multi-hypothesis / ensemble / MoE / bagging | 3 seeds, paired CIs, open and closed loop (diversity study); KL sweep seed 1 | Table 2, appendix |
| Decoder: diffusion / joint diffusion | **n = 1**, STEPS-only base (different from every other row) | Table 2 |
| Closed-loop stabilisation: none vs RFT | **3 seeds**, paired, closed loop; open-loop RFT seed 1 only | Table 2 |
| Executors / hybrids (CV blend, hard / soft ORCA filter, intent + SFM / ORCA) | 3 seeds, paired | Table 2, Table 1 |

**Gaps (P2)**
- The ablation ladder (`stars_ablation_2026-11-18`) has no paired CIs, so its verdicts are provisional under the agreed rule.
- Diffusion was never run on the current base.
- The open-loop effect of RFT was never measured beyond seed 1.
- The studies use different bases (see `inconsistencies.md`), so deltas are comparable only within a study.

### Comparison with published forecasters (open loop)

| Item | Status | Table / source |
|---|---|---|
| ETH/UCY LOSO, single-sample ADE/FDE, most-likely, KDE NLL, collisions, minADE20/minFDE20 vs SocialVAE, MoFlow, AgentFormer, Trajectron++ (observed-only inputs), Social-GAN, CV | complete (STARS A/B 4 seeds, B' and scratch 3 seeds, RFT 1 seed; baselines are one official checkpoint per fold) | Table 3. `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/{primary.csv, ci.csv, ci_paired.csv, two_stage_paired.csv}` |

**Gap:** the RFT rows are seed 1 only.

## Files

| File | Content |
|---|---|
| `tables/table1_closed_loop_ethucy.{md,tex}` | Table 1 (P1): closed loop, ETH/UCY realism simulator |
| `tables/table1b_learned_baselines_rollout.{md,tex}` | Table 1b: learned forecasters rolled out to 20 s (separate harness) |
| `tables/table2_design_space.{md,tex}` | Table 2 (P2). The md has every row with its source; the tex has the main rows |
| `tables/table3_open_loop_vs_published.{md,tex}` | Table 3: open loop vs published methods |
| `tables/table4_indoor_open_loop.{md,tex}` | Table 4: in-domain open loop on STEPS / PTDPES / Grand Central (the only indoor evidence) |
| `tables/tableA_everything_tried.{md,tex}` | Appendix: everything tried, one line each |
| `provenance.csv` | table, row, column, value, source file, source line |
| `claims.md`, `inconsistencies.md` | see above |
| `scripts/build_tables.py` | the generator (stdlib Python; it asserts that each Table 2 / appendix number occurs on the cited line) |

The `.tex` files use booktabs (`\toprule` etc.) and `table*` (two-column width) except Table 1b. They were **not
compiled**: no LaTeX is installed on this machine. Add `\usepackage{booktabs}` to the paper.

### Source key used in the md tables ("KEY:line")

| Key | File |
|---|---|
| FINAL_T / FINAL_R | `stars-final/results/stars_final_2026-11-24/tables.md` / `README.md` |
| IMPR_AGG / IMPR_REP | `stars-improve/results/ethucy_2026-11-16_improved/metrics/aggregate.csv` / `report.md` |
| NOETH_R | `stars-forecasting/results/ethucy_2026-11-05_noethucy/README.md` |
| BENCH_CL / BENCH_M / BENCH_R | `stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol/{closed_loop_metrics.csv, metrics.csv, report.md}` |
| PROT_P / PROT_CI / PROT_CIP / PROT_TS / PROT_TSMD / PROT_R | `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18/{primary.csv, ci.csv, ci_paired.csv, two_stage_paired.csv, two_stage.md, README.md}` |
| ABL_R | `stars-ablation/results/stars_ablation_2026-11-18/README.md` |
| DIV_R / DIV_P | `stars-diversity/results/stars_diversity_2026-11-23/{README.md, paired.csv}` |
| HYB_R | `stars-hybrid/results/stars_hybrid_2026-11-23/README.md` |
| RFT_R | `stars-rollout-ft/results/stars_rollout_ft_2026-11-18/README.md` |
| IMP15_R | `stars-improve/results/stars_improve_2026-11-15/README.md` |

I checked each source file against its copy under `stars-final/results/`. They are byte-identical, with two exceptions.
`ethucy_2026-11-16_improved/{metrics/aggregate.csv, report.md}` in `stars-final` (and in `stars-ethucy-protocol`)
have extra `stars_ep_*` rows (A/B seed 1, 4x oversampling) appended, and a few values differ in the last
floating-point digit. The goal-conditioned values used here are identical in both copies. The `stars-improve`
original is cited.
