# Paper export for the RSS Stage-1 extended abstract (STREAM), 2026-11-27

Branch `stars-final`. **No training and no simulation.** Every number comes from an existing result file, with two
exceptions computed here from **saved prediction files** using the repository's unchanged scoring code on the login
node (CPU). They are marked **[computed]** wherever they appear:
1. paired CIs for the ablation ladder (the ladder results had seed std only);
2. ground-truth contact rates under the Table-2 contact definition, and open-loop paired CIs for the STEPS-only diffusion rows.

The script is `scripts/compute_missing.py` and its outputs are in `computed/`. `scripts/build_export.py` reads every
source, writes `tables/*.md|tex`, and logs each value with its source file and line in `provenance.csv`.
`export.md` is generated from `scripts/export_template.md`.

This package extends `../paper_prelim_2026-11-27/`, whose `inconsistencies.md` and `claims.md` still apply.
Paths are relative to `/scratch/09865/mmunje/` unless absolute. Source keys:

<!--SOURCEKEYS-->

**Formatting.** ADE/FDE/W1 have 3 decimals (m) and percentages 1 decimal. Each value is rounded once, from the source's
full precision (CSV cells). Mean ± sd is over seeds, using the sample sd (ddof 1), as the sources do. CIs are 95%.

**Studies (bases) used below. Rows from different studies are not strictly comparable.**

| Key | Study | Base | Seeds |
|---|---|---|---|
| S1 | ablation ladder, `stars-ablation/results/stars_ablation_2026-11-18` | decoder trained on ETH/UCY LOSO data only, on a STARS SSL encoder pretrained on STEPS/PTDPES/MADRAS/Grand Central; CVAE KL 0.5 | 1–3 |
| S2 | protocol study, `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18` | STARS-MA trained end to end on the 4 datasets (60 epochs, CVAE KL 0.0799) = A; B = A + LOSO fine-tune (configs selected on val minADE20); A'/B' = SSL-initialised | A, B: 42, 1, 2, 3; others 1–3 / 0–2 |
| S3 | diversity study, `stars-diversity/results/stars_diversity_2026-11-23` | B'-like: SSL encoder, **20-epoch** stage A, fixed LOSO configs, selection on val single-sample ADE; closed loop with per-fold RFT and 4× oversampling | 1–3 |
| S4 | `stars-final/results/stars_final_2026-11-24` | S2's A/B checkpoints (+ RFT), closed loop in the ETH/UCY realism simulator, 549 windows, 5 rollouts per seed | 1–3 |
| STEPS-only | `ethucy_2026-11-16_improved` / benchmark 11-19 | older STEPS-only STARS-MA (`cvae_kl01_finetune` lineage), zero-shot | n = 1 |

---

## Table 1: core ablation (ETH/UCY LOSO)

`tables/table1_core_ablation.{md,tex}`. Each row pairs a variant with its own reference inside one study.

<!--TABLE:table1_core_ablation-->

## Appendix table: further design choices

`tables/table1_appendix.{md,tex}`.

<!--TABLE:table1_appendix-->

---

## Table 2: open loop vs published forecasters (ETH/UCY LOSO, official checkpoints)

`tables/table2_published_open_loop.{md,tex}`. STREAM (ours) is protocol B, which has **4 pretraining seeds (42, 1, 2, 3)**.
STREAM zero-shot is protocol A (4 seeds; no ETH/UCY data at all).

<!--TABLE:table2_published_open_loop-->

### Closed-loop 20 s contact claim ("46–72% for rolled-out forecasters vs 33% for real pedestrians")

`tables/table2b_closed_loop_20s_contacts.{md,tex}`.

<!--TABLE:table2b_closed_loop_20s_contacts-->

---

## Method and dataset facts (prose verification)

### Per-agent node motion features (STREAM encoder)

Source: `stars-final/src/baselines/stars_ma_graph.py`: `node_features` lines 105–114; the module docstring (lines 10–20);
`NODE_FEATURE_NAMES` (line 34); `build_graph` (lines 164–200).
- There are **7 features per observed step** (8 steps at 0.4 s): `[x, y, vx, vy, speed, cos(Δθ), sin(Δθ)]`.
- **Frame:** each agent's own **local frame**, the same for all of its steps. The origin is the agent's **last observed
  position** (`origin = xy[-1]`). The x axis points along its **last observed heading** (`heading = theta[-1]`).
  The features therefore do not depend on the scene frame.
- `x, y`: the observed positions minus the origin, rotated by −heading (`rotate(xy − origin, −heading)`).
- `vx, vy`: the finite difference of the local positions divided by `dt` (m/s; dt = 0.4 s on ETH/UCY and on the 2.5 Hz
  training data). **Step 0 has velocity 0.**
- `speed`: ‖(vx, vy)‖.
- `cos(Δθ), sin(Δθ)`: Δθ = the heading at each step minus the last heading.
- **Heading θ:** the direction of travel (`headings_from_motion(..., backfill=True)`, lines 74–97). Each step takes the
  angle of the last non-zero displacement (|dx| + |dy| > 1e-8). Steps before an agent's first movement take that first
  movement's direction (STARS's original rule uses the scene x axis there). An agent that never moves has θ = 0.
- **Missing steps** are first filled by linear interpolation per agent, held constant at the ends (`fill_observed`,
  lines 45–71). The validity mask is passed separately (`valid_mask`).
- **Nodes** are agents visible at the last observed step and seen at least `MIN_HISTORY_POINTS` = 2 times
  (`stars_data.py:24`; `select_agents`).
- **Edges** (separate from the node features) carry STARS's 8-channel SE(2) features. The graph is kNN-24 within 10 m
  at the last observed step (`knn: 24`, `radius: 10.0` in `ep_pre4_s1/config.json`).
- The A/B runs use the node features: `encoder_recipe.use_node_features: true`.
- The "− node motion features" ablation (S3 `nf_*`) uses the E3nf encoder: edge-only SSL with the same schedule,
  per `stars_diversity` README line 176.

### Goal definition: training vs closed-loop evaluation

**STREAM itself (A, B, A', B', +RFT, all hybrids) reads no goal.**
- `decoder_recipe.goal: false` and `goals: false` in `stars-ethucy-protocol/experiments/stars_ma/runs/ep_pre4_s1/config.json`.
- The default is `"goal": False` (`stars_ma_model.py:63`).
- The hybrid executors read no oracle goal either (`hybrid.py:4–5`).

Only the **goal-conditioned STARS†** row (`cvae_noethucy_goal`; older model, 5 datasets including ATC, seed 42, n = 1)
uses a goal.

**Goal during training** (`stars_ma_batch.py:49–51, 149–175`; `train_stars_ma.py:199–203, 377–380`):
- A node's goal is **the last observed position of that node's track in the whole (continuous) recording**
  (`recording_track_ends`), **not the window end**.
- It is expressed in the scene frame, with columns `x, y, valid, step offset after the last observed step`.
- `goal_features` (`stars_ma_model.py:78–87`) feeds the decoder four values:
  - (dx, dy) = goal minus current position, in the agent's local frame, divided by 10 m (`GOAL_SCALE`);
  - the distance;
  - a valid flag.
- `--goal-beyond-horizon` would mark goals reached within the 12-step horizon as invalid, removing a leak: such a
  goal equals a supervised future position. **It was not set for `cvae_noethucy_goal`:**
  - its `config.json` has `"goal_beyond_horizon": null`;
  - its log shows `"goal_valid": 1.0`.

  That model therefore also trained on goals that lie inside the forecast window.

**Goal in closed-loop evaluation** (`simplenavsim/realism/data.py:1–16, 59–73, 115`):
- `Window.goal` = **the last recorded position of each cohort track in the recording** (`recording.tracks[i][1][-1]`).
- An agent is **scored** at horizon H only if all 8 history steps exist, its track is continuous through t0 + H, and
  **the track continues past t0 + H** (`end_step > t0 + H`). The oracle goal therefore always lies beyond every scored
  position.
- **Who reads it:**
  - SFM† and ORCA† (oracle goal; privileged);
  - the goal-conditioned STARS†.
- **Who does not:**
  - "SFM/ORCA, CV goal" use the non-privileged goal `obs_last + v_last × 12 s` (`hybrid.py:164–168`);
  - CV, STREAM and every hybrid read no goal.

### Soft-ORCA execution filter: exact parameters

Sources: `stars-final/src/simplenavsim/realism/hybrid.py:84–112`; `sim.py:67, 70, 168, 346–353`;
`pedestrians/orca.py:42–53`; `results/stars_final_2026-11-24/calibration/calibration.json` (`orca`, `hybrid.orcas`,
`soft_grid`); `stars_final README.md:119–143`.

| Parameter | Value | Source |
|---|---|---|
| Spec | `{"kind": "orca", "subgoal": 1, "radius": 0.15, "gap": 0.4}` | calibration.json `hybrid.orcas` |
| ORCA agent radius | **0.15 m** (pairwise 0.30 m). The hard filter uses 0.2 m (pairwise 0.4 m), from the calibrated `orca.radius`. | calibration.json; `sim.calibrated` |
| Time horizon | **5.0 s** (calibrated `orca.time_horizon`) | calibration.json `orca` |
| Neighbour distance | **5.0 m** (calibrated; overrides `ORCA_PUBLISHED`'s 10 m) | calibration.json `orca`; `sim.py:168, 352–353` |
| Max neighbours | 10 | `ORCA_PUBLISHED` (`sim.py:168`) |
| Preferred velocity | `subgoal = 1`: STARS's proposed next step / 0.4 s | `hybrid.py:40–43, 99` |
| Max speed | corrected agents: max(1.3 × mean observed speed (≥ 0.5 m/s), ‖preferred velocity‖), i.e. no speed governor below the STARS step's speed. Uncorrected agents execute the STARS step unchanged. | `hybrid.py:94, 101, 106`; `orca.py:48` |
| "Soft" (gap) | the gap is **0.4 m**. At each 0.4 s step, each agent's proposed next position is `pos + pref·0.4 s`. An agent is **ORCA-corrected only if its proposed position comes within 0.4 m of another agent's proposed position** (decided once per step). Every other agent ("free") has its velocity overwritten by its preferred velocity at every substep. ORCA is still solved for all agents, so free agents act as moving neighbours for the corrected ones. | `hybrid.py:101–110` |
| Substeps | **4 × 0.1 s** per 0.4 s step | `sim.py:70` |
| Obstacles | none (`obstacles=False`) | `sim.py:168` |
| Order with CV blend | `blendos` = CV blend (w = 0.75) first, then the soft filter on the blended step | calibration.json `hybrid.blendos` |

**Tuning** (`ethucy_benchmark.py:214–267`; `calibration.json soft_grid`):
- **Recordings:** the ETH/UCY *calibration* recordings only, **crowds_zara03, arxiepiskopi1 and uni_examples**
  (152 windows). These are never a test scene, but they are ETH/UCY data.
- **Base:** STARS A, seed 1, with rollout seeds 0–1.
- **Grid:** r ∈ {0.05, 0.075, 0.1, 0.125, 0.15, 0.2} × gap ∈ {none, 0.4, 0.6, 1.0}.
- **Rule** (fixed before the run):
  1. a combination is admissible if its micro ADE at 8 s is at most 0.01 m above the hard filter's;
  2. among those, the smallest |contact rate < 0.4 m − recorded rate| wins;
  3. combinations within 1 point of that are ranked by the W1 of the NN distance.
- **Chosen r = 0.15, gap = 0.4.** On the calibration recordings: ADE 8 s 1.216; contacts < 0.2 / < 0.4 m 0% / 7.7%, against
  5.1% recorded < 0.4 m; W1 NN 0.213.
- The SFM/ORCA physics constants come from the same 3 recordings (objective: micro ADE at 8 s):
  - SFM: `ped_strength` 1.0, `ped_range` 0.2, `tau` 1.0;
  - ORCA: `time_horizon` 5.0, `neighbor_dist` 5.0, `radius` 0.2.
- These SFM/ORCA values are identical in `stars-hybrid/results/stars_hybrid_2026-11-23/calibration/calibration.json`,
  checked with `diff` (the stars_hybrid file lacks only `orcas`/`blendos`).
- **Docstring caveat:** `hybrid.py:14–15` says the uncorrected agents are "speed-capped as in ORCA". The code (lines
  106 and 110) executes their preferred velocity unchanged. The README (line 123) agrees with the code: "no speed governor".

### Dataset summary: STEPS, PTDPES, MADRAS, Grand Central (pretraining data of A/B)

All four are stored at **2.5 Hz** canonical (`docs/data_pipeline.md:7–8`).
- **STARS-MA training windows** of A (seed 1, `ep_pre4_s1/training.log` line 4): **175,538** in total. Validation:
  19,622 windows over the same 4 datasets.
- These are STARS-MA "unique" scene windows, far fewer than the dense per-target forecast windows of the split manifests.

| | STEPS | PTDPES | MADRAS | Grand Central |
|---|---|---|---|---|
| Setting (repo docs) | one fixed indoor atrium (own recordings; tracker exports) | 39 public squares (scene_id = physical square) | 1 scene (TopView + 3 LargeView products) | 1 scene, Grand Central Station NYC main concourse |
| Source frame rate | ~20 Hz tracker (every 8th frame kept) | 2 Hz published CSVs (linearly resampled within segments to 2.5 Hz) | TopView 30 Hz, LargeView 10 Hz | 25 Hz video, manual annotation, linear interpolation every 10 frames |
| Recording duration (h) | 31.870 converted (`steps_paper_stats.json`); 32.8 h in the raw release (197 recordings, 2,358,311 frames; `docs/steps_release.md`) | 184.889 | 0.439 | 1.333 |
| Raw trajectories (distinct track ids) | 25,997 (16,844 usable ≥ 20 samples) | 344,056 (203,230 usable) | 7,010 (5,003 usable) | 17,862 (13,867 usable). OpenTraj lists 12,684 peds; our converter splits tracks at gaps > 20 frames. |
| Total trajectory duration (h) | n/a in summary | 2909.115 | 30.089 | 95.105 |
| Split strategy | grouped by scene_sequence (seed 42) | grouped by scene_sequence | grouped by scene_sequence | **temporal 40 / 10 / 50 %** (`src/datasets_preprocessing/grand_central/splits.json`) |
| Scene sequences train / val / test | 157 / 20 / 20 | 264 / 59 / 59 | 10 / 1 / 1 | 1 recording, split in time |
| Tracks train / val / test | 20,517 / 2,770 / 2,710 | 250,295 / 47,023 / 46,738 | 6,060 / 673 / 277 | 17,862 (grouped manifest: all train) |
| Dense forecast windows train / val / test (manifest) | 2,830,340 / 399,613 / 298,117 | 11,005,582 / 1,820,777 / 1,862,312 | 150,908 / 4,342 / 3,292 | 195,598 / 71,259 / 304,768 (temporal) |
| STARS-MA train windows used by A | 76,675 | 90,972 | 3,110 | 4,781 |
| Citation / URL in repo | none (own dataset; `docs/steps_release.md`) | https://www.nature.com/articles/s41597-026-06686-6 (`PTDPES/source.json` `article`) | https://doi.org/10.5281/zenodo.13830435 (`madras/README.md`) | archive https://www.dropbox.com/s/7y90xsxq0l0yv8d/cvpr2015_pedestrianWalkingPathDataset.rar (`grand_central/source.json`); paper Yi, Li & Wang, CVPR 2015 (BibTeX from OpenTraj, in `refs.bib`) |

Sources:
- the split manifests `datasets/{steps,PTDPES,madras}/split_manifests/grouped-seed42.md`;
- `datasets/grand_central/split_manifests/{grouped,temporal}-seed42.json|md`;
- `paper/stats/{steps,ptdpes,madras,grand_central}_paper_stats.json` (hours, raw/usable trajectories);
- `paper/stats/opentraj_dataset_summary.csv` (total trajectory duration; STEPS not in it);
- `src/datasets_preprocessing/*/README.md` and `source.json`.

**Not verified:**
- the "prior work" behind Grand Central's 40/10/50 split: `splits.json` says "the citation for 'prior work' is still to be supplied";
- the PTDPES and MADRAS paper BibTeX: only the URL/DOI is in the repo, so no BibTeX was added;
- any STEPS publication.

### BibTeX

`refs.bib` holds these entries, each copied verbatim from the official repo README (local checkout, source line range in
a comment above each entry):
- MoFlow (CVPR 2025): `references/moflow/README.md:259–266`;
- SocialVAE: README lines 14–22, with the leading 4-space indentation removed;
- AgentFormer: README lines 88–93;
- Social-GAN: README lines 26–32;
- Grand Central: `opentraj/datasets/GC/ReadMe.md:56–62`.

**Trajectron++:** the repo README (@1031c7b) has no BibTeX. The entry was fetched from https://arxiv.org/bibtex/2001.03093.
It is an arXiv `@misc` entry, and no conference-version entry was verified.

---

## Not available / caveats

1. **The ladder (S1) had no paired CIs.** They are [computed] here from the saved ladder predictions with
   `protocol.paired`. Under the claim rule (pooled CI excludes 0 and the seeds agree):
   - L5 − L4 −0.050 [−0.056, −0.042]: significant in each seed;
   - L4 − L3 significant;
   - L0 − CV +0.046 [+0.026, +0.066]: significant, so original STARS is worse than CV;
   - L1 − L0, L5 − L5 scratch and L6 − L5: n.s.

   The prelim package's "seed-std" verdicts for these rungs are now superseded by paired CIs.
2. **S4 (stars_final) has per-seed CIs only, no pooled CI.** Its Δ is the mean of the three per-seed differences.
   The "95% CI of Δ" column therefore points to the per-seed CIs.
3. **Row 4 (pretraining vs scratch):** the seeds are not matched (B 1–3 vs scratch 0–2), so the CI pools seeds and no
   per-seed check is possible.
4. **Row 6b (CVAE vs deterministic, closed loop):** only KL 0.03 + RFT was run in closed loop, and KL 0.08 was not.
   - The closed-loop rows use 4× least-colliding oversampling.
   - Per-seed differences are recomputed from the 3-decimal per-seed values.
   - There is no closed-loop contact < 0.4 m with groups excluded for the S3 families; only "agents in collision"
     (≤ 0.4 m, groups included) and contact < 0.2 m exist in `family.csv`.
5. **Mean-speed drift (row 7)** has no CI in any source.
6. **The open-loop effect of RFT** exists only for seed 1 (`ethucy_protocol` README lines 57–58). It is not in Table 1.
7. **No MoE closed loop. No CV-blend open loop** (the blend is an executor only).
8. **Diffusion:** older STEPS-only base, n = 1.
   - Open-loop paired CI vs its CVAE base: [computed].
   - Closed loop: the source has paired CIs only vs CV, so only absolute CIs are given.
9. **Table 2 contacts:** the per-(agent, sample) definition at 4.8 s, groups excluded, with GT [computed]. They differ from:
   - Table 1's closed-loop contacts (per agent at 8 s, simulated);
   - Table 2b's ≤ 0.4 m "agents in collision" (groups included).

   Do not compare across tables. Collision radius semantics: Table 2 uses strict < 0.2 / 0.4 m centre distance;
   Table 2b uses ≤ 0.4 m.
10. **Table 2 baselines** are one official checkpoint per fold, so they have no seed sd. MoFlow's released checkpoints
    reproduce slightly worse than its paper on univ / zara1 (benchmark report).
11. **The 20 s contact claim** comes from a separate harness:
    - 2 rollout seeds, n = 1, no CIs;
    - receding horizon at 1.6 s;
    - groups not excluded;
    - older STARS rows.

    The range 46.2–71.7% covers the 5 published baselines only.
12. **The executor/physics parameters** were tuned on ETH/UCY calibration recordings, which are not test scenes. The
    "zero-shot" A + executor rows therefore used 152 ETH/UCY calibration windows for tuning.
13. **KDE NLL jitter differs:** 1e-8 in S2 and 1e-6 in S3/S1. NLL is used only within a study.
14. **Not compiled:** no LaTeX is installed. The tables need `\usepackage{booktabs}`. The long Table 1 / appendix `.tex`
    files truncate the row labels; the `.md` files are the complete versions.
15. **Concurrent runs:** `results/paper_runs_2026-11-27/`, by another agent, was not read or touched. Any new runs
    there may supersede gaps 4–7.
