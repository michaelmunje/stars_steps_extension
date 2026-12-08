# D4 — Pretraining data-scaling curve for STREAM † (2026-12-07/08)

Question: is held-out accuracy driven by the amount of human trajectory data? The architecture and recipe stay fixed;
only the training windows change. **All runs are complete: 8 subsets x 3 seeds, plus the existing 100 % runs.** The
results below are final, not interim.

Branch `data-scaling`, worktree `/scratch/09865/mmunje/stars-scaling`. Code: `scripts/data_scaling/{subsets,analyze}.py`,
`runs/data_scaling/*.sh`, and the trainer flags `--train-subset` / `--train-repeat` in `src/baselines/train_stars_ma.py`.

## Answer

1. **On held-out ETH/UCY, accuracy improves steadily with data up to about 100 h and then levels off.** Seed-pooled
   closed-loop ADE at 8 s:
   0.959 (2.9 h) → 0.786 (10.7 h) → 0.758 (22 h) → 0.737 (32 h) → 0.725 (54 h) → 0.712 (96 h) → 0.709 (109 h)
   → 0.708 (218.6 h).
   - At 1 %, 5 %, 10 % and 14.7 % of the data, ADE is worse than at 100 % in all 3 seeds and at all three horizons (claim).
   - At 25 %, ADE is worse than at 100 % in 2 of 3 seeds, so this is not a claim.
   - At 43.6 % and 50 %, the ADE difference from 100 % is not detectable at any horizon in any seed.
   - Open-loop zero-shot ADE_ML on the 5 ETH/UCY LOSO test folds follows the same shape: 0.481 → 0.415 → 0.397 →
     0.387 → 0.373 → 0.367 → 0.367 → 0.364. Every subset up to 25 % is worse than 100 % in all seeds; 44 % and 50 % are
     not distinguishable from 100 %.
2. **The amount of data changes accuracy more than any architecture choice we tested.** Going from 2.9 h to
   218.6 h reduces ADE at 8 s by 0.25 m (26 %). The architecture ablations at 100 % data shift it by 0.04 m (no SSL
   initialisation, 0.746) and 0.15 m (goal-free, 0.861). With only 10.7 h (5 %), STREAM † already has a lower ADE than
   constant velocity (0.907), calibrated ORCA (0.896) and in-domain SocialVAE (1.134).
   - Caveat: STREAM † trained only on ETH/UCY (0.928) is a weaker in-domain reference than the 5 % run, but its gap
     to the 5 % run is described from CIs only, not tested as a paired claim.
3. **The data is past the point where more of it helps.** Halving the 218.6 h to 109 h (or 96 h) costs no measurable
   ETH/UCY or STEPS accuracy. More data of the same kind is unlikely to help this model further. The remaining error
   probably has to come from data diversity or from the model.
4. **Diversity matters at matched amount (claim).** STEPS-only (31.9 h, 76,675 windows) is compared with the 4-dataset
   mix in two ways:
   - **Against the mix at the same hours (h15, 32.1 h):** STEPS-only has a higher held-out ETH/UCY ADE in all 3 seeds
     at 4.8, 8 and 12 s (+0.014 to +0.109 m).
   - **Against the mix at the same window count (w44, 76,605 windows):** STEPS-only again has a higher ADE in all
     3 seeds at every horizon (+0.026 to +0.172 m). Open-loop ADE_ML shows the same in all 3 seeds.
   - **On the STEPS test set (its own domain):** STEPS-only matches w44 and 100 % (no difference). Against h15 it is
     better only at 4.8 s.
   - **Trade-off:** STEPS-only has fewer close passes on ETH/UCY. Contact < 0.4 m is lower than h15 in all seeds at
     every horizon, and lower than w44 at 12 s. So the narrow data gives a more conservative crowd, but one that
     tracks real ETH/UCY motion less well.
5. **Close passes also fall with more data, but only on ETH/UCY.** Contact < 0.4 m at 8 s goes from 29 % (1 %) to
   20 % (100 %); the recorded ground truth is 15.6 %. At 8 s, every subset up to 25 % has more contacts than
   100 % in all seeds (claim). On STEPS all subsets stay at or below 1.2 %.

Taken together, this supports the paper claim, with a qualification. Abundant, diverse human data is what takes
STREAM † from worse than constant velocity (2.9 h) to the best closed-loop model on held-out scenes. Beyond about
100 h, however, extra data of the same kind no longer helps.

![ETH/UCY scaling](scaling_ethucy.png)
![STEPS scaling](scaling_steps.png)

How to read the figures: the band is the 95 % block-bootstrap CI of the seed-pooled row (window sampling). Light dots
are single seeds, each placed at its own realised hours. The orange square is STEPS-only. Dashed and dotted lines are
references from `results/goal_conditioned_2026-12-03` (same windows and trajectories).

## Subsets (`subsets/*.json`, `subsets/summary.csv`)

- **Stratified by dataset.** Each of the 4 pretraining datasets is subsampled by the same fraction of its training
  windows. The fraction applies to the windows the trainer actually uses: 175,538 unique windows from STEPS,
  PTDPES, MADRAS and Grand Central.
- **Recording-level sampling units:**
  - whole recordings for STEPS (152 train recordings) and PTDPES (222);
  - contiguous 20 s (50-step) time chunks for MADRAS (10 recordings) and Grand Central (one recording, temporal
    split).
- **Nested.** For model seed k, each dataset's units are put in one random order (seed 1000 + k). Fraction f keeps
  the prefix whose window count is closest to f x total, with at least one unit. Smaller subsets are therefore
  contained in larger ones; this is asserted in `subsets.py`. The subset differs between seeds, so the seed spread
  includes data-sampling variance. The 100 % runs `ep_rft_tsg_s{1,2,3}` are reused.
- **Hours.** For each dataset, its hours (PTDPES 184.9, STEPS train 31.9, Grand Central 1.33, MADRAS 0.44) are
  multiplied by the kept fraction of its windows, then summed. This counts the windows the model sees; PTDPES windows
  are an index-capped sample of its 184.9 h.
- **Extra fractions.** Two fractions were added for the diversity comparison:
  - `h15` = 31.9 / 218.6 (same hours as STEPS-only);
  - `w44` = 76,675 / 175,538 (same window count as STEPS-only).

  In agent-samples (nodes), STEPS-only falls between h15 and w44.

| tag | target fraction | realised windows (mean of 3 seeds) | hours (mean) | passes / epoch | units: STEPS / PTDPES / MADRAS chunks / GC chunks |
|---|---|---|---|---|---|
| p01 | 1 % | 2,191 (1.2 %) | 2.9 | 20 (cap) | 3 / 1.7 / 1 / 1 |
| p05 | 5 % | 8,756 | 10.7 | 20 | 9 / 9.3 / 3.3 / 5 |
| p10 | 10 % | 17,489 | 22.1 | 10 | 16 / 18 / 7 / 10 |
| h15 | 14.6 % | 25,750 | 32.1 | 7 | 23.7 / 29 / 10 / 14 |
| p25 | 25 % | 43,561 | 54.3 | 4 | 40 / 56.7 / 17.7 / 24 |
| w44 | 43.7 % | 76,605 | 95.6 | 2 | 67.7 / 94 / 30.3 / 42 |
| p50 | 50 % | 87,516 | 109.1 | 2 | 77 / 109.7 / 35 / 48 |
| steps_only | STEPS only | 76,675 | 31.9 | 4 | 152 / 0 / 0 / 0 |
| 100 % (`ep_rft_tsg`) | – | 175,538 | 218.6 | 1 | all |

## Recipe (identical to `ep_rft_tsg_s{k}` except for the data)

Every stage uses the subset, including the SSL encoder. The 100 % model's SSL encoder (`E3_s{k}_long`) has seen all
the data, so reusing it would leak data into the small-subset runs.

1. **SSL encoder** (`runs/data_scaling/ssl.sh`). Same as `E3_s{k}_long`: `--phase ssl`, 24-NN / 10 m, max 4,096 nodes,
   15 epochs with beta warm-up 3, then 25 epochs from the best checkpoint, ssl-val-beta 0.9.
2. **Stage A** (`pretrain.sh`). Same as `runs/paper_runs/pretrain_goal.sh`: SSL encoder fine-tuned, CVAE latent 64 /
   decoder 512, KL 0.0799, dropout 0.0905 / 0.0633, LR 3e-4 cosine, 60 epochs, `--goal`, macro selection every
   3 epochs.
3. **RFT** (`rft.sh`). Same as `runs/paper_runs/rft.sh`: 12 epochs x 300 batches, LR 5e-5, 12-step rollouts with a
   4 → 12 curriculum, progress weight 1, closed-loop val selection, RFT seed 42.

How training length and selection are kept comparable:

- **Optimizer steps matched, with a cap.** One "epoch" is K independently shuffled passes over the subset
  (`--train-repeat`), so every epoch-based schedule (warm-up, KL / beta warm-up, cosine, eval cadence) keeps its
  meaning. K = round(175,538 / subset windows), capped at 20.
  - Logged stage-A steps per epoch, against 1,358 at 100 %:
    - p01: 220–280, about 19 % of the 100 % run's steps, because of the cap;
    - p05: 1,020–1,506;
    - all other subsets: 1,130–1,520.
  - STEPS-only uses K = 4. STEPS windows hold about 19 agents against about 31 in the mix, so K = 2 gave only 718
    steps per epoch; K = 4 gives 1,437. The first K = 2 attempt (seed 1 SSL) was discarded
    (`*.k2_discarded`, `queue/old_k2_*`).
  - RFT always has exactly 300 batches x 12 epochs.
- **Early stopping on the same validation set.** Every stage selects on the full 4-dataset val split, the same one the
  100 % runs used; validation is never subsampled. The selected epochs show it works: small subsets peak early
  (stage A best epoch 6–9 for p01–h15, against 42–54 at 100 %), so the step cap at 1 % does not limit them.

## Evaluation

- **Closed loop** (`simplenavsim/scripts/paper_bench.py`, rows `stream_goal_ds_<tag>_s<k>`):
  - no soft ORCA filter; paired with `stream_goal_nofilter` (= `ep_rft_tsg_s{k}`, the 100 % row);
  - 5 rollout seeds; single-sample ADE = expectation over rollouts;
  - two window sets: 549 held-out ETH/UCY windows and 600 STEPS-test windows;
  - 95 % stratified block bootstrap; per-seed paired CIs; claim = the CI excludes 0 with the same sign in all
    3 seeds.
- **Open loop.** Zero-shot K = 20 + mode predictions on the 5 ETH/UCY LOSO test folds (`ep_zs_ds_<tag>_s<k>`), scored
  by `goal_conditioned.py openloop` on the leak-free "goal beyond horizon" subset.
- **Reproduce.** `python scripts/data_scaling/analyze.py all` reuses the reference trajectories and metrics from
  `results/goal_conditioned_2026-12-03`.

Files:
- `tables.md` — all tables with CIs, plus the per-seed paired differences with claim flags (ADE and contact < 0.4 m);
- `scaling_per_seed.csv`;
- `{ethucy,steps}/metrics/{stats,paired,scaling_paired}.csv`;
- `openloop.md`, `openloop/*.csv`.

### ETH/UCY closed loop (held out), seed-pooled

| Training data | hours | ADE 4.8 s | ADE 8 s | ADE 12 s | contact < 0.4 m @ 8 s (%) |
|---|---|---|---|---|---|
| 100 % (STREAM †) | 218.6 | 0.414 [0.385, 0.445] | 0.708 [0.646, 0.776] | 1.031 [0.927, 1.156] | 20.2 [15.5, 25.5] |
| 50 % | 109.1 | 0.413 [0.383, 0.444] | 0.709 [0.648, 0.779] | 1.038 [0.933, 1.164] | 21.2 [16.3, 26.6] |
| 43.6 % (w44) | 95.6 | 0.415 [0.387, 0.446] | 0.712 [0.651, 0.780] | 1.039 [0.938, 1.163] | 22.4 [17.5, 27.9] |
| 24.8 % | 54.3 | 0.423 [0.394, 0.456] | 0.725 [0.664, 0.794] | 1.068 [0.963, 1.197] | 24.8 [19.8, 30.4] |
| 14.7 % (h15) | 32.1 | 0.430 [0.399, 0.463] | 0.737 [0.674, 0.808] | 1.086 [0.980, 1.217] | 26.7 [21.4, 32.5] |
| 10 % | 22.1 | 0.441 [0.410, 0.475] | 0.758 [0.693, 0.833] | 1.123 [1.011, 1.260] | 27.8 [22.3, 33.3] |
| 5 % | 10.7 | 0.468 [0.437, 0.502] | 0.786 [0.722, 0.858] | 1.155 [1.041, 1.287] | 27.4 [21.8, 33.2] |
| 1.2 % | 2.9 | 0.573 [0.537, 0.609] | 0.959 [0.888, 1.041] | 1.428 [1.299, 1.578] | 29.1 [23.3, 34.9] |
| STEPS only | 31.9 | 0.448 [0.417, 0.480] | 0.781 [0.717, 0.853] | 1.157 [1.049, 1.290] | 20.0 [15.9, 24.6] |
| *ref.* SocialVAE (in-domain LOSO) | – | 0.639 | 1.134 | 1.687 | 31.7 |
| *ref.* Constant velocity | – | 0.497 | 0.907 | 1.428 | 29.3 |
| *ref.* STREAM † ETH/UCY only (in-domain) | – | 0.514 | 0.928 | 1.430 | 34.6 |
| *ref.* STREAM † without SSL (100 %) | 218.6 | 0.439 | 0.746 | 1.090 | 21.6 |
| *ref.* STREAM goal-free (100 %) | 218.6 | 0.486 | 0.861 | 1.305 | 16.5 |
| *ref.* ORCA † | – | 0.559 | 0.896 | 1.235 | 1.2 |

### STEPS test closed loop (in-domain for every subset: unseen recordings of a dataset every subset trains on)

| Training data | ADE 4.8 s | ADE 8 s | ADE 12 s |
|---|---|---|---|
| 100 % | 0.097 [0.090, 0.104] | 0.123 [0.113, 0.134] | 0.143 [0.130, 0.158] |
| 50 % / 43.6 % / 24.8 % | 0.097 / 0.097 / 0.098 | 0.124 / 0.124 / 0.125 | 0.144 / 0.145 / 0.146 |
| 14.7 % / 10 % / 5 % | 0.100 / 0.101 / 0.104 | 0.128 / 0.129 / 0.133 | 0.150 / 0.151 / 0.156 |
| 1.2 % | 0.120 [0.111, 0.129] | 0.155 [0.143, 0.169] | 0.190 [0.172, 0.208] |
| STEPS only | 0.097 [0.090, 0.104] | 0.124 [0.114, 0.135] | 0.147 [0.133, 0.161] |
| *ref.* SocialVAE (STEPS-trained) / CV | 0.206 / 0.253 | 0.339 / 0.385 | 0.536 / 0.540 |

On STEPS, subsets up to 14.7 % are worse than 100 % in all seeds at every horizon (claim), but the effect is small:
the largest seed-pooled gap is 0.047 m (1 %, 12 s). The 25 %, 44 % and 50 % subsets are not distinguishable from 100 %.

### Per-seed paired claims (ADE, a − b; full tables in `tables.md`)

| Contrast | ETH/UCY 4.8 / 8 / 12 s | STEPS 4.8 / 8 / 12 s | Open-loop ADE_ML (ETH/UCY LOSO) |
|---|---|---|---|
| 1 % − 100 % | + / + / + | + / + / + | + (all seeds) |
| 5 % − 100 % | + / + / + | + / + / + | + |
| 10 % − 100 % | + / + / + | + / + / + | + |
| 14.7 % − 100 % | + / + / + | + / + / + | + |
| 25 % − 100 % | – (2 of 3 seeds +) | – | + |
| 43.6 % − 100 % | – | – | – |
| 50 % − 100 % | – | – | – (1 of 3 seeds +) |
| 1 % − 5 % | + / + / + | + / + / + | |
| STEPS only − all-4 at same hours (h15) | + / + / + | − / – / – | |
| STEPS only − all-4 at same windows (w44) | + / + / + | – | + |

`+` / `−` = the claim rule holds with that sign; `–` = no claim. Adjacent steps above 5 % (5→10, 10→14.7, 14.7→25,
25→44, 44→50 %) are not claims on their own: each step is small. The trend shows across the whole curve, not between
neighbouring points.

## Caveats

- One architecture and one capacity (7.4 M parameters); the curve could flatten later for a larger model.
- The fraction is stratified, so dataset proportions stay fixed. Diversity is varied only through the STEPS-only
  variant.
- At 1 %, optimizer steps are capped at about 20 % of the 100 % run; early stopping picked epoch 6–9 of 60, so the
  cap is not what limits it.
- ETH/UCY bootstrap bands mostly reflect window sampling. The claims rest on paired per-seed CIs, which are much
  tighter.
- **Run-history notes.** Jobs were split into 2 h Slurm chunks and resumed from `latest.pt` after each requeue.
  `ds_steps_only_rft_s2.killed_*` is an unstarted run directory that was moved aside on requeue. The
  `*.k2_discarded` directories are the STEPS-only K = 2 attempt described above.
