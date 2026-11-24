# Hybrid crowd models: learned STARS plans, physics / CV executes

Branch: `stars-hybrid`, created from `ethucy-protocol`. Dates: 2026-11-23/24.
- Code:
  - `src/simplenavsim/realism/hybrid.py`: the executors.
  - `src/simplenavsim/realism/sim.py`: an `executor` hook in the closed-loop STARS rollout.
  - `simplenavsim/scripts/ethucy_benchmark.py`: the hybrid rows, the CV-goal baselines and the `calibrate_hybrid` stage.
  - `src/forecast_bench/hybrid.py`: open-loop hybrids and their scoring.
  - `simplenavsim/scripts/hybrid_summary.py`: the tables, diversity and figure.
- Full tables: [`tables.md`](tables.md). Scripts as run: `scripts/`.

**Question.**
- Can a learned forecaster (STARS) and a physics or rule-based crowd model be combined so that the result keeps STARS' accuracy and adds physical plausibility (few contacts, realistic kinematics)?
- Can this be done **without the oracle goal** that SFM† and ORCA† use?

## Hybrids tested

Every 0.4 s STARS re-forecasts 12 steps (4.8 s) from the simulated history. An *executor* turns that plan into the executed 0.4 s step, and the executed position is fed back into STARS' history (closed loop). No hybrid reads the oracle goal.

| Row | Idea | Executed step |
|---|---|---|
| **intent + SFM** | Learned intent, physics execution. Related: Neural Social Physics (Yue et al., ECCV 2022); goal-estimating forecasters (PECNet, Y-Net) driving a classical controller. | Desired velocity = the plan's mean velocity to its 3rd step (1.2 s ahead). The calibrated Helbing social force relaxes toward it (tau 0.4 s) and adds pedestrian repulsion. 0.1 s substeps. |
| **intent + ORCA** | Same, with velocity obstacles. | Same preferred velocity, made collision-free by ORCA (RVO2 port, calibrated). |
| **SFM filter / ORCA filter** | Local collision-avoidance filter on the learned motion. | As above, with subgoal = 1: STARS' next step, minimally corrected. |
| **CV blend** | Blending a physics prior with the learned step (a fixed-weight residual). | 0.75 × STARS step + 0.25 × the constant-velocity step (last observed velocity). |
| **(mode intent)** | Diversity hybrid. Intents are sampled from the CVAE (default) or fixed to the prior mean. | As intent + SFM / ORCA. |

Non-privileged physics baselines:
- **SFM, CV goal** and **ORCA, CV goal**: the calibrated SFM / ORCA walking to the constant-velocity position at 12 s instead of the oracle track end.
- † marks rows that read the oracle goal.

**Hybrid parameters** (`calibration_hybrid.json`, `calibrate_hybrid` stage):
- Tuned only on the calibration recordings: crowds_zara03, arxiepiskopi1, uni_examples. These are 152 windows, never a test scene.
- Base: STARS A seed 1, no oversampling. Objective: micro ADE at 8 s, mean of 2 rollout seeds.
- SFM / ORCA physics parameters are the existing calibrated ones from the realism benchmark (same recordings).

Grid (ADE at 8 s on the calibration recordings):

| executor | subgoal 1 | 3 | 6 | 12 |
|---|---|---|---|---|
| SFM, tau 0.4 | **1.298** (filter) | **1.266** | 1.304 | 1.443 |
| SFM, tau 1.0 (calibrated) | 1.345 | 1.315 | 1.300 | 1.335 |
| ORCA | **1.231** (filter) | **1.219** | 1.331 | 1.448 |

| blend | w = 0.25 | 0.5 | 0.75 |
|---|---|---|---|
| no gate | 1.134 | 1.128 | **1.128** |
| gate (CV only for near-straight observed paths) | 1.151 | 1.148 | 1.153 |

Bases:
- **STARS A**: zero-shot, pretraining seeds 1, 2, 3.
- **B**: leave-one-scene-out (LOSO); each window uses the per-fold checkpoint that never saw its scene. Seeds 1, 2, 3.
- **A+RFT** and **B+RFT**: closed-loop fine-tuned; exist for **seed 1 only**.

Hybrids use the base *without* 4x oversampling. The published oversampled rows ("4x", least-colliding of 4 rollouts) are shown for reference.

**What was not done.** A learned residual-on-physics model (a trained head predicting a correction to CV / SFM) needs training. I prioritised the five training-free hybrids; CV blend is the fixed-weight special case.

## Closed loop (ETH/UCY realism simulator)

Protocol, unchanged from `results/ethucy_protocol_2026-11-18`:
- 549 windows over the 5 scenes; joint simulation of every cohort for up to 12 s.
- 5 rollout seeds; micro averages over agents.
- 95% block-bootstrap CIs (20 s blocks, 2000 reps).
- Contacts: share of scored agents within 0.2 / 0.4 m of another scored agent at some step, excluding pairs that were a walking group in the observation.
- Realism: Wasserstein-1 distance (W1) to the recorded distributions at 8 s.
- Diversity: mean pairwise distance between an agent's positions in the 5 rollouts, at 8 s.
- Run dirs: `closed_loop/ep{1,2,3}` (one per pretraining seed; physics baselines are identical in all three).

### Main table: mean ± sd over pretraining seeds 1-3

| Method | ADE 4.8 s | ADE 8 s | ADE 12 s | contact <0.2 m (%) | contact <0.4 m (%) | W1 speed | W1 accel | W1 turn (°/s) | W1 NN dist | diversity 8 s (m) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Real (recorded) | | | | 1.2 | 15.6 | | | | | |
| Constant velocity | 0.497 | 0.907 | 1.428 | 14.6 | 29.3 | 0.017 | 0.171 | 13.2 | 0.146 | 0 |
| SFM † | 0.574 | 0.968 | 1.354 | 1.1 | 14.8 | 0.051 | 0.080 | 2.6 | 0.238 | 0 |
| ORCA † | 0.559 | 0.896 | **1.235** | 0.0 | 1.0 | 0.033 | 0.118 | 9.3 | 0.062 | 0 |
| SFM, CV goal | 0.614 | 1.056 | 1.549 | 1.2 | 14.7 | 0.027 | 0.098 | 4.3 | 0.287 | 0 |
| ORCA, CV goal | 0.567 | 0.993 | 1.484 | 0.0 | 0.5 | 0.013 | 0.147 | 11.2 | 0.144 | 0 |
| STARS A, 4x oversampling | 0.557±0.005 | 1.000±0.019 | 1.492±0.018 | 5.1±1.4 | 14.3±2.5 | 0.092 | 0.088 | 4.9 | 0.059 | 1.29±0.16 |
| STARS A (no oversampling) | 0.553±0.006 | 0.988±0.019 | 1.479±0.022 | 7.1±1.7 | 18.4±2.8 | 0.090 | 0.101 | 5.0 | 0.060 | 1.27±0.15 |
| STARS A, mode | 0.499±0.003 | 0.889±0.008 | 1.346±0.033 | 7.0±2.7 | 18.8±3.1 | 0.070 | 0.102 | 5.8 | 0.044 | 0 |
| A + intent + SFM | 0.614±0.006 | 1.090±0.007 | 1.586±0.013 | 0.7±0.2 | 9.0±0.9 | 0.091 | 0.100 | 4.4 | 0.228 | 1.38±0.03 |
| A + intent + SFM (mode intent) | 0.553±0.004 | 0.983±0.007 | 1.466±0.022 | 0.8±0.3 | 9.5±1.1 | 0.076 | 0.126 | 7.5 | 0.206 | 0 |
| A + intent + ORCA | 0.600±0.001 | 1.033±0.003 | 1.475±0.019 | 0.0 | 0.3±0.1 | 0.096 | **0.081** | 4.7 | 0.068 | **1.48±0.01** |
| A + intent + ORCA (mode intent) | 0.509±0.002 | 0.903±0.008 | 1.364±0.040 | 0.0 | 0.3±0.2 | 0.065 | 0.137 | 8.9 | **0.042** | 0 |
| A + SFM filter | 0.600±0.003 | 1.073±0.004 | 1.581±0.022 | 0.6±0.1 | 9.1±0.7 | 0.087 | 0.110 | 5.1 | 0.269 | 0.96±0.08 |
| A + ORCA filter | 0.556±0.004 | 0.980±0.012 | 1.451±0.003 | 0.0 | 0.2±0.1 | 0.083 | 0.097 | 5.9 | 0.093 | 1.06±0.07 |
| A + CV blend | **0.490±0.002** | **0.883±0.007** | 1.372±0.021 | 12.3±1.2 | 25.7±1.3 | 0.029 | 0.117 | 8.1 | 0.085 | 0.38±0.02 |
| STARS B (no oversampling) | 0.685±0.048 | 1.452±0.132 | 2.550±0.270 | 14.6±0.8 | 32.6±0.5 | 0.201 | 0.121 | 8.9 | 0.149 | 2.36±0.57 |
| B + intent + SFM | 0.706±0.012 | 1.329±0.024 | 2.026±0.020 | 0.6±0.2 | 10.5±1.8 | 0.088 | 0.102 | 4.6 | 0.289 | 2.29±0.05 |
| B + intent + ORCA | 0.706±0.018 | 1.245±0.029 | 1.798±0.028 | 0.0 | 0.4 | 0.063 | 0.071 | 4.4 | 0.080 | 2.41±0.07 |
| B + SFM filter | 0.679±0.011 | 1.291±0.018 | 2.017±0.013 | 0.8±0.3 | 11.8±2.2 | 0.105 | 0.117 | 6.7 | 0.418 | 1.04±0.04 |
| B + ORCA filter | 0.629±0.024 | 1.182±0.041 | 1.869±0.065 | 0.0 | 0.4 | 0.103 | 0.126 | 8.7 | 0.145 | 1.35±0.17 |
| B + CV blend | 0.514±0.007 | 0.946±0.007 | 1.489±0.006 | 14.3±0.7 | 29.5±0.6 | 0.049 | 0.149 | 11.1 | 0.122 | 0.32±0.05 |

Notes on the table:
- **Bold** marks the best non-privileged value per column, plus ORCA†'s 12 s ADE.
- W1 values are means over seeds; per-seed values are in `closed_loop_summary.csv`.
- 0.0% contacts means 0 contacts in every seed.

RFT rows exist for seed 1 only. ADE at 4.8 / 8 / 12 s; contacts are at 8 s.

| Method | ADE 4.8 s | ADE 8 s | ADE 12 s | contact <0.2 m (%) | contact <0.4 m (%) | diversity (m) |
|---|---|---|---|---:|---:|---:|
| STARS A+RFT (no oversampling) | 0.492 | 0.876 | 1.336 | 6.6 | 17.1 | 0.16 |
| A+RFT + ORCA filter | 0.507 | 0.895 | 1.359 | 0.0 | 0.2 | 0.19 |
| A+RFT + CV blend | 0.476 | 0.861 | 1.346 | 10.0 | 22.7 | 0.08 |
| STARS B+RFT (no oversampling) | 0.490 | 0.955 | 1.594 | 9.3 | 22.9 | 0.57 |
| B+RFT + ORCA filter | 0.521 | 0.975 | 1.582 | 0.0 | 0.5 | 0.51 |
| B+RFT + CV blend | **0.471** | 0.879 | 1.404 | 12.1 | 26.3 | 0.13 |

All RFT-based hybrids, with CIs, are in `tables.md`.

![closed-loop ADE vs contacts](figures/ade_vs_contacts.png)

*Closed-loop ADE at 8 s vs the share of agents with a non-group contact within 8 s (left < 0.2 m, right < 0.4 m), pretraining seed 1, 95% CI of the ADE. Dashed line: recorded rate.*

### Paired differences

Paired differences are hybrid minus reference, per pretraining seed. A claim requires the CI to exclude 0 in **all three** seeds. Values are the mean of the three per-seed differences; per-seed CIs are in `tables.md`. "n.s." means no significant difference.

Columns: ADE at 4.8 / 8 / 12 s (m), then contacts at 8 s (percentage points).

| Hybrid | vs | ADE 4.8 s | ADE 8 s | ADE 12 s | contact <0.2 m | contact <0.4 m |
|---|---|---|---|---|---|---|
| A + ORCA filter | STARS A | n.s. (+0.003) | n.s. (−0.009) | n.s. (−0.028) | **−7.1** | **−18.2** |
| A + intent + ORCA (mode) | STARS A, mode | n.s. (+0.011) | n.s. (+0.014) | n.s. (+0.018) | **−7.0** | **−18.5** |
| A + intent + ORCA (mode) | Constant velocity | n.s. | n.s. | n.s. (−0.063) | **−14.6** | **−29.0** |
| A + intent + ORCA (mode) | ORCA, CV goal | **−0.058** | **−0.090** | **−0.120** | n.s. | n.s. |
| A + intent + ORCA (mode) | ORCA † | **−0.050** | n.s. | +0.129 | n.s. | n.s. |
| A + intent + ORCA | STARS A | +0.047 | +0.044 | n.s. | **−7.1** | **−18.2** |
| A + intent + SFM | STARS A | +0.061 | +0.101 | +0.108 | **−6.5** | **−9.4** |
| A + SFM filter | STARS A | +0.047 | +0.085 | +0.102 | **−6.6** | **−9.4** |
| A + intent + SFM | SFM, CV goal | n.s. | +0.034 | n.s. | n.s. | **−5.6** |
| A + CV blend | STARS A | **−0.062** | **−0.105** | **−0.106** | +5.2 | +7.3 |
| A + CV blend | STARS A, mode | n.s. | n.s. | n.s. | +5.3 | +6.9 |
| A + CV blend | Constant velocity | n.s. (−0.006) | **−0.024** | **−0.055** | n.s. (−2.3) | **−3.6** |
| B + ORCA filter | STARS B | **−0.056** | **−0.270** | **−0.681** | **−14.6** | **−32.1** |
| B + intent + ORCA | STARS B | n.s. | **−0.207** | **−0.753** | **−14.6** | **−32.2** |
| B + intent + SFM | STARS B | n.s. | n.s. | **−0.524** | **−14.0** | **−22.0** |
| B + CV blend | STARS B | **−0.171** | **−0.506** | **−1.062** | n.s. | n.s. |
| B + CV blend | Constant velocity | n.s. | +0.039 | +0.061 | n.s. | n.s. |
| SFM, CV goal | SFM † | +0.040 | +0.088 | +0.195 | n.s. | n.s. |
| ORCA, CV goal | ORCA † | n.s. | +0.097 | +0.249 | n.s. | n.s. |
| ORCA, CV goal | Constant velocity | +0.070 | +0.086 | +0.057 | **−14.6** | **−28.8** |
| STARS A (no oversampling) | STARS A, 4x | n.s. | n.s. | n.s. | +2.0 | +4.1 |

Seed 1 only (RFT; no multi-seed claim possible):
- **A+RFT + CV blend vs CV:** −0.021 / −0.046 / −0.081 m ADE, contacts −4.6 points, all CIs exclude 0.
- **B+RFT + CV blend vs CV:** −0.025 / −0.028 / −0.023 m ADE, contacts −2.6 points.
- **A+RFT + ORCA filter vs A+RFT:** ADE +0.015 / +0.019 / +0.023 (CI excludes 0); contacts −6.6 points.

## Open loop (agreed protocol: ETH/UCY LOSO, 8 obs / 12 pred)

The same executors were applied to the saved 20 joint STARS samples per window. The remaining plan is translated to the executed position at every step; blend is then exactly w·STARS + (1−w)·CV.

- **Limitation:** only the scored (fully observed) agents interact, because the saved files have no predictions for context agents. The open-loop collision reduction is therefore partly by construction.
- Scored with `forecast_bench.protocol`: single-sample ADE/FDE (mean of 20 draws), mode ADE/FDE (hybrid applied to the prior-mean forecast), KDE NLL, collisions < 0.2 m.
- 5-fold mean, mean ± sd over seeds.

| Row | seeds | ADE/FDE 1.2 s | ADE/FDE 4.8 s | mode ADE 4.8 s | KDE NLL 4.8 s | collisions 4.8 s |
|---|---:|---|---|---:|---:|---:|
| Constant velocity | – | 0.111 / 0.178 | 0.534 / 1.148 | 0.534 | – | 6.9% |
| Ground truth | | | | | | 0.5% |
| STARS A | 3 | 0.132 / 0.206 | 0.581±0.010 / 1.200 | 0.467 | 5.72 | 5.0% |
| A + intent + SFM | 3 | 0.132 / 0.209 | 0.574±0.005 / 1.178 | 0.487 | 7.49 | 0.7% |
| A + intent + ORCA | 3 | 0.138 / 0.213 | 0.572±0.006 / 1.167 | 0.469 | **5.33** | 0.0% |
| A + SFM filter | 3 | 0.127 / 0.201 | 0.561±0.004 / 1.166 | 0.490 | 8.65 | 0.6% |
| A + ORCA filter | 3 | 0.128 / 0.199 | 0.556±0.004 / 1.152 | 0.471 | 6.23 | 0.0% |
| A + CV blend | 3 | 0.121 / 0.189 | 0.536±0.006 / 1.118 | 0.466 | 6.90 | 5.0% |
| STARS B | 3 | 0.117 / 0.186 | 0.577±0.003 / 1.225 | 0.455 | 3.92 | 5.5% |
| B + intent + ORCA | 3 | 0.128 / 0.200 | 0.570±0.003 / 1.183 | 0.456 | **3.47** | 0.0% |
| B + ORCA filter | 3 | 0.116 / 0.183 | 0.548±0.003 / 1.160 | 0.458 | 4.74 | 0.0% |
| B + CV blend | 3 | 0.112 / 0.177 | 0.536±0.002 / 1.140 | 0.463 | 5.03 | 5.4% |
| STARS B+RFT | 1 | 0.111 / 0.177 | 0.552 / 1.175 | 0.456 | 5.57 | 5.5% |
| B+RFT + ORCA filter | 1 | 0.112 / 0.176 | 0.531 / 1.127 | 0.459 | 6.39 | 0.0% |
| B+RFT + CV blend | 1 | 0.108 / 0.171 | **0.520** / 1.109 | 0.463 | 6.78 | 5.4% |

All rows, including the SFM variants and A+RFT / B+RFT for every executor, are in `tables.md`.

Paired differences (95% block-bootstrap CI). Each holds in every seed separately unless marked n.s.:
- **ORCA filter vs base**
  - Single-sample ADE at 4.8 s is lower for A (−0.025 [−0.032, −0.017]) and B (−0.029 [−0.037, −0.021]); FDE is lower too.
  - Collisions fall by 5.0–5.5 points.
  - KDE NLL is higher: +0.5 for A, +0.8 for B.
  - Mode ADE: +0.004 [+0.001, +0.008] for A (pooled over seeds); n.s. for B.
- **Intent + ORCA vs base**
  - KDE NLL is lower: A −0.39 [−0.51, −0.25], B −0.45 [−0.61, −0.27].
  - Collisions are 0.
  - ADE at 4.8 s: n.s. on the pooled 3-seed CI, though seed 2 alone excludes 0 for A.
  - ADE at 1.2 s is slightly higher (+0.006 to +0.011).
- **CV blend vs base:** ADE at 4.8 s −0.045 (A) / −0.040 (B), NLL +1.1–1.2, collisions n.s.
- **vs CV:** every A/B hybrid has higher single-sample ADE than CV at 4.8 s except three, which are n.s.: A + CV blend (+0.002), B + CV blend (+0.002) and B + ORCA filter (+0.014 [−0.002, +0.036]).

## Conclusions (evidence only)

1. **No hybrid wins on everything.** The three goals trade off and no row gets all three:
   - **Accuracy:** the CV blend is best.
   - **Matching the real contact rate:** the SFM rows are best.
   - **Zero contacts at unchanged accuracy:** the ORCA filter.
2. **ORCA collision filter on STARS: STARS' accuracy, almost no collisions** (3 seeds, A).
   - Closed loop: ADE vs A is n.s. at 4.8 / 8 / 12 s, while contacts < 0.2 m fall from 7.1% to 0.0% and contacts < 0.4 m fall by 18 points.
   - Diversity across rollouts is somewhat lower (1.06 vs 1.27 m).
   - The deterministic variant (ORCA with mode intents) is level with STARS-mode and CV in ADE, and lower than the non-privileged ORCA-CV-goal at every horizon (−0.06 to −0.12 m).
   - Caveat: ORCA *over-avoids*. 0.2–0.4% of agents come within 0.4 m against 15.6% in the recordings, and W1 NN distance is worse than STARS (0.093 vs 0.060). It removes collisions rather than matching real proximity.
3. **SFM-based hybrids reproduce the real contact rate but cost accuracy.**
   - Contacts < 0.2 m are 0.6–0.8% vs 1.2% real (STARS: 7.1%).
   - ADE is +0.05 to +0.11 m higher than STARS at every horizon in every seed.
   - W1 NN distance is about 4× worse (agents spread out more than in reality).
   - Tuning chose the shortest subgoals; longer intents (2.4–4.8 s) were worse on the calibration recordings.
4. **CV blend gives the lowest ADE of any non-privileged A row, but CV-like contacts.**
   - vs raw STARS A: ADE −0.06 / −0.10 / −0.11 m. vs CV: n.s. at 4.8 s, −0.024 at 8 s, −0.055 at 12 s.
   - It is not significantly different from STARS-mode in ADE and has 5 points more contacts.
   - Speed realism is good (W1 speed 0.029). Diversity drops to 0.38 m.
   - In open loop it lowers single-sample ADE by about 0.04 m but raises NLL by about 1.1, i.e. narrower and more CV-like samples.
5. **Physics fixes B's closed-loop speed-up.** B (LOSO) agents speed up in closed loop (mean speed 0.67 vs 0.47 m/s real).
   - Every physics hybrid caps speed at 1.3× the observed speed and brings it to 0.46–0.52 m/s.
   - ADE at 12 s drops by 0.52–0.75 m, and contacts by 14 points.
   - B + ORCA filter is also better at 4.8 s.
   - B + CV blend gives the largest ADE gain (−1.06 m at 12 s) but stays worse than CV at 8 / 12 s.
6. **Non-privileged physics alone is not competitive.**
   - With a CV goal, SFM and ORCA are worse than CV in ADE at every horizon.
   - Removing the oracle goal costs them +0.19 / +0.25 m at 12 s.
   - Their 12 s advantage in earlier reports came from the oracle goal. Learned intents (ORCA, mode intent) beat ORCA-CV-goal at every horizon.
7. **RFT (seed 1 only, no multi-seed claim):**
   - A+RFT + CV blend and B+RFT + CV blend are the only rows with significantly lower ADE than CV at all three horizons, together with lower contacts.
   - Confirming this needs RFT seeds 2-3.

Recommendation under the design rule (original by default; keep a change only with clear evidence):
- Keep STARS unchanged as the default.
- The only hybrid with a clear, seed-consistent gain and no accuracy cost is the **ORCA collision filter** (opt-in `hyb_orcaf_*`), for uses where collisions matter.
- Its over-avoidance is unresolved. A smaller ORCA radius or a soft filter (only below a distance threshold) was not tested.

## Files

- `tables.md`: every closed-loop row with 95% CIs (seed 1), realism, 3-seed means, the full per-seed paired table, open loop, and open-loop paired CIs.
- `closed_loop_summary.csv`: per seed and method, every metric (CIs, W1, diversity).
- `closed_loop/ep{1,2,3}/`: run dirs per pretraining seed.
  - `metrics/aggregate.csv`, `paired.csv`, `per_scene.csv`, `kinematics.csv`.
  - `trajectories/` is gitignored.
- `open_loop/`: `open_loop.csv`, `open_loop_per_fold.csv`, `open_loop_paired.csv`. Predictions are in the gitignored `experiments/hybrid_bench/preds`.
- `calibration_hybrid.json`: hybrid parameter grid and choice (calibration recordings).
- `figures/ade_vs_contacts.png`, `scripts/`.

## Commands

```bash
# hybrid executor calibration (calibration recordings, STARS A seed 1)
EP_SEED=1 python simplenavsim/scripts/ethucy_benchmark.py calibrate_hybrid --run results/stars_hybrid_2026-11-23/calibration --device cuda
# closed loop: one request per method x pretraining seed (scripts/make_requests.sh), e.g.
EP_SEED=2 python simplenavsim/scripts/ethucy_benchmark.py run --run <dir> --device cuda --seeds 5 --methods hyb_orcaf_ep_zs
# per seed: collect trajectories, rescore, aggregate (paired CIs)
EP_SEED=2 python simplenavsim/scripts/ethucy_benchmark.py run --run results/stars_hybrid_2026-11-23/closed_loop/ep2 --reuse --device cpu --methods ...
EP_SEED=2 python simplenavsim/scripts/ethucy_benchmark.py aggregate --run results/stars_hybrid_2026-11-23/closed_loop/ep2
# open loop
python -m forecast_bench.hybrid apply --root experiments/hybrid_bench --calibration results/stars_hybrid_2026-11-23/calibration/calibration.json --folds <fold>
python -m forecast_bench.hybrid score --root experiments/hybrid_bench --out results/stars_hybrid_2026-11-23/open_loop
# tables + figure
python simplenavsim/scripts/hybrid_summary.py --out results/stars_hybrid_2026-11-23
```

Compute: three 1-node jobs, about 1.2 node-hours (~5 GPU-hours, mostly CPU physics). No training.
