# Final STARS crowd-simulator configuration: complete 3-seed evidence

Branch `stars-final` (from `stars-hybrid`, with `stars-diversity` merged). Runs 2026-11-24/25.

- Code:
  - `src/simplenavsim/realism/hybrid.py`: soft ORCA filter (`OrcaExecutor(gap=...)`) and `ChainExecutor` (CV blend, then the soft filter).
  - `simplenavsim/scripts/ethucy_benchmark.py`:
    - the `calibrate_soft` stage;
    - rows `hyb_orcas_*`, `hyb_blendos_*`, `hyb_*_div_ens_m<k>`, `stars_div_*_os1`;
    - the RFT and ensemble paired comparisons;
    - checkpoints are loaded only for the requested methods.
  - `simplenavsim/scripts/final_summary.py`: tables, 3-seed verdicts, figure.
- Full tables: [`tables.md`](tables.md). Per-seed paired differences and CIs: `paired_3seed.csv`. Per seed and method, every metric: `closed_loop_summary.csv`.
- Scripts as run: `scripts/`.

**Questions**
1. Do A+RFT and B+RFT, and their CV-blend / ORCA-filter hybrids, hold up over 3 seeds?
2. Can a softer ORCA filter remove collisions without over-avoiding?
3. Does the diversity winner (deep ensemble, M = 5) combined with the best executors give the final configuration?

## Recommendation

Everything below is closed loop: the ETH/UCY realism simulator, 549 windows, 5 rollouts per seed, seeds 1–3.

**Claim rule.** A claim needs the paired 95% block-bootstrap CI to exclude 0 with the same sign in **each of the 3 seeds**. "n.s." means it does not.

**Reference values.**
- Constant velocity (CV): ADE 0.497 / 0.907 / 1.428 m at 4.8 / 8 / 12 s; 14.6% of agents in contact < 0.2 m and 29.3% < 0.4 m.
- Real recordings: 1.2% < 0.2 m and 15.6% < 0.4 m.

| Configuration | What it is good at | Evidence (3 seeds; ADE at 4.8 / 8 / 12 s) |
|---|---|---|
| **STARS forecaster, original architecture** | Default model (design rule). | Nothing here replaces it. Every change below is a fine-tuning step or an executor wrapped around it. |
| **+ RFT** (closed-loop rollout fine-tuning) | The clearest gain for simulation use. | **A+RFT vs A:** −0.056 / −0.106 / −0.132 m.<br>**B+RFT vs B:** −0.19 / −0.49 / −0.94 m. It removes B's speed-up.<br>A+RFT vs CV: n.s. at 4.8 and 8 s, −0.081 at 12 s, with 11.3 points fewer contacts < 0.4 m. |
| **RFT + CV blend (w = 0.75)** | Lowest ADE of any non-privileged configuration. **The only rows that beat CV at all three horizons.** | **B+RFT + blend vs CV:** −0.027 / −0.032 / −0.030, contacts < 0.4 m −2.8 points.<br>**A+RFT + blend vs CV:** −0.017 / −0.040 / −0.076, −6.1 points.<br>The seed-1 finding of `stars_hybrid` is confirmed.<br>Costs: contacts stay CV-like (23–27% < 0.4 m, 11–13% < 0.2 m) and rollout diversity is small (0.08–0.14 m). |
| **RFT + CV blend + soft ORCA** | Same accuracy as the blend, with no contacts < 0.2 m. | **B+RFT version vs CV:** −0.023 / −0.027 / −0.027 (all seeds).<br>**vs the blend alone** (A, B): ADE n.s. except A at 4.8 s (+0.004). Contacts < 0.2 m fall 12–14 points to 0; contacts < 0.4 m fall 1.4–1.6 points.<br>Still 22–25% < 0.4 m against 15.6% real. |
| **RFT + soft ORCA filter** (new: radius 0.15 m, corrects only when two proposed steps come within 0.4 m) | **Realistic proximity at no accuracy cost.** | **ADE vs its base: n.s. at every horizon** for A, A+RFT, B+RFT and the ensemble.<br>Contacts < 0.4 m: 16.7% (A) and 16.9% (A+RFT), against 15.6% real.<br>W1 of the nearest-neighbour (NN) distance is unchanged or best: 0.034 for A+RFT, against 0.057 with the hard filter.<br>No contacts < 0.2 m (real: 1.2%). |
| ORCA filter (hard, 0.2 m radius, speed cap) | Zero contacts. Also fixes B's speed-up without RFT. | 0.2–0.5% < 0.4 m: it over-avoids.<br>On B: −0.27 / −0.68 m at 8 / 12 s vs raw B (from `stars_hybrid`).<br>On A+RFT it costs +0.015 / +0.020 m at 4.8 / 8 s. |
| **Deep ensemble M = 5 + RFT (+ soft ORCA)** | **Most rollout diversity** among accurate rows: 0.68 m, 0.81 m with the soft filter. Best NN-distance W1 (0.031). | Accuracy:<br>– vs CVAE KL 0.03: ADE n.s.<br>– vs CV: worse (+0.023 / +0.077 / +0.178).<br>Contacts vs CVAE 0.03: −2.1 / −3.4 points (< 0.2 / < 0.4 m).<br>Combined with the CV blend it is level with B+RFT + blend (n.s. at every horizon), at 5× the compute. Its only gain there is diversity: 0.20 vs 0.14 m. |
| ORCA † (oracle goal) | Best 12 s ADE (1.235). | Privileged: it reads the track end. Every non-privileged row is behind it at 12 s. |

**In short.**
- **Most accurate:** STARS + RFT + CV blend, with the soft ORCA filter added if collisions matter. B+RFT (LOSO) has the most consistent gain over CV; A+RFT gives the larger gain at 12 s.
- **Most realistic:** STARS + RFT + soft ORCA filter, when realism of proximity matters more than the last 2–4 cm of ADE. It matches the real 0.4 m contact rate and has the best NN-distance W1, at the accuracy of STARS + RFT.
- **When diverse rollouts are needed:** the deep ensemble (+ RFT + soft ORCA). It pays about 0.08–0.18 m ADE against CV at 8–12 s and 5× compute.

![closed-loop ADE vs contacts](figures/ade_vs_contacts.png)

*Closed-loop ADE at 8 s vs the share of agents with a non-group contact within 8 s (left < 0.2 m, right < 0.4 m). Points are means over 3 seeds; bars are the sd over seeds. Marker area is the rollout diversity at 8 s. Colour is the planner, shape the executor; † marks the oracle goal. Dashed line: the real rate. Raw B and B + soft ORCA (ADE 1.40–1.45 m) are off the scale and left out.*

## 1. RFT for seeds 2 and 3, and RFT hybrids

**A + RFT**
- `scripts/rft_zs.sh <seed>` is exactly the seed-1 recipe:
  - data: the 4 pretraining datasets;
  - 12 epochs × 300 batches, LR 5e-5, 12-step rollouts with a 4 → 12 curriculum, progress term 1;
  - RFT seed 42, as for seed 1;
  - selection on the 12-step closed-loop val ADE.
- Output: `experiments/stars_ma/runs/ep_rft_zs_s{2,3}`.
- Best val closed-loop ADE: s1 0.376 (epoch 11), s2 0.379 (epoch 9), s3 0.379 (epoch 11).

**B + RFT**
- `scripts/rft_loso.sh <seed> <fold>`: per fold, fine-tuned on the fold's 4 training scenes only, selected on that fold's val split.
- Output: `loso/ep_loso_rft_s{2,3}/<fold>`.
- Val closed-loop ADE:

| seed | eth | hotel | univ | zara1 | zara2 |
|---|---|---|---|---|---|
| 1 | 0.397 | 0.429 | 0.386 | 0.415 | 0.446 |
| 2 | 0.400 | 0.428 | 0.382 | 0.415 | 0.443 |
| 3 | 0.403 | 0.434 | 0.378 | 0.423 | 0.451 |

Closed loop, mean ± sd over seeds. Contacts and W1 are at 8 s; "div" is rollout diversity in m.

| Method | ADE 4.8 s | ADE 8 s | ADE 12 s | < 0.2 m | < 0.4 m | W1 NN | div |
|---|---|---|---|---:|---:|---:|---:|
| Constant velocity | 0.497 | 0.907 | 1.428 | 14.6 | 29.3 | 0.146 | 0 |
| STARS A | 0.553±0.006 | 0.988±0.019 | 1.479±0.022 | 7.1 | 18.4 | 0.060 | 1.27 |
| STARS A+RFT | 0.496±0.007 | 0.882±0.008 | 1.347±0.009 | 7.1 | 18.0 | 0.036 | 0.16 |
| A+RFT + CV blend | 0.480±0.004 | 0.867±0.005 | 1.351±0.011 | 10.8 | 23.2 | 0.063 | 0.08 |
| A+RFT + ORCA filter | 0.511±0.005 | 0.902±0.006 | 1.371±0.011 | 0.0 | 0.3 | 0.057 | 0.19 |
| A+RFT + soft ORCA | 0.499±0.007 | 0.887±0.009 | 1.353±0.009 | 0.0 | 16.9 | **0.034** | 0.21 |
| A+RFT + blend + soft ORCA | 0.485±0.005 | 0.872±0.005 | 1.353±0.009 | 0.0 | 22.1 | 0.060 | 0.13 |
| STARS B | 0.685±0.048 | 1.452±0.132 | 2.550±0.270 | 14.6 | 32.6 | 0.149 | 2.36 |
| STARS B+RFT | 0.493±0.002 | 0.959±0.005 | 1.607±0.023 | 9.3 | 22.8 | 0.032 | 0.60 |
| B+RFT + CV blend | **0.470±0.002** | 0.876±0.004 | 1.397±0.006 | 12.8 | 26.5 | 0.088 | 0.14 |
| B+RFT + ORCA filter | 0.519±0.002 | 0.966±0.010 | 1.558±0.035 | 0.0 | 0.4 | 0.079 | 0.54 |
| B+RFT + soft ORCA | 0.497±0.001 | 0.961±0.004 | 1.597±0.023 | 0.0 | 20.7 | 0.040 | 0.71 |
| B+RFT + blend + soft ORCA | 0.474±0.002 | 0.880±0.004 | 1.400±0.008 | 0.0 | 25.1 | 0.083 | 0.21 |

### Paired differences

Mean of the three per-seed differences. **Bold** means the CI excludes 0 in all three seeds. ADE in m, contacts in points.

| a − b | ADE 4.8 | ADE 8 | ADE 12 | < 0.2 m | < 0.4 m |
|---|---|---|---|---|---|
| A+RFT − A | **−0.056** | **−0.106** | **−0.132** | n.s. | n.s. |
| A+RFT − CV | n.s. (0.000) | n.s. (−0.025) | **−0.081** | **−7.5** | **−11.3** |
| A+RFT + blend − CV | **−0.017** | **−0.040** | **−0.076** | **−3.8** | **−6.1** |
| A+RFT + blend − A + blend | **−0.010** | **−0.016** | n.s. (−0.021) | n.s. | **−2.5** |
| A+RFT + blend − A+RFT | **−0.016** | **−0.015** | n.s. (+0.005) | **+3.7** | **+5.2** |
| A+RFT + ORCA filter − A+RFT | **+0.015** | **+0.020** | n.s. (+0.024) | **−7.1** | **−17.7** |
| B+RFT − B | **−0.192** | **−0.493** | **−0.944** | **−5.3** | **−9.7** |
| B+RFT − CV | n.s. (−0.004) | **+0.052** | **+0.179** | **−5.4** | **−6.4** |
| B+RFT + blend − CV | **−0.027** | **−0.032** | **−0.030** | n.s. (−1.8) | **−2.8** |
| B+RFT + blend − B + blend | **−0.044** | **−0.070** | **−0.092** | n.s. | **−3.0** |
| B+RFT + blend − B+RFT | **−0.023** | **−0.084** | **−0.209** | **+3.5** | **+3.6** |
| B+RFT + ORCA filter − B+RFT | **+0.026** | n.s. (+0.007) | n.s. (−0.048) | **−9.3** | **−22.4** |

**RFT is now supported in all 3 seeds.**
- A+RFT is better than A at every horizon.
- B+RFT is far better than B: it removes B's closed-loop speed-up (mean speed 0.53 vs 0.67 m/s; real 0.47).

**Against constant velocity**
- STARS+RFT alone ties CV at 4.8 s. At 8 s A+RFT ties CV and B+RFT is worse.
- Adding the CV blend makes both RFT models better than CV at every horizon, in every seed.
- A+RFT has very little rollout diversity (0.16 m) in all seeds.

## 2. Soft ORCA filter

**What it does**
- ORCA runs at a radius r. Only agents whose proposed next position (the STARS step) comes within `gap` m of another agent's proposed position are corrected. Every other agent executes the STARS step unchanged.
- Unlike the hard filter, it has no speed governor: ORCA's speed limit is raised to the preferred speed.

**Tuning**
- Only on the calibration recordings: crowds_zara03, arxiepiskopi1, uni_examples. These are 152 windows, never a test scene.
- Base: STARS A seed 1; rollout seeds 0–1.
- Grid: r ∈ {0.05, 0.075, 0.1, 0.125, 0.15, 0.2} × gap ∈ {none, 0.4, 0.6, 1.0}.
- The rule was fixed before the run:
  1. admissible: ADE at 8 s at most 0.01 m above the hard filter's;
  2. choose the smallest |contact < 0.4 m − recorded rate|;
  3. break ties within 1 point by the W1 of the NN distance.

**Chosen: r = 0.15 m, gap = 0.4 m.** Values on the calibration recordings:

| | ADE 8 s | < 0.2 m | < 0.4 m | W1 NN |
|---|---|---|---|---|
| recorded | – | 0.0% | 5.1% | – |
| raw STARS | 1.227 | 4.3% | 8.8% | 0.221 |
| hard filter | 1.231 | 0% | 0% | 0.226 |
| chosen soft filter | 1.216 | 0% | 7.7% | 0.213 |

The full grid is in `calibration/calibration.json` (`soft_grid`). The calibration set is small: the ADE differences across the grid (1.21–1.23) are within noise.

### Test results (3 seeds)

| Comparison | ADE 4.8 / 8 / 12 s | contact < 0.2 m | contact < 0.4 m |
|---|---|---|---|
| A + soft − A | n.s. / n.s. / n.s. | **−7.1** | n.s. (−1.7) |
| A + soft − A + hard filter | n.s. / n.s. / n.s. | 0 | **+16.5** |
| A+RFT + soft − A+RFT | n.s. / n.s. / n.s. | **−7.1** | n.s. (−1.1) |
| B+RFT + soft − B+RFT | n.s. / n.s. / n.s. | **−9.3** | **−2.1** |
| Ensemble + soft − ensemble | n.s. / n.s. / n.s. | **−9.7** | **−2.2** |
| A + blend + soft − A + blend | **+0.004** / n.s. / n.s. | **−12.3** | **−1.4** |
| B + blend + soft − B + blend | n.s. / n.s. / n.s. | **−14.3** | **−1.6** |

**The soft filter fixes the hard filter's over-avoidance.**
- Contacts < 0.4 m are 16.7% (A) and 16.9% (A+RFT) against 15.6% real, where the hard filter gives 0.2–0.3%.
- W1 of the NN distance stays at the base model's level: 0.059 against 0.093 for the hard filter on A, and 0.034 against 0.057 on A+RFT.
- ADE is unchanged in every seed.

**Limitations**
- It still removes **all** contacts < 0.2 m (combined radius 0.3 m), against 1.2% in the recordings.
- It does not cap speed, so it does **not** fix B's speed-up. B + soft is still 1.40 m at 8 s; only the hard filter or RFT fix that.

## 3. Final candidate: deep ensemble (M = 5, per-fold LOSO + RFT) with the executors

**Setup**
- Ensemble realisation k (members `detrft_s{5k−4..5k}`) is paired with seed k.
- Its references are reused from `stars_diversity`, on the same 549 windows and simulator: CVAE KL 0.03 + RFT and the ensemble with 4× oversampling (model seeds 1–3).
- New here: the same rows without oversampling, as the hybrids use.

| Method | ADE 4.8 s | ADE 8 s | ADE 12 s | < 0.2 m | < 0.4 m | W1 speed | W1 accel | W1 turn | W1 NN | div |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Real (recorded) | | | | 1.2 | 15.6 | | | | | |
| Constant velocity | 0.497 | 0.907 | 1.428 | 14.6 | 29.3 | 0.017 | 0.171 | 13.2 | 0.146 | 0 |
| SFM † | 0.574 | 0.968 | 1.354 | 1.1 | 14.8 | 0.051 | 0.080 | 2.6 | 0.238 | 0 |
| ORCA † | 0.559 | 0.896 | **1.235** | 0.0 | 1.0 | 0.033 | 0.118 | 9.3 | 0.062 | 0 |
| SFM, CV goal | 0.614 | 1.056 | 1.549 | 1.2 | 14.7 | 0.027 | 0.098 | 4.3 | 0.287 | 0 |
| ORCA, CV goal | 0.567 | 0.993 | 1.484 | 0.0 | 0.5 | 0.013 | 0.147 | 11.2 | 0.144 | 0 |
| CVAE KL 0.03 + RFT | 0.507±0.017 | 0.973±0.056 | 1.598±0.154 | 11.7 | 25.7 | 0.086 | 0.143 | 10.1 | 0.049 | 0.57 |
| CVAE KL 0.03 + RFT, 4x | 0.506±0.017 | 0.973±0.054 | 1.600±0.150 | 10.4 | 22.9 | 0.087 | 0.143 | 10.1 | 0.048 | 0.57 |
| Ensemble + RFT | 0.520±0.009 | 0.984±0.023 | 1.606±0.044 | 9.7 | 22.3 | 0.073 | 0.137 | 9.1 | 0.036 | 0.68 |
| Ensemble + RFT, 4x | 0.520±0.009 | 0.986±0.024 | 1.615±0.046 | 8.1 | 19.0 | 0.074 | 0.137 | 9.0 | 0.034 | 0.67 |
| Ensemble + CV blend | 0.475±0.002 | 0.873±0.007 | 1.394±0.015 | 13.2 | 27.0 | 0.032 | 0.146 | 10.3 | 0.076 | 0.20 |
| Ensemble + ORCA filter | 0.528±0.003 | 0.962±0.013 | 1.519±0.032 | 0.0 | 0.5 | 0.056 | 0.135 | 8.6 | 0.064 | 0.62 |
| Ensemble + soft ORCA | 0.522±0.009 | 0.989±0.025 | 1.615±0.055 | 0.0 | 20.1 | 0.069 | **0.126** | 8.0 | **0.031** | **0.81** |
| Ensemble + blend + soft ORCA | 0.479±0.001 | 0.879±0.004 | 1.397±0.013 | 0.0 | 25.0 | 0.031 | 0.132 | 8.8 | 0.071 | 0.29 |

Paired, 3 seeds:

| a − b | ADE 4.8 | ADE 8 | ADE 12 | < 0.2 m | < 0.4 m |
|---|---|---|---|---|---|
| Ensemble − CVAE 0.03 | n.s. (+0.013) | n.s. (+0.011) | n.s. (+0.008) | **−2.1** | **−3.4** |
| Ensemble − CV | **+0.023** | **+0.077** | **+0.178** | **−5.0** | **−6.9** |
| Ens. + blend − CV | **−0.021** | **−0.034** | n.s. (−0.033) | n.s. | **−2.3** |
| Ens. + blend − CVAE 0.03 | **−0.032** | **−0.100** | n.s. (−0.204) | n.s. | n.s. |
| Ens. + blend − B+RFT + blend | n.s. | n.s. | n.s. | n.s. | n.s. |
| Ens. + blend − A+RFT + blend | n.s. | n.s. | **+0.043** | n.s. | **+3.8** |
| Ens. + blend + soft − CV | **−0.017** | **−0.029** | n.s. (−0.031) | **−14.6** | **−4.3** |
| Ens. + blend + soft − ORCA, CV goal | **−0.088** | **−0.115** | **−0.087** | 0 | **+24.5** |
| Ens. + blend + soft − ORCA † | **−0.080** | n.s. | **+0.162** | 0 | **+24.0** |
| Ens. + soft − CV | **+0.026** | **+0.082** | **+0.188** | **−14.6** | **−9.1** |
| Ens. + ORCA filter − ensemble | n.s. | **−0.022** | **−0.087** | **−9.7** | **−21.9** |

**Conclusions on the ensemble**
- **Diversity.** The ensemble is the diversity winner in closed loop too: 0.68 m, 0.81 m with the soft filter.
  - Against CVAE 0.03: the same ADE, 2–3 points fewer contacts, and better NN-distance W1 (0.036 vs 0.049).
- **With the CV blend.** It beats CV at 4.8 and 8 s and is level with B+RFT + blend everywhere.
  - Against A+RFT + blend it is worse at 12 s (+0.043) and has 3.8 points more contacts < 0.4 m.
  - So the ensemble adds diversity (0.20–0.29 vs 0.08–0.21 m), not accuracy, at 5× training and inference cost.
- **Hard ORCA filter on the ensemble.** It improves 8 / 12 s ADE (−0.022 / −0.087; it caps speed, the soft filter does not), and it over-avoids.

## Conclusions (evidence only, complete 3-seed results)

1. **RFT is a clear, seed-consistent gain for closed-loop use.**
   - A+RFT vs A: −0.06 / −0.11 / −0.13 m.
   - B+RFT vs B: −0.19 / −0.49 / −0.94 m.
   - It is kept for simulation. The original STARS forecaster stays the base.
2. **STARS + RFT + CV blend is the only non-privileged configuration better than CV at all horizons, in every seed.** This holds for both A+RFT and B+RFT.
   - The gain is small: 0.02–0.08 m.
   - The cost: CV-like contacts and low rollout diversity.
3. **The soft ORCA filter removes the hard filter's over-avoidance with no ADE cost.**
   - Contacts < 0.4 m: 16.7–16.9% against 15.6% real, where the hard filter gives 0.2–0.3%.
   - W1 of the NN distance is unchanged.
   - It removes contacts < 0.2 m entirely: 0% against 1.2% real.
   - It does not fix B's speed-up.
4. **The CV blend followed by the soft ORCA filter keeps the blend's accuracy** and removes all contacts < 0.2 m. Contacts < 0.4 m stay above the real rate (22–25%).
5. **The deep ensemble buys rollout diversity, not accuracy.**
   - Alone it is level with CVAE 0.03 in ADE, with fewer contacts.
   - With any executor it is never better than the matching single-model RFT row.
6. **Nothing non-privileged reaches ORCA †'s 12 s ADE** (1.235 vs 1.35–1.40 m). Without the oracle goal, physics alone (SFM / ORCA with a CV goal) is worse than every STARS + RFT + blend row at every horizon: by 0.09–0.18 m in point estimates, and paired in all 3 seeds for the ensemble rows.

**Not done**
- No open-loop (forecasting-protocol) evaluation of the RFT seeds 2–3. The A+RFT / B+RFT open-loop numbers in `ethucy_protocol_2026-11-18` remain seed 1 only.
- A+RFT vs B+RFT (with or without the blend) was not paired directly. Both are compared with CV and with their non-RFT bases.

## Compute

**9.5 GPU-hours**: 6 jobs, 2.38 node-hours on partition `gpu` (4 × GB200 per node, `--exclusive`), from `sacct`.
- A+RFT for 2 seeds: about 5 min per epoch, 12 epochs, over 5 thirty-minute jobs with resume.
- B+RFT: 10 folds, about 7 min each.
- 54 closed-loop runs: 1–5 min each.
- 3 assemble/aggregate runs.
- Soft calibration: about 3 min.

**Incidents**
- The first B+RFT round failed: the ETH/UCY split files were missing from the new worktree (`references/` symlinks). It was re-run.
- One requeue race (a worker re-picked a requeued RFT request) was fixed in `node.slurm`: the workers are now stopped first. It cost about 5 min of RFT.

## Commands

```bash
bash runs/stars_final/make_requests.sh            # queue (scripts/make_requests.sh), then: nohup bash runs/stars_final/keeper.sh 1 &
# RFT (seeds 2, 3)
bash runs/stars_final/rft_zs.sh 2                 # A + RFT -> experiments/stars_ma/runs/ep_rft_zs_s2
bash runs/stars_final/rft_loso.sh 2 eth           # B + RFT -> loso/ep_loso_rft_s2/eth
# soft ORCA filter calibration (calibration recordings, STARS A seed 1)
EP_SEED=1 python simplenavsim/scripts/ethucy_benchmark.py calibrate_soft --run results/stars_final_2026-11-24/calibration --device cuda
# closed loop, one method x seed per request (private run dir), e.g.
EP_SEED=2 python simplenavsim/scripts/ethucy_benchmark.py run --run results/stars_final_2026-11-24/sim/s2/hyb_orcas_ep_zs_rft --device cuda --seeds 5 --reuse --methods hyb_orcas_ep_zs_rft
# per seed: reuse stars-hybrid ep<k> and stars-diversity model-seed-k rollouts + the new ones, rescore, aggregate
EP_SEED=2 python simplenavsim/scripts/ethucy_benchmark.py run --run results/stars_final_2026-11-24/closed_loop/s2 --reuse --device cpu --seeds 5 --methods ground_truth <all>
EP_SEED=2 python simplenavsim/scripts/ethucy_benchmark.py aggregate --run results/stars_final_2026-11-24/closed_loop/s2
# tables + 3-seed verdicts + figure
python simplenavsim/scripts/final_summary.py --out results/stars_final_2026-11-24
```

## Files

- `tables.md`: every row (3-seed mean ± sd, realism W1, diversity) and every planned paired comparison.
- `paired_3seed.csv`: per-seed differences and CIs.
- `closed_loop_summary.csv`
- `calibration/calibration.json`: the hybrid parameters plus `orcas` / `blendos` and the soft grid.
- `closed_loop/s{1,2,3}/`:
  - committed: `metrics/{aggregate,paired,per_scene,kinematics,runtime,counts}.csv`, the manifest, config;
  - on disk only (gitignored): `trajectories/`, `metrics/per_rollout.csv`, `per_agent.csv.gz`, `kinematics_8s.npz`, and the per-request run dirs in `sim/`.
- `figures/ade_vs_contacts.png`
- `scripts/`
