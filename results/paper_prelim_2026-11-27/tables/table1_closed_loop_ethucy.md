# Table 1 (P1). Joint closed-loop crowd simulation on ETH/UCY

| Method | n | ADE 4.8 s | ADE 8 s | ADE 12 s | contact <0.2 m (%) | contact <0.4 m (%) | W1 speed | W1 NN dist | rollout div. (m) | vs CV 4.8/8/12 s | source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Reference** | | | | | | | | | | | |
| Real (recorded) | – | – | – | – | 1.2 | 15.6 | – | – | – | – | FINAL_T:7 |
| Constant velocity (CV) | det. | 0.497 | 0.907 | 1.428 | 14.6 | 29.3 | 0.017 | 0.146 | 0.00 | – | FINAL_T:8 |
| **Physics crowd models (calibrated)** | | | | | | | | | | | |
| SFM † | det. | 0.574 | 0.968 | 1.354 | 1.1 | 14.8 | 0.051 | 0.238 | 0.00 | – | FINAL_T:9 |
| ORCA † | det. | 0.559 | 0.896 | 1.235 | 0.0 | 1.0 | 0.033 | 0.062 | 0.00 | – | FINAL_T:10 |
| SFM, CV goal | det. | 0.614 | 1.056 | 1.549 | 1.2 | 14.7 | 0.027 | 0.287 | 0.00 | – | FINAL_T:11 |
| ORCA, CV goal | det. | 0.567 | 0.993 | 1.484 | 0.0 | 0.5 | 0.013 | 0.144 | 0.00 | +/+/+ | FINAL_T:12; HYB_R:146 |
| STARS goal-cond. † (5 datasets incl. ATC, n=1) | 1 | 0.486 | 0.870 | 1.281 | 6.0 | 17.3 | 0.106 | 0.049 | n/a | =/−/−‡ | IMPR_AGG:2595,3603,4611,3618,3621; IMPR_REP:26; NOETH_R:62 |
| **STARS, no closed-loop fine-tuning** | | | | | | | | | | | |
| STARS A (zero-shot, no ETH/UCY) | 3 | 0.553±0.006 | 0.988±0.019 | 1.479±0.022 | 7.1±1.7 | 18.4±2.8 | 0.090±0.010 | 0.060±0.004 | 1.27±0.15 | – | FINAL_T:13 |
| STARS B (LOSO fine-tuned) | 3 | 0.685±0.048 | 1.452±0.132 | 2.550±0.270 | 14.6±0.8 | 32.6±0.5 | 0.201±0.040 | 0.149±0.034 | 2.36±0.57 | – | FINAL_T:23 |
| **STARS + RFT (final recipe)** | | | | | | | | | | | |
| A + RFT | 3 | 0.496±0.007 | 0.882±0.008 | 1.347±0.009 | 7.1±0.8 | 18.0±1.2 | 0.044±0.006 | 0.036±0.001 | 0.16±0.02 | =/=/− | FINAL_T:18; FINAL_T:69 |
| A + RFT + soft ORCA | 3 | 0.499±0.007 | 0.887±0.009 | 1.353±0.009 | 0.0±0.0 | 16.9±0.7 | 0.046±0.006 | 0.034±0.001 | 0.21±0.02 | =/=/− | FINAL_T:21; FINAL_T:77 |
| A + RFT + CV blend | 3 | 0.480±0.004 | 0.867±0.005 | 1.351±0.011 | 10.8±0.8 | 23.2±0.8 | 0.027±0.005 | 0.063±0.003 | 0.08±0.01 | −/−/− | FINAL_T:19; FINAL_T:71 |
| A + RFT + CV blend + soft ORCA | 3 | 0.485±0.005 | 0.872±0.005 | 1.353±0.009 | 0.0±0.0 | 22.1±0.7 | 0.028±0.005 | 0.060±0.003 | 0.13±0.01 | =/−/− | FINAL_T:22; FINAL_T:80 |
| B + RFT | 3 | 0.493±0.002 | 0.959±0.005 | 1.607±0.023 | 9.3±0.1 | 22.8±0.1 | 0.073±0.001 | 0.032±0.002 | 0.60±0.03 | =/+/+ | FINAL_T:28; FINAL_T:83 |
| B + RFT + soft ORCA | 3 | 0.497±0.001 | 0.961±0.004 | 1.597±0.023 | 0.0±0.0 | 20.7±0.5 | 0.067±0.005 | 0.040±0.002 | 0.71±0.03 | =/+/+ | FINAL_T:31; FINAL_T:91 |
| B + RFT + CV blend | 3 | 0.470±0.002 | 0.876±0.004 | 1.397±0.006 | 12.8±0.6 | 26.5±0.2 | 0.028±0.001 | 0.088±0.001 | 0.14±0.01 | −/−/− | FINAL_T:29; FINAL_T:85 |
| B + RFT + CV blend + soft ORCA | 3 | 0.474±0.002 | 0.880±0.004 | 1.400±0.008 | 0.0±0.0 | 25.1±0.2 | 0.028±0.001 | 0.083±0.002 | 0.21±0.02 | −/−/− | FINAL_T:32; FINAL_T:94 |
| Ensemble M=5 (LOSO) + RFT | 3 | 0.520±0.009 | 0.984±0.023 | 1.606±0.044 | 9.7±0.8 | 22.3±1.6 | 0.073±0.017 | 0.036±0.003 | 0.68±0.05 | +/+/+ | FINAL_T:36; FINAL_T:151 |
| Ensemble M=5 + RFT + soft ORCA | 3 | 0.522±0.009 | 0.989±0.025 | 1.615±0.055 | 0.0±0.0 | 20.1±1.4 | 0.069±0.018 | 0.031±0.003 | 0.81±0.06 | +/+/+ | FINAL_T:39; FINAL_T:129 |

**Setting.** ETH/UCY realism simulator: 549 windows over the 5 scenes, every pedestrian of a cohort simulated jointly
(closed loop, STARS re-forecasts every 0.4 s and executes the first step), micro-averaged ADE over scored agents,
contacts and W1 at 8 s, rollout diversity = mean pairwise distance between the 5 rollouts at 8 s. n = model
(pretraining) seeds, 5 rollout seeds each; values are mean ± sd over seeds as printed in the source. "det." =
deterministic baseline (identical in every seed).

**Rows.** A = STARS pretrained on STEPS, PTDPES, Madras, Grand Central only (zero-shot on every ETH/UCY scene).
B = A fine-tuned leave-one-scene-out (each window uses the checkpoint that never saw its scene). RFT = closed-loop
rollout fine-tuning. CV blend = 0.75·STARS step + 0.25·CV step. Soft ORCA = ORCA radius 0.15 m applied only when
two proposed steps come within 0.4 m. Executor parameters (blend weight, soft-ORCA radius/gap) and the SFM/ORCA
physics parameters were tuned on the ETH/UCY *calibration* recordings (crowds_zara03, arxiepiskopi1, uni_examples),
never on a test scene. Ensemble rows come from the diversity pipeline (two-stage SSL encoder, 20-epoch stage A,
LOSO, per-member RFT). No row in this table is trained on its test scene (no leakage).

**†** reads the oracle goal (the track's last recorded position): privileged. The goal-conditioned STARS† row is
a different, older model (5 training datasets *including ATC*, older pooled recipe, n = 1 model × 5 rollouts) from
`ethucy_2026-11-16_improved`; same simulator and windows (its CV / ORCA† / SFM† rows are identical), but not part of
the 3-seed study. Its 12 s ADE is 1.2815 in `aggregate.csv` (printed 1.281 here; 1.282 in the paper draft and in
`ethucy_2026-11-05_noethucy/README.md`).

**vs CV** = paired 95% block-bootstrap CI of the ADE difference at 4.8/8/12 s: "−" lower than CV and "+" higher,
with the CI excluding 0 **in each of the 3 seeds** (source: `stars_final_2026-11-24/tables.md` paired section);
"=" no significant difference; "–" not computed in the sources. ‡ n = 1 model: CI over windows only, no seed check.
Contacts exclude pairs that walk as a group in the observation.
