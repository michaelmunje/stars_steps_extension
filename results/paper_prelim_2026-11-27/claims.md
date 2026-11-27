# Claims for the extended abstract

Rule:
- A claim needs the paired 95% CI to exclude 0 with the same sign in every seed (3 seeds), or it is explicitly marked n = 1.
- "Point estimate" means the claim is descriptive only.
- Sources are `file:line`, with paths relative to `/scratch/09865/mmunje/`.

Abbreviations:
- FINAL = `stars-final/results/stars_final_2026-11-24`
- PROT = `stars-ethucy-protocol/results/ethucy_protocol_2026-11-18`
- DIV = `stars-diversity/results/stars_diversity_2026-11-23`
- HYB = `stars-hybrid/results/stars_hybrid_2026-11-23`
- ABL = `stars-ablation/results/stars_ablation_2026-11-18`
- BENCH = `stars-ethucy-protocol/results/forecasting_2026-11-19_ethucy_protocol`
- IMPR = `stars-improve/results/ethucy_2026-11-16_improved`

## Claims we can make

### P1: joint closed-loop crowd simulation, ETH/UCY

All claims in this section use 549 windows, 3 model seeds × 5 rollouts, unless marked otherwise.

1. **A STARS model that never saw ETH/UCY data, with RFT, simulates whole ETH/UCY crowds jointly as accurately as CV up to 8 s, beats CV at 12 s, and has far fewer contacts.**
   - Accuracy: A+RFT − CV is n.s. / n.s. / −0.081 m at 4.8 / 8 / 12 s.
   - Contacts: −7.5 points < 0.2 m and −11.3 points < 0.4 m.
   - Source: FINAL/tables.md:69. Values: FINAL/tables.md:18 (0.496 / 0.882 / 1.347 m).
2. **With the CV blend, STARS + RFT is the only non-privileged configuration better than CV at all three horizons, in every seed.**
   - A+RFT + blend − CV: −0.017 / −0.040 / −0.076 m (FINAL/tables.md:71).
   - B+RFT + blend − CV: −0.027 / −0.032 / −0.030 m (FINAL/tables.md:85).
   - The gain is small (0.02–0.08 m). Contacts stay CV-like: 23–27% < 0.4 m (FINAL/tables.md:19,29).
3. **The soft ORCA filter gives realistic proximity at no accuracy cost.**
   - A+RFT + soft − A+RFT: ADE n.s. at every horizon (FINAL/tables.md:79).
   - Contacts < 0.4 m: 16.9% against 15.6% real (FINAL/tables.md:21, 7).
   - W1 of the NN distance is 0.034, the best non-ensemble value (FINAL/tables.md:21).
   - Caveat: it removes **all** contacts < 0.2 m, against 1.2% real (FINAL/README.md:163).
4. **Closed-loop rollout fine-tuning (RFT) is necessary for closed-loop use.**
   - A+RFT − A: −0.056 / −0.106 / −0.132 m (FINAL/tables.md:70).
   - B+RFT − B: −0.192 / −0.493 / −0.944 m (FINAL/tables.md:84).
   - B+RFT removes the closed-loop speed-up of B: mean speed 0.53 vs 0.67 m/s, real 0.47 (FINAL/README.md:112).
5. **Open-loop LOSO fine-tuning alone makes the simulator worse.**
   - STARS B (no RFT): 0.685±0.048 / 1.452±0.132 / 2.550±0.270 m, against A's 0.553±0.006 / 0.988±0.019 / 1.479±0.022 (FINAL/tables.md:23, 13).
   - These are 3-seed means, **not paired**. With seed 1, the rollout CIs do not overlap (PROT/README.md, closed-loop table).
   - Mechanism: speed-up to 0.706 vs 0.466 m/s (PROT/README.md:202).
6. **Physics crowd models need the oracle goal to be competitive.**
   - SFM and ORCA with a CV goal are worse than CV at every horizon (HYB/README.md:223).
   - ORCA, CV goal − CV: +0.070 / +0.086 / +0.057 m (HYB/README.md:146).
   - Removing the oracle goal costs them +0.19 / +0.25 m at 12 s (HYB/README.md:224).
   - The hard-ORCA comparison holds in every seed (deterministic baseline).
7. **Sampled STARS rolls out better than deterministic STARS** (both + RFT):
   - CVAE KL 0.03: −0.042 / −0.075 m at 4.8 / 8 s, 3/3 seeds (DIV/README.md:80).
   - Deep ensemble: −0.029 / −0.061 m (DIV/README.md:81).
   - At 12 s the seeds disagree, so no claim there (DIV/README.md:83).
8. **Rollout diversity is controllable.** The deep ensemble (M = 5) + RFT gives 0.68 m of rollout diversity at 8 s, and 0.81 m with the soft filter. A+RFT gives 0.16 m (FINAL/tables.md:36, 39, 18).
   - Cost of the ensemble vs CV: +0.023 / +0.077 / +0.178 m (FINAL/tables.md:151).

### Comparison with published forecasters (open loop, ETH/UCY LOSO)

9. **On the simulator-relevant metric, STARS B has lower single-sample ADE than every official learned baseline.**
   - B − SocialVAE (the best of them): −0.079 m [−0.107, −0.048] at 4.8 s (PROT/README.md:99; PROT/two_stage_paired.csv:10).
   - Its collision rate is lower: 5.5% vs 7.4–10.3% (PROT/primary.csv rows 6, 4, 23–26).
10. **On best-of-20 there is no significant difference from SocialVAE, AgentFormer or MoFlow** (PROT/README.md:141; PROT/ci_paired.csv).
    - On scene-level best-of-20 (minJointADE), B is better than every baseline (PROT/README.md:144).
11. **Zero-shot transfer works.** A (no ETH/UCY data) is level with B on single-sample ADE at 4.8 s: 0.581±0.008 vs 0.574±0.006 (PROT/primary.csv rows 14, 6).
    - B − A is n.s. (PROT/two_stage_paired.csv:6).
    - A's minADE20 is 0.255, the same as SocialVAE's 0.251 (PROT/ci.csv:8, 2).
12. **Learned baselines rolled out in closed loop drift more than STARS and CV** (point estimates, n = 1, separate harness).
    - At 8 s: SocialVAE 1.17, Trajectron++ 1.29, AgentFormer 1.37, MoFlow 1.85, Social-GAN 1.96 m.
    - Older STARS without ETH/UCY: 0.99 m. CV: 0.94 m.
    - Source: BENCH/closed_loop_metrics.csv. **Descriptive only; no CI.**

### P2: design space

13. **Pretraining on other crowd datasets helps.** B − LOSO from scratch: −0.072 m [−0.094, −0.043] (PROT/two_stage.md:70).
    - The CI pools seeds and the seeds are not matched, so state it as "pooled CI".
14. **Self-supervised (SSL) pretraining does not improve single-sample accuracy.**
    - A' − A at 4.8 s: n.s. (seeds disagree; PROT/two_stage.md:48).
    - B' − B: n.s. (PROT/two_stage.md:56).
    - L5 vs L5 from scratch: n.s. by seed std (ABL/README.md:59–60).
    - The only seed-consistent gains are small: 1.2 s ADE −0.004 m and KDE NLL −0.67 nats, zero-shot (PROT/two_stage.md:45, 51).
15. **Fine-tune the encoder, do not freeze it.**
    - A' frozen − A: +0.050 [+0.043, +0.056], n = 1 (PROT/two_stage.md:65).
    - Ladder L5 vs L4: 0.518 vs 0.568 (ABL/README.md:58–59; seed-std criterion, no paired CI).
16. **Node motion features help once the encoder is fine-tuned.** Removing them: +0.018 [+0.011, +0.024], seeds +0.014 / +0.021 / +0.017 (DIV/README.md:111).
17. **The GRU decoder is not better than STARS's linear head.** Linear − GRU: +0.006 [−0.000, +0.011], n.s. (DIV/README.md:109). The original head stays, by the design rule.
18. **Diversity mechanisms trade open-loop accuracy for calibration, except the deep ensemble.**
    - Ensemble − deterministic: n.s. (−0.001) (DIV/README.md:26).
    - Multi-hypothesis: +0.054 (DIV/README.md:28).
    - CVAE KL 0.08: +0.114 (DIV/README.md:29).
    - CVAE KL 0.03: +0.158, but with the best KDE NLL (1.83) (DIV/README.md:30).
    - MoE: +0.005, worse (DIV/README.md:27).
    - All 3/3 seeds.
19. **Hard collision filters over-avoid.**
    - A+RFT + hard ORCA − A+RFT: +0.015 / +0.020 m ADE (FINAL/tables.md:76).
    - Contacts < 0.4 m: 0.3% vs 15.6% real (FINAL/tables.md:20).
    - SFM-based executors cost +0.05 to +0.11 m (HYB/README.md:133–134).

## Claims we cannot (yet) make

- **Anything on held-out indoor data (STEPS) in closed loop.** No such run exists.
  - Table 4 has only in-domain, open-loop numbers, with n = 1 for the older ATC-trained models.
  - The current A / B / RFT models were never evaluated on the STEPS test split.
- **Robot / navigation results.** None are in scope or in these sources.
- **"STARS beats constant velocity" in open loop on the primary metric.** It does not:
  - B − CV single-sample ADE is +0.043 [+0.026, +0.064] (PROT/README.md:101).
  - Only B's *most-likely* prediction is lower than CV (0.455 vs 0.534). That is a 5-fold point comparison; no paired CI is quoted (PROT/README.md:103).
- **"STARS alone (without the CV blend) beats CV in closed loop at 4.8 / 8 s."** A+RFT is n.s. there, and B+RFT is worse at 8 / 12 s (FINAL/tables.md:69, 83).
- **Any non-privileged configuration matching ORCA†'s 12 s ADE** (1.235 vs ≥ 1.347 m; FINAL/README.md:232).
- **A realistic < 0.2 m contact rate.**
  - Raw STARS is too high: 7–15%.
  - Every filtered row is 0%.
  - Real is 1.2%.
- **Goal-conditioned STARS† (0.486 / 0.870 / 1.281) as the main result.** It is:
  - privileged (oracle goal);
  - n = 1;
  - trained with ATC under the older 5-dataset recipe;
  - not part of the 3-seed study.

  The 12 s value is 1.2815 in `aggregate.csv`: 1.281 at 3 dp, not 1.282 as in the draft and in `ethucy_2026-11-05_noethucy/README.md`. If the draft keeps the row, label it †, n = 1, and give its training data.
- **A+RFT vs B+RFT.** They were never paired (FINAL/README.md:236).
- **Open-loop effects of RFT with uncertainty.** Seed 1 only (FINAL/README.md:235).
- **Calibrated distributions.** STARS's KDE NLL at 4.8 s is 3.74–7.15 for the pretrained rows (2.62 from scratch), against 1.05–1.46 for MoFlow / AgentFormer / SocialVAE (Table 3).
  - CVAE KL 0.03 reaches 1.83, but under a different KDE jitter (1e-6 vs 1e-8) and at +0.16 m single-sample ADE.
- **Learned published baselines in the main simulator, with CIs.** Only the Table 1b harness has them: n = 1, 2 rollouts, older STARS rows.
- **Ladder-based design claims under the paired-CI rule** (L1–L7). The ladder has no paired CIs, so its verdicts are provisional.
- **Diffusion decoders are worse on the current base.** The evidence is STEPS-only and n = 1.
- **MoE or bagging help.** MoE is worse; bagging is n = 1.
- **Any result from `stars_improved`, `stars_pooled` or `stars_rft`** (e.g. "RFT beats CV and ORCA at 4.8 / 8 s", `stars-rollout-ft/results/stars_rollout_ft_2026-11-18/README.md`). Those models trained on hotel, univ and zara1 (**leakage**) and on ATC.
- **Wording.** Do not call any of this "counterfactual". Say "joint multi-agent trajectory forecasting" (open loop) and "closed-loop crowd simulation" (closed loop).
