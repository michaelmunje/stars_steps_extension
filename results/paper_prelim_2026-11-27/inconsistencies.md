# Inconsistencies between sources, and the choice made here

Paths are relative to `/scratch/09865/mmunje/`.

## Numbers that differ between files

1. **Goal-conditioned STARS† at 12 s: 1.282 or 1.281.**
   - `stars-forecasting/results/ethucy_2026-11-05_noethucy/README.md:53` and the paper draft print 1.282.
   - `stars-improve/results/ethucy_2026-11-16_improved/metrics/aggregate.csv:4611` holds 1.2814838.
   - `report.md` prints 1.281 (micro ADE table).
   - **Used: 1.281** (from the CSV). 4.8 s (0.486) and 8 s (0.870) agree everywhere.
2. **Closed-loop STARS A / B / A+RFT / B+RFT exist in two versions.**
   - `ethucy_protocol_2026-11-18/README.md` (and the copy of `ethucy_2026-11-16_improved` in that branch) has pretraining **seed 1 only, with 4x rollout oversampling**:
     - A 0.559 / 1.005 / 1.501;
     - A+RFT 0.492 / 0.876 / 1.336;
     - contact < 0.2 m for A: 4.5%.
   - `stars_final_2026-11-24` has **3 seeds without oversampling**:
     - A 0.553±0.006 / 0.988±0.019 / 1.479±0.022;
     - A+RFT 0.496±0.007 / 0.882±0.008 / 1.347±0.009.
   - `stars_hybrid_2026-11-23` has an intermediate seed-1-only RFT, no oversampling (A+RFT 0.492 / 0.876 / 1.336, contacts 6.6 / 17.1%).
   - **Used: stars_final (3 seeds, no oversampling)** everywhere in Table 1.
   - The hybrid README's statement that "RFT rows exist for seed 1 only" is superseded by stars_final.
3. **KDE NLL jitter.**
   - `ethucy_protocol` uses +1e-8 m² on the KDE covariance; `stars_diversity` uses +1e-6 m².
   - The same B' model reads 3.74 (protocol) and 3.39 (diversity, no oversampling).
   - **Used:** protocol values in Table 3. Diversity NLLs are used only for within-study comparisons in Table 2.
   - The diversity README compares its CVAE-0.03 NLL (1.8) with the baselines' 1.0–1.5, which come from the 1e-8 setting. That cross-setting comparison is not repeated here.
   - The ablation ladder's NLLs come from `ablation_report.kde_nll`, the function the diversity study cites with +1e-6. Its README does not state the jitter, so whether the ladder used 1e-6 is unverified.
4. **Seed sets for A and B.**
   - `ethucy_protocol/README.md` reports A and B over 4 seeds (42, 1, 2, 3): A 0.581±0.008, NLL 5.76±0.30; B 0.574±0.006, NLL 4.16±0.70.
   - `two_stage.md` and `stars_hybrid` open-loop use seeds 1–3: A 0.581±0.010, NLL 5.72±0.35; B 0.577±0.003, NLL 3.92±0.62.
   - Paired CIs in `two_stage_paired.csv` use seeds 1–3. `ci_paired.csv` uses the 4-seed rows: B − SocialVAE mean-over-samples ADE −0.0817 there, vs −0.079 in `two_stage_paired.csv`.
   - **Used:** 4-seed rows for the Table 3 values, and `two_stage_paired.csv` for the paired claims.
5. **CV in the two closed-loop harnesses.**
   - The realism simulator (Table 1) gives CV 0.497 / 0.907 / 1.428.
   - `forecast_bench/closed_loop.py` (Table 1b) gives 0.503 / 0.935 / 1.468: different windows, scoring and rollout count.
   - The two tables must not be compared with each other.
6. **Contact / collision definitions differ.**
   - Realism simulator: share of scored agents within 0.2 / 0.4 m of another at some step, groups excluded. Real: 1.2 / 15.6% at 8 s.
   - Open-loop protocol "collisions": (agent, sample) pairs within 0.2 m of another same-sample prediction, groups not excluded. GT 0.5%.
   - Benchmark headline "contact": the same, but groups excluded. GT 0.2% / 3.3%.
   - Table 1b "agents in collision": within 0.4 m, groups not excluded. GT 0.267 at 8 s.
   - The `stars_improve_2026-11-15` "close pairs" are a share of agent *pairs*. GT 0.020 / 0.073%.
   - Each table states its definition.

## Different bases or recipes behind the "same" STARS

7. **The goal-conditioned / no-ETH/UCY models** (`cvae_noethucy_{goal,nogoal}`, used for the draft's 0.486 / 0.870 / 1.282, for Table 1b's STARS rows and for Table 4):
   - trained on 5 datasets **including ATC** (ATC is now dropped);
   - scratch encoder, older pooled recipe, seed 42, n = 1.
   - The current A/B models are trained on 4 datasets without ATC: CVAE KL 0.0799, 60 epochs, seeds 42 / 1 / 2 / 3.
8. **The design studies use different bases.**
   - Ablation ladder: decoder trained on ETH/UCY LOSO data only, from a frozen or fine-tuned SSL encoder. CVAE KL 0.5 (selected on single-sample ADE).
   - Protocol (A, A', B, B'): 4-dataset pretraining, 60 epochs, KL 0.0799. LOSO configs were selected on val **minADE20**.
   - Diversity: B' with a **20-epoch** stage A (not 60), KL warm-up, selection on val **single-sample ADE**, and fixed (not re-swept) LOSO configs.
     - Its schedule control is CVAE KL 0.08 at 20 epochs, seed 1: 0.586 vs 0.576.
     - Its "deterministic base" (0.463) is therefore not the ladder's L5 (0.518).
   - Diffusion decoders: STEPS-only base (`cvae_kl01_finetune` lineage), n = 1.
   - Table 2 compares deltas only within a study.
9. **The original STARS's place in the recipe.**
   - The ladder starts from the unmodified upstream encoder (L0).
   - The protocol's A/B start from a scratch encoder (end to end); A'/B' start from the SSL encoder.
   - The "final" closed-loop rows (A+RFT, B+RFT) are end-to-end models, not SSL-initialised. Only the ensemble rows use the SSL encoder (diversity pipeline).
10. **Verdict criteria differ.**
    - Ladder: a difference must exceed both rungs' seed sd; no paired CI.
    - Protocol, diversity: pooled paired CI plus seed sign agreement.
    - stars_final, stars_hybrid: the CI must exclude 0 in each of the 3 seeds.
    - Table 2 labels which criterion each row used.

## Stale or contradictory statements in the sources

11. `forecasting_2026-11-19_ethucy_protocol/report.md` (headline, closed-loop bullet) says "MoFlow's closed loop is still running (pending row)". `closed_loop_metrics.csv` contains the MoFlow rows (lines 17–21). The sentence is stale.
12. `stars-rollout-ft/results/stars_rollout_ft_2026-11-18/README.md` headlines "RFT beats CV at every horizon (0.443 / 0.809 / 1.263)". That model (`si_final_base_s2` + RFT) is `stars_improved`:
    - trained on 7 datasets including hotel, univ, zara1 (ETH/UCY test scenes) and ATC (**leakage**);
    - evaluated with one rollout.

    It must not be used as a held-out result. The leak-free 3-seed equivalent is A+RFT in Table 1.
13. `stars_hybrid_2026-11-23/README.md` (conclusion 7) says A+RFT + blend and B+RFT + blend need RFT seeds 2–3 to confirm. They are confirmed in `stars_final` (all 3 seeds).
14. The `forecasting_2026-11-16_89f5e72` benchmark (`stars-forecast-benchmark`) is the earlier version of `forecasting_2026-11-19_ethucy_protocol`. Its closed-loop CSV equals the later one on method / horizon / ADE / FDE (checked with `diff`). **Used:** the 11-19 version, which adds the A/B/A'/B'/RFT rows.
15. Two benchmark rows are unlabelled in the report tables: `ep_zs_tsf_mode` and `ep_zs_tsf_os4` (BENCH report, accuracy and realism tables). They are A' with a frozen encoder (seed 1), per `two_stage.md`.

## Leakage summary (rows never used as held-out results)

- `stars_pooled` (6 datasets), `stars_improved`, `stars_improved_social`, `stars_rft`, `stars_rft_social`: trained on hotel, zara1 and students001 (univ), and selected on students003. Only eth and zara2 are clean for them.
- Rows in this package that use them are marked [LEAK]: Table 3 last row and three appendix rows.
- Not leakage, but worth stating in the paper: the executor and physics parameters (CV-blend weight, soft-ORCA radius / gap, SFM / ORCA constants) were tuned on the ETH/UCY *calibration* recordings (crowds_zara03, arxiepiskopi1, uni_examples). These are never test scenes, but they are ETH/UCY data. Zero-shot A + executor rows are therefore "no ETH/UCY training data, executor tuned on 152 ETH/UCY calibration windows".
