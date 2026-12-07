# STREAM† weaknesses, likely causes, simplest fixes (2026-12-07)

Rule: the current STREAM† (`ep_rft_tsg_s*`) is the default. A fix is adopted only if it shows a clear, seed-consistent gain without hurting ADE, and changes are tested one at a time. Cheapest first. Re-run the same scorecard after every change (a continual loop, not a one-off).

## Scorecard (run on every candidate checkpoint)
Held-out ETH/UCY (549) + STEPS (600), closed loop, no filter, 3 seeds × 5 rollouts:
- ADE at 4.8/8/12 s;
- overlap < 0.2 m and close pass < 0.4 m;
- mean-speed ratio and speed W1;
- NN-distance W1;
- goal reached; freezing/stall;
- spread across rollout seeds (vs. real variability);
- walking-group cohesion (pairs walking together in the observation that stay < 1.5 m);
- wall crossings + obstacle probe (STEPS, floor-plan models);
- D1 controlled-agent responsiveness once available.

## Weaknesses

| # | Weakness (evidence) | Likely cause | Simplest fix | Experiment |
|---|---|---|---|---|
| W1 | Too many overlaps without a filter. ETH/UCY STREAM† 8.0% < 0.2 m vs real 1.2%. Close passes 20.2 vs 15.6%. Goal-free is lower (6.1%). | The L2/displacement losses never penalise overlaps. Per-agent latents are sampled independently, so two agents can pick incompatible passing sides. | Add a pairwise overlap hinge to the RFT loss: penalise executed pairs closer than ~0.3 m, excluding observed walking groups. Weights {0.1, 1}. | First diagnose: are overlaps mostly head-on symmetric, groups, or dense crowds? Then RFT + hinge vs. control (same RFT, no hinge). |
| W2 | Walks too slowly (below recorded speed on ETH/UCY and STEPS). A progress-weight-3 variant recovered only about ¼ of the gap. | Regression to the mean under uncertainty: averaging over possible futures shrinks displacements. The latent carries too little of the uncertainty. | (a) Lower the KL weight or raise latent use, so uncertainty goes into z, not shrinkage. (b) A speed-distribution matching term (W1 or moment match on executed speeds) in RFT. | Diagnose the speed ratio vs. horizon and vs. how much the model uses z. Then a KL sweep and the speed term, each against the control. |
| W3 | Freezing and stalls (STREAM† about 10% vs. real ~0). Goal reached 85% / 74%. | Dense deadlocks and symmetric standoffs; near-goal hovering. | Diagnose first. Likely covered by W1/W2. If not, an AR(1) latent ρ sweep and a stall penalty in RFT. | Classify freezing cases by density and goal distance. |
| W4 | Can't route around walls. Floor-plan model, probe: wall crossings drop 45 → 27%, but goal reached only 19%. | The goal input is a straight-line target, and the 8 m patch is too local to plan a route. | **No retraining:** feed the next waypoint of a geodesic (A*) path on the floor plan, about 3–5 m ahead, as the goal. The model is already goal-conditioned. | Obstacle probe and STEPS: direct goal vs. waypoint goal, with and without the map, ± WallConstraint. |
| W5 | Less diversity after RFT (SocialVAE: minADE20 0.25 → 0.37 after RFT; STREAM likely similar). Simulators need realistic variability. | RFT on mean L2 rewards a single trajectory. | Measure first. If confirmed, best-of-K RFT (loss on the best of K = 2–4 rollouts) or keep the KL term at pretraining strength. | Spread across rollout seeds vs. real; minADE20 before and after RFT. |
| W6 | The paper's open-loop table uses a different checkpoint (no SSL, no RFT). | Historical. | Evaluate the final STREAM† in open loop (ADE_ML, minADE20). | Cheap; report one model everywhere if it holds up. |
| W7 | Robot treated as a pedestrian; reaction lag up to 0.4 s. | Human-only data at 0.4 s. | Handled by D2 (robot node type + PeRoI fine-tuning). A finer step needs re-sampled data; defer. | D2. |
| W8 | Goals come from oracle endpoints; goal-free is much worse. | No goal model. | Goals sampled from empirical exit/destination distributions per site (D5). | D5 long episodes. |

Order: W6 and the diagnoses (cheap) → W4 (no training) → W1 → W2 → W5 → combine winners → re-run the scorecard, D1 and D2 on the combined model.
