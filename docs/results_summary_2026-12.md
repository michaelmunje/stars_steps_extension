# STREAM: results summary, Dec 7–10 2026

All numbers come from the per-direction READMEs linked below; each branch is pushed to `release`. Claims use the project rule: the 95 % paired block-bootstrap CI excludes 0 with the same sign in all 3 training seeds. Model weights and how to load them: [docs/stream_models.md](stream_models.md).

## Model lineup

| Use | Model | Weights |
|---|---|---|
| Forecasting benchmarks | **v2** = STREAM† + pedestrian overlap hinge | weights-v3 |
| Human-crowd simulation | **STREAM-rf** + delayed speed adapter (sp10) | weights-v4 |
| Simulation with a robot | **STREAM-rfmix-ro30** + sp10 | weights-v6 |

All three must run with `decoder.always_social = True`. This fixes a bug where the decoder skipped its social layer for edge-less batches (D7, round 7).

## Findings

**Reactivity**
- **Controlled human agent (D1, `controlled-agent`).**
  - Seeing the agent lowers the 8 s ADE of pedestrians within 1 m by 7.6 % (ETH/UCY) and 18 % (STEPS), and only for those pedestrians.
  - SocialVAE with rollout fine-tuning shows the same effect.
  - STREAM under-reacts to abrupt moves. v2 adds +8 to +12 pp reaction.
- **Moving robot, zero-shot (D9, `thor-magni`).** Pedestrians near the robot keep +0.07 to +0.09 m more distance and overlap less (22 → 14 %), against the blind, mirrored and time-shifted controls. This is real but too weak (real overlap is 0.6 %).
- **Moving robot, fine-tuned (D9).**
  - 32 min of moving-robot data: ADE 0.863 → 0.699, minimum distance to the robot matches real (1.41 m), and the response is tied to the robot's true position.
  - Training from scratch on the same data learns no response.
  - Naive fine-tuning forgets human-only crowds (ETH/UCY ADE 0.71 → 1.44). A 1:1 mix with human data removes most of the forgetting.
- **PeRoI (D2, `peroi`).**
  - Stationary robots stand at one spot, so the fine-tuned "robot effect" there is a landmark effect (phantom-node test).
  - Pretraining saves 2–3× robot data (ADE 0.94 → 0.61 at 100 %).
  - The lone-pedestrian findings in D2 were caused by the decoder bug and have been corrected.

**Crowd realism (D7, `model-fixes`; D5, `long-episodes`)**
- **v2 overlap hinge:** overlaps 8.0 → 4.2 %, close passes 20.2 → 15.2 % (real 15.6 %), ADE unchanged.
- **STREAM-rf + sp10:**
  - realistic speed (1.05× / 1.10×), freezing about 2 %, rollout spread 2.6× higher;
  - long episodes: 25.6 % stalled (real 23 %), 14.5 s stall bouts (real 14.4 s);
  - cost: +5 % ETH/UCY ADE, +15 % STEPS ADE.
- **Lone pedestrians:** the slowdown was the decoder bug. With `always_social`, STREAM has the lowest lone-agent ADE, below CV, SFM and ORCA.
- **Not adopted:**
  - speed or energy terms alone (ADE cost; rf combines them);
  - data reweighting;
  - longer-history features;
  - strong robot-overlap penalties (they overshoot).

**Data (D4, `data-scaling`)**
- ETH/UCY 8 s ADE improves from 0.959 to 0.708 (−26 %) between 2.9 h and 219 h of data, and saturates around 100 h.
- Dataset diversity beats more STEPS-only hours.

**Physical environment (D8, `obstacle-maps`; floor plan)**
- A "where people don't walk" map matches the floor plan as a training input: wall crossings drop and ADE is unchanged.
- It closes doorways that are outside the camera view.
- Furniture moves daily, but maps built only from recent data are worse.

**Robot policies (D3, `policy-v2`; D5b/c, `long-episodes`)**
- Easy scenes saturate at 98–99 % success.
- On hard and recorded scenes, STREAM-trained policies are best or tied-best on held-out crowds and tie Replay-trained policies.
- Hard atrium (D5c): hard-mix training helps STREAM-trained policies (J +0.03 to +0.05) but not Replay-trained ones. Against Replay-trained policies, STREAM-trained ones succeed more often (+1.6 to +2.5 pp), collide less with recorded people, and tie on J.
- D3b (improved simulators as training crowds): no transfer gain; STREAM-rf-trained ties Replay-trained, STREAM-rfmix-ro30-trained is worse (slower, more collisions). Better crowd realism did not translate into better policies in this matrix.

- **Charging robot in the simulator (D9 follow-up 6):** when a robot drives straight at people at 0.8 m/s without avoiding them, STREAM-family crowds barely yield: 36–37 % of episodes end in contact, against 39 % for non-reactive Replay, 17 % for SFM and 4 % for ORCA. This matches the D1 finding that STREAM under-reacts to abrupt moves. The likely cause is that the human data shows mutual avoidance, so the model expects the other agent to give way. D7 round 9 (25 % non-reactive agents in rollout fine-tuning): reactions increase (+3 to +13 pp, larger swerves) but the contact rate with the charging robot is unchanged (~38 %). Human data has no large, early evasive manoeuvres. Options are robot data with non-yielding robots, or a test-time safety layer. A robot-only ORCA safety layer (D7 round 10, triggers 0.55 m and 1.0 m) did not reduce contacts either (39 %). Re-planning every 0.4 s with a capped speed leaves too little room to react at 0.8 m/s.

## Open items
- **Long episodes:** nearest-neighbour spacing and the roughly 13 % over-speed of rf + sp10 remain.
- **Robot data:** zero-shot response to a robot is weak, and only one robot or lab has been tested. Getting the full PeRoI dataset needs a request to its authors (the user's action).
- **Human preference study:** labels are still pending (the user's action).
