"""STREAM† crowd: the goal-conditioned, rollout-fine-tuned STARS forecaster moves the pedestrians.

A goal-free checkpoint (``ep_rft_ts_s*``, "STREAM goal-free") runs the same loop with no goal input for any node;
pedestrians still leave on reaching the end of their reference (simulator bookkeeping, not a model input).

Same closed loop as ``stars_crowd`` (and as ``simplenavsim.realism.sim.Stars``, the paper's STREAM
rollout): every pedestrian follows its reference for 3.2 s (the 8-step history at 0.4 s), then every
0.4 s all model-driven pedestrians are forecast jointly and walk the forecast's first step (spread over
the four 0.1 s simulation steps). Differences from ``stars_crowd``:

* **Goal-conditioned checkpoint** (``decoder_recipe["goal"]``, e.g. ``ep_rft_tsg_s1``): every node reads a
  goal ``(x, y, valid=1)``. A pedestrian's goal is the end of its reference trajectory, the same
  destination ``social_force`` and ``orca`` (goal mode) walk to. The robot is a plain pedestrian node
  (there is no robot node type; zero-shot) with its true motion and its navigation goal as its goal.
* **No soft ORCA filter**: the raw forecast step is executed (the realism code's ``stream_goal_nofilter``);
  as in ``stars_crowd`` a move that would cross a wall slides along it and nobody overlaps the robot.
* **Per-scene latent noise** (``scene_noise``): the CVAE latent ``z = mu + sigma * eps`` uses an AR(1)
  ``eps`` (correlation ``intent_correlation`` per re-forecast, as in the paper rollout) whose innovations
  depend only on the scene, so the robot-absent counterfactual sees the same draws.
* No ``robot_influence`` (the second, robot-free forecast), which only the old objective used.
* Each 0.1 s step covers 1 / (steps left) of the remaining way to the forecast position (equal steps; a
  pedestrian handed over from its reference at a re-forecast starts from where it is). The hand-over happens
  at the first re-forecast after the 3.2 s warm-up.
* Pedestrians leave on arrival (within ``arrival_distance`` of a goal that is not their start, as in
  ``social_force``) or ``max_overrun`` seconds after their reference ends.

**Floor-plan checkpoint** (``decoder_recipe["map"]``, e.g. ``fp_rft_map_s1``): the model reads an egocentric
8 x 8 m occupancy patch of the aligned GDC floor plan (``baselines.floorplan``, ``baselines.walkmap``). The plan
bank (``map_bank``, default ``experiments/floorplan/plan_bank.pt``) is attached to the model and every node,
the robot included, gets the map reference ``(batch.map_id, 0, 0, 0)``: positions are already in the STEPS frame
(``atrium`` scenes set ``map_id = 0``), exactly as ``simplenavsim.realism.sim.Stars._rollout`` passes ``x["map_id"]``.
Scenes without a map (``map_id = -1``, every non-atrium kind) give an all-free patch. Walls also enter as the
scene's segments, so the slide-along guard and the robot see them.
"""
from __future__ import annotations

import torch

from baselines.stars_ma_batch import graph_batch_from_padded
from baselines.stars_ma_graph import to_scene
from simplenavsim.core.state import PedestrianState
from simplenavsim.pedestrians.scene_noise import SceneNoise
from simplenavsim.pedestrians.stars_crowd import StarsCrowdModel

SLOTS = 64            # agent slots in the per-scene noise bank; the robot uses the last one (``slots`` overrides:
                      # long atrium episodes have hundreds of pedestrians; the draws then differ from SLOTS = 64)


def reference_end(batch, last) -> torch.Tensor:
    return torch.gather(batch.ped_ref, 2, last.clamp(min=0)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]


def reference_start(batch, first) -> torch.Tensor:
    return torch.gather(batch.ped_ref, 2, first.clamp(max=batch.steps - 1)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]


class StreamCrowdModel(StarsCrowdModel):
    name = "stream_crowd"

    def __init__(self, checkpoint, *, device: str = "cpu", include_robot: bool = True, seed: int = 0,
                 amp: bool = False, intent_correlation: float = 0.8, arrival_distance: float = 0.3,
                 max_overrun: float = 10.0, replan_every: int = 4, slots: int = SLOTS,
                 map_bank: str | None = None, stationary_overrun: float | None = None) -> None:
        super().__init__(checkpoint, device=device, replan_every=replan_every, include_robot=include_robot,
                         seed=seed, amp=amp, intent_correlation=intent_correlation)
        # goal-free checkpoint (e.g. ep_rft_ts_s1): no node gets a goal input (the robot included); everything
        # else (latent noise, hand-over, leaving rule) is identical
        self.goal_input = bool(self.model.decoder_recipe.get("goal"))
        self.arrival_distance, self.max_overrun = float(arrival_distance), float(max_overrun)
        self.slots = int(slots)
        # standing pedestrians (goal = start) never arrive; they leave this long after their reference ends
        # (None: ``max_overrun``; long atrium episodes use 0 so recorded dwell times are kept)
        self.stationary_overrun = self.max_overrun if stationary_overrun is None else float(stationary_overrun)
        self.map_input = bool(self.model.decoder_recipe.get("map"))
        if self.map_input:
            from pathlib import Path

            from baselines import floorplan as FP
            from baselines.walkmap import MapBank

            path = Path(map_bank) if map_bank else FP.PLAN_BANK
            path = path if path.is_absolute() else FP.ROOT / path
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.model.map_bank = MapBank.from_state(payload["bank"], self.device)

    def reset(self, batch):
        state = super().reset(batch)
        B, P = batch.ped_mask.shape
        if P + 1 > self.slots:
            raise ValueError(f"{P} pedestrians exceed the noise bank ({self.slots - 1}); raise ``slots``")
        latent = max(1, self.model.latent_dim)
        rounds = batch.steps // self.replan_every + 2
        self.noise = SceneNoise(rounds, self.slots, (latent,), salt=self.seed)
        table, rows = self.noise.bank(batch.names, batch.ped_ref.device)
        slots = torch.cat([torch.arange(P, device=table.device), torch.tensor([self.slots - 1], device=table.device)])
        self.innovations = table[:, :, slots][rows]                                  # [B, R, P + 1, latent]
        self.eps = self.innovations[:, 0].clone()
        self.round = 0
        self.eligible = torch.zeros(B, P, dtype=torch.bool, device=batch.ped_ref.device)
        self.goal = reference_end(batch, self.last)
        self.stationary = torch.linalg.norm(self.goal - reference_start(batch, self.first), dim=-1) < self.arrival_distance
        return state

    def _forecast(self, batch, robot, robot_present) -> torch.Tensor:
        self.last_influence = None
        return self._forecast_goal(batch, robot, robot_present)

    def _forecast_goal(self, batch, robot, robot_present):
        B, P = batch.ped_mask.shape
        frames = [self.robot_buffer[max(0, len(self.robot_buffer) - 1 - self.stride * (self.history - 1 - i))]
                  for i in range(self.history)] if self.robot_buffer else [robot.pos] * self.history
        extra_pos = torch.stack(frames, dim=1)
        extra_valid = (robot_present & torch.tensor(self.include_robot, device=robot_present.device))[:, None] \
            .expand(B, self.history).clone()
        xy, valid = self._history(extra_pos, extra_valid)
        goal = torch.cat([self.goal, batch.robot_goal[:, None]], 1)                  # [B, N, 2]
        goal = torch.cat([goal, torch.ones_like(goal[..., :1])], -1)
        node_mask = valid[..., -1] & (valid.sum(-1) >= 2)
        N = node_mask.shape[1]
        out = xy[:, :, -1].clone()
        if not bool(node_mask.any()):
            return out[:, :P]
        dev = self.device
        order = torch.argsort((~node_mask).to(torch.int8), dim=1, stable=True).to(dev)
        take = lambda v: torch.gather(v.to(dev), 1, order.view(B, N, *([1] * (v.dim() - 2))).expand_as(v))
        packed = torch.gather(node_mask.to(dev), 1, order)
        refs = None
        if self.map_input:   # (map id, 0, 0, 0): the graph frame is the scene frame (as sim.Stars._rollout)
            mid = batch.map_id if batch.map_id is not None else torch.full((B,), -1, dtype=torch.long)
            refs = torch.zeros((B, N, 4), dtype=torch.float64, device=dev)
            refs[..., 0] = mid.to(dev, torch.float64)[:, None]
            refs = take(refs)
        graph = graph_batch_from_padded(take(xy.float()), take(valid), packed, dt=self.dt_model, knn=self.knn,
                                        radius=self.radius, prediction_steps=self.model.prediction_steps,
                                        goal=take(goal.float()) if self.goal_input else None, map_ref=refs)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                             enabled=self.amp and dev.type == "cuda"):
            encoded = self.model.encode(graph)
            mu, logvar = self.model.decoder.prior_params(encoded["context"])
            e = take(self.eps.float())[graph.node_mask]
            z = (mu + torch.exp(0.5 * logvar) * e.to(mu.dtype))[None]
            local = self.model.decode(graph, encoded, z)[0].float()
        full = graph.to_padded(to_scene(local, graph.origin, graph.heading))         # [B, N, T, 2] packed order
        unpacked = torch.zeros_like(full).scatter_(1, order[..., None, None].expand_as(full), full)
        out = torch.where(node_mask.to(dev)[..., None], unpacked[:, :, 0], out.to(dev))
        return out[:, :P].to(batch.ped_ref.device)

    def step(self, state, batch, k, robot, robot_radius, robot_present) -> PedestrianState:
        K = batch.steps
        kk = min(k, K - 1)
        spawn = (self.first == k) & batch.ped_mask & ~state.active & ~state.done
        arrived = state.active & ~self.stationary & \
            (torch.linalg.norm(self.goal - state.pos, dim=-1) < self.arrival_distance)
        limit = torch.where(self.stationary, torch.full_like(self.goal[..., 0], self.stationary_overrun),
                            torch.full_like(self.goal[..., 0], self.max_overrun))
        overrun = state.active & ((k - self.last) * batch.dt > limit)
        leave = arrived | overrun
        active = (state.active & ~leave) | spawn
        self.age = torch.where(spawn, torch.zeros_like(self.age), self.age + state.active.long())
        warm = self.age < self.history * self.stride
        self._model_driven = (state.active & ~warm).to(state.pos.dtype)
        if (k - 1) % self.replan_every == 0 or self.plan is None:
            if self.plan is not None:
                self.round += 1
                rho = self.intent_correlation
                fresh = self.innovations[:, min(self.round, self.innovations.shape[1] - 1)]
                self.eps = rho * self.eps + (1.0 - rho * rho) ** 0.5 * fresh
            self.target = self._forecast(batch, robot, robot_present)
            self.eligible = state.active & ~warm       # hand-over from the reference only at a re-forecast
        # each step covers 1 / (steps left) of the remaining way to the forecast position: equal steps, and a
        # pedestrian handed over from its reference mid-interval starts from where it is (no jump)
        self.plan = (self.target - state.pos) / (self.replan_every - (k - 1) % self.replan_every)
        pos, vel = self._move(state, batch, k, kk, warm | ~self.eligible, spawn, active, robot, robot_radius, robot_present)
        self.buffer.append((pos.clone(), active.clone()))
        self.robot_buffer.append(robot.pos.clone())
        keep = (self.history - 1) * self.stride + 1
        self.buffer, self.robot_buffer = self.buffer[-keep:], self.robot_buffer[-keep:]
        return PedestrianState(pos, vel, active, state.done | leave)
