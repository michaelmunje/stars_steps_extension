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
"""
from __future__ import annotations

import torch

from baselines.stars_ma_batch import graph_batch_from_padded
from baselines.stars_ma_graph import to_scene
from simplenavsim.core.state import PedestrianState
from simplenavsim.pedestrians.scene_noise import SceneNoise
from simplenavsim.pedestrians.stars_crowd import StarsCrowdModel

SLOTS = 64            # agent slots in the per-scene noise bank; the robot uses the last one


def reference_end(batch, last) -> torch.Tensor:
    return torch.gather(batch.ped_ref, 2, last.clamp(min=0)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]


def reference_start(batch, first) -> torch.Tensor:
    return torch.gather(batch.ped_ref, 2, first.clamp(max=batch.steps - 1)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]


class StreamCrowdModel(StarsCrowdModel):
    name = "stream_crowd"

    def __init__(self, checkpoint, *, device: str = "cpu", include_robot: bool = True, seed: int = 0,
                 amp: bool = False, intent_correlation: float = 0.8, arrival_distance: float = 0.3,
                 max_overrun: float = 10.0, replan_every: int = 4, always_social: bool = False,
                 speed_patience: int | None = None) -> None:
        super().__init__(checkpoint, device=device, replan_every=replan_every, include_robot=include_robot,
                         seed=seed, amp=amp, intent_correlation=intent_correlation)
        # decoder bug fix (model-fixes 3c1cf5b): run the social layer even when the whole batch has no edge
        self.model.decoder.always_social = bool(always_social)
        # delayed preferred-speed adapter (realism/speed_adapter.py, model-fixes; "sp10" = patience 10): None = off
        self.speed_patience = speed_patience
        self.zero_edge_calls, self.calls = 0, 0   # decoder calls whose whole batch had no edge (the bug's trigger)
        # goal-free checkpoint (e.g. ep_rft_ts_s1): no node gets a goal input (the robot included); everything
        # else (latent noise, hand-over, leaving rule) is identical
        self.goal_input = bool(self.model.decoder_recipe.get("goal"))
        self.arrival_distance, self.max_overrun = float(arrival_distance), float(max_overrun)

    def reset(self, batch):
        state = super().reset(batch)
        B, P = batch.ped_mask.shape
        if P + 1 > SLOTS:
            raise ValueError(f"{P} pedestrians exceed the noise bank ({SLOTS - 1})")
        latent = max(1, self.model.latent_dim)
        rounds = batch.steps // self.replan_every + 2
        self.noise = SceneNoise(rounds, SLOTS, (latent,), salt=self.seed)
        table, rows = self.noise.bank(batch.names, batch.ped_ref.device)
        slots = torch.cat([torch.arange(P, device=table.device), torch.tensor([SLOTS - 1], device=table.device)])
        self.innovations = table[:, :, slots][rows]                                  # [B, R, P + 1, latent]
        self.eps = self.innovations[:, 0].clone()
        self.round = 0
        self.eligible = torch.zeros(B, P, dtype=torch.bool, device=batch.ped_ref.device)
        self.goal = reference_end(batch, self.last)
        self.stationary = torch.linalg.norm(self.goal - reference_start(batch, self.first), dim=-1) < self.arrival_distance
        if self.speed_patience is not None:
            dev = batch.ped_ref.device
            self.pref_sum = torch.zeros(B, P, dtype=torch.float64, device=dev)
            self.pref_n = torch.zeros(B, P, dtype=torch.float64, device=dev)
            self.slow = torch.zeros(B, P, dtype=torch.long, device=dev)
            self.round_pos = None
        return state

    def _adapt(self, state, target):
        """``speed_adapter.adapt`` on this re-forecast: preferred speed = mean speed of the pedestrian's walking
        0.4 s steps so far (reference warm-up and executed steps alike, from its realised positions)."""
        from simplenavsim.realism.speed_adapter import WALK, adapt

        pos, act = state.pos.double(), state.active
        if self.round_pos is not None:
            prev, prev_act = self.round_pos
            sp = torch.linalg.norm(pos - prev, dim=-1) / (self.replan_every * self.dt_sim)
            ok = act & prev_act & (sp > WALK)
            self.pref_sum += torch.where(ok, sp, torch.zeros_like(sp))
            self.pref_n += ok.double()
        self.round_pos = (pos.clone(), act.clone())
        pref = torch.where(self.pref_n > 0, self.pref_sum / self.pref_n.clamp(min=1), torch.zeros_like(self.pref_sum))
        driven = act & self.eligible_next
        new, fire = adapt(pos, target.double(), self.goal.double(), pref, driven, dt=self.replan_every * self.dt_sim,
                          slow=self.slow, patience=self.speed_patience)
        self.fired = getattr(self, "fired", 0) + int(fire.sum())
        return new.to(target.dtype)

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
        graph = graph_batch_from_padded(take(xy.float()), take(valid), packed, dt=self.dt_model, knn=self.knn,
                                        radius=self.radius, prediction_steps=self.model.prediction_steps,
                                        goal=take(goal.float()) if self.goal_input else None)
        self.calls += 1
        self.zero_edge_calls += int(graph.edge_index.numel() == 0)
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
        overrun = state.active & ((k - self.last) * batch.dt > self.max_overrun)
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
            if self.speed_patience is not None:
                self.dt_sim = batch.dt
                self.eligible_next = state.active & ~warm
                self.target = self._adapt(state, self.target)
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
