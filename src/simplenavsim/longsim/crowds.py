"""Crowd models for long atrium episodes, all under one pedestrian lifecycle.

Every model gets the same entries, warm-up and exits, so differences come from the motion model only:

* **Entry**: a pedestrian appears where its reference (recorded or re-timed training track) starts.
* **Warm-up**: it follows its reference for its first 3.2 s (STREAM's 8-step history); SFM and ORCA do the same
  here (``WarmupLifecycle``), so they take over from the same recorded state.
* **Exit**: it leaves within 0.3 m of its goal (the reference's end) unless it is a standing pedestrian
  (goal within 0.3 m of its start), or when its reference has ended ``max_overrun`` s ago (10 s; standing
  pedestrians: ``stationary_overrun`` = 0 s, so recorded dwell times are kept).

STREAM keeps its own implementation of this lifecycle (``pedestrians.stream_crowd``). SFM / ORCA (goal mode) only
had the arrival rule; the subclasses here add the warm-up and the time-out. ``replay`` replays the references.
"""
from __future__ import annotations

import torch

from simplenavsim.core.config import CONFIG_DIR, load_yaml
from simplenavsim.pedestrians.base import reference_velocity
from simplenavsim.pedestrians.orca import OrcaModel, OrcaParams
from simplenavsim.pedestrians.replay import ReplayModel
from simplenavsim.pedestrians.social_force import SocialForceModel, SocialForceParams
from simplenavsim.core.state import PedestrianState

RUNS = "experiments/stars_ma/runs/{run}/checkpoints/best.pt"
STREAM_RUNS = {"stream": "ep_rft_tsg_s{k}", "stream_map": "fp_rft_map_s{k}", "stream_nomap": "fp_rft_nomap_s{k}",
               "stream_nogoal": "ep_rft_ts_s{k}"}
WARMUP_STEPS = 32           # 3.2 s at dt = 0.1
MAX_OVERRUN, STATIONARY_OVERRUN, ARRIVAL = 10.0, 0.0, 0.3


class WarmupLifecycle:
    """Mixin for reference-goal models: recorded warm-up and the overrun exit (see the module docstring)."""

    warmup_steps, max_overrun, stationary_overrun = WARMUP_STEPS, MAX_OVERRUN, STATIONARY_OVERRUN

    def reset(self, batch):
        state = super().reset(batch)
        self.age = torch.zeros_like(batch.ped_mask, dtype=torch.long)
        K = batch.steps
        goal = torch.gather(batch.ped_ref, 2, self.last.clamp(min=0)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
        start = torch.gather(batch.ped_ref, 2, self.first.clamp(max=K - 1)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
        self.standing = torch.linalg.norm(goal - start, dim=-1) < ARRIVAL
        return state

    def step(self, state, batch, k, robot, robot_radius, robot_present) -> PedestrianState:
        spawn = (self.first == k) & batch.ped_mask & ~state.active & ~state.done
        self.age = torch.where(spawn, torch.zeros_like(self.age), self.age + state.active.long())
        out = super().step(state, batch, k, robot, robot_radius, robot_present)
        kk = min(k, batch.steps - 1)
        warm = out.active & (self.age < self.warmup_steps)
        pos = torch.where(warm[..., None], batch.ped_ref[:, :, kk], out.pos)
        vel = torch.where(warm[..., None], reference_velocity(batch, kk), out.vel)
        limit = torch.where(self.standing, torch.full_like(pos[..., 0], self.stationary_overrun),
                            torch.full_like(pos[..., 0], self.max_overrun))
        overrun = out.active & ((k - self.last) * batch.dt > limit)
        active = out.active & ~overrun
        return PedestrianState(pos, torch.where(active[..., None], vel, 0.0), active, out.done | overrun)


class LongSocialForce(WarmupLifecycle, SocialForceModel):
    name = "social_force_long"


class LongOrca(WarmupLifecycle, OrcaModel):
    """ORCA (goal mode) that sees only each pedestrian's ``near_segments`` nearest wall segments within
    ``segment_range`` (the atrium has ~1100 segments; RVO2 also ignores obstacles beyond its reach)."""

    name = "orca_long"
    near_segments, segment_range = 24, 4.0

    def step(self, state, batch, k, robot, robot_radius, robot_present) -> PedestrianState:
        from dataclasses import replace

        from simplenavsim.core.geometry import segment_closest
        S = batch.segments.shape[1]
        if S > self.near_segments:
            closest = segment_closest(state.pos, batch.segments)                     # [B, P, S, 2]
            dist = torch.linalg.norm(closest - state.pos[:, :, None], dim=-1)
            dist = torch.where(batch.segment_mask[:, None], dist, torch.inf)
            value, index = torch.topk(dist, self.near_segments, dim=-1, largest=False)
            seg = torch.gather(batch.segments[:, None].expand(-1, dist.shape[1], -1, -1), 2,
                               index[..., None].expand(*index.shape, 4))
            batch = replace(batch, segments=seg, segment_mask=value < self.segment_range)
        return super().step(state, batch, k, robot, robot_radius, robot_present)


def make_crowd(name: str, device="cpu", seed: int = 0, slots: int = 512):
    """``replay`` | ``sfm`` | ``orca`` | ``stream_s<k>`` (STREAM-dagger, all data) | ``stream_map_s<k>`` (STEPS-only
    with the floor plan) | ``stream_nomap_s<k>`` (its no-map control) | ``stream_nogoal_s<k>``."""
    if name == "replay":
        return ReplayModel()
    if name == "sfm":
        return LongSocialForce(SocialForceParams(**load_yaml(CONFIG_DIR / "pedestrians.yaml")["social_force"]))
    if name == "orca":
        return LongOrca(OrcaParams(mode="goal"))
    base, _, k = name.rpartition("_s")
    if base in STREAM_RUNS and k.isdigit():
        from simplenavsim.longsim.atrium import ROOT
        from simplenavsim.pedestrians.stream_crowd import StreamCrowdModel
        path = ROOT / RUNS.format(run=STREAM_RUNS[base].format(k=int(k)))
        return StreamCrowdModel(path, device=str(device), seed=seed, slots=slots, max_overrun=MAX_OVERRUN,
                                stationary_overrun=STATIONARY_OVERRUN, arrival_distance=ARRIVAL)
    raise KeyError(name)
