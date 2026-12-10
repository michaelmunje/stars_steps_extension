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

**Robot-aware entry** (``RobotAwareEntry``; on by default, inactive whenever the robot is absent, so robot-free
crowd runs and the counterfactual are bit-identical to the plain lifecycle). The recorded warm-up ignores the
robot, so near the robot it is cut short:

* *delayed entry*: a pedestrian due to enter whose next 3.2 s of reference pass within ``SPAWN_CLEAR`` (1.0 m) of
  the robot's current position enters one step later (re-checked every step; skipped if delayed past the end of
  its reference);
* *early hand-over*: a pedestrian in its warm-up whose reference position is within ``HANDOVER`` (1.0 m) of the
  robot is handed to the crowd model at once (SFM / ORCA: from this step; STREAM: it follows its last forecast
  until the next re-forecast, where it becomes model-driven).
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
               "stream_nogoal": "ep_rft_ts_s{k}", "stream_v2": "ep_rft_tsg_v2_s{k}",
               "stream_rf": "mf_rf_last_s{k}",           # D7 realism-first (overlap + speed + energy score)
               "stream_rfmix": "thor_rfmix_f100_s{k}",   # D9: STREAM-rf + THOR-MAGNI mix fine-tune (robot-aware)
               "stream_rfmixro30": "thor_rfmixro30_f100_s{k}"}   # D9: + pedestrian-robot overlap hinge 30 (weights-v6)
# D7's decoder fix (``decoder.always_social``: run the social layer even for edge-less batches). Off by default so
# runs started before the fix resume unchanged; STREAM_ALWAYS_SOCIAL=1 turns it on for every STREAM crowd.
ALWAYS_SOCIAL = __import__("os").environ.get("STREAM_ALWAYS_SOCIAL", "0") == "1"
WARMUP_STEPS = 32           # 3.2 s at dt = 0.1
MAX_OVERRUN, STATIONARY_OVERRUN, ARRIVAL = 10.0, 0.0, 0.3
SPAWN_CLEAR, HANDOVER = 1.0, 1.0


class RobotAwareEntry:
    """Mixin: delayed entry and early hand-over near the robot (see the module docstring). Subclasses keep
    ``self.age`` (steps since entry) and call ``_robot_gate`` at the start of ``step`` before the age update."""

    robot_aware, warmup_steps = True, WARMUP_STEPS

    def _gate_reset(self, batch):
        self.early = torch.zeros_like(batch.ped_mask)
        self.delayed = torch.zeros_like(batch.ped_mask)

    def _robot_gate(self, state, batch, k, robot, robot_present) -> None:
        if not self.robot_aware or not bool(robot_present.any()):
            return
        K, W = batch.steps, self.warmup_steps
        present = robot_present[:, None]
        pending = (self.first == k) & batch.ped_mask & ~state.active & ~state.done & present
        if bool(pending.any()):
            path = batch.ped_ref[:, :, min(k, K - 1):min(K, k + W + 1)]
            d = torch.linalg.norm(path - robot.pos[:, None, None], dim=-1).min(-1).values
            block = pending & (d < SPAWN_CLEAR)
            first = torch.where(block, self.first + 1, self.first)
            self.first = torch.where(block & (first > self.last), torch.full_like(first, K), first)
            self.delayed |= block
        warm = state.active & (self.age < W) & ~self.early
        ref = batch.ped_ref[:, :, min(k, K - 1)]
        near = warm & present & (torch.linalg.norm(ref - robot.pos[:, None], dim=-1) < HANDOVER)
        self.early |= near
        self.age = torch.where(near, self.age.clamp(min=W), self.age)


class WarmupLifecycle(RobotAwareEntry):
    """Mixin for reference-goal models: recorded warm-up and the overrun exit (see the module docstring)."""

    warmup_steps, max_overrun, stationary_overrun = WARMUP_STEPS, MAX_OVERRUN, STATIONARY_OVERRUN

    def reset(self, batch):
        state = super().reset(batch)
        self._gate_reset(batch)
        self.age = torch.zeros_like(batch.ped_mask, dtype=torch.long)
        K = batch.steps
        goal = torch.gather(batch.ped_ref, 2, self.last.clamp(min=0)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
        start = torch.gather(batch.ped_ref, 2, self.first.clamp(max=K - 1)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
        self.standing = torch.linalg.norm(goal - start, dim=-1) < ARRIVAL
        return state

    def step(self, state, batch, k, robot, robot_radius, robot_present) -> PedestrianState:
        self._robot_gate(state, batch, k, robot, robot_present)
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


def _long_stream_class():
    from simplenavsim.pedestrians.stream_crowd import StreamCrowdModel

    class LongStream(RobotAwareEntry, StreamCrowdModel):
        """STREAM with the robot-aware entry (its own lifecycle otherwise unchanged)."""

        name = "stream_crowd_long"

        def reset(self, batch):
            state = super().reset(batch)
            self._gate_reset(batch)
            return state

        def step(self, state, batch, k, robot, robot_radius, robot_present) -> PedestrianState:
            self._robot_gate(state, batch, k, robot, robot_present)
            return super().step(state, batch, k, robot, robot_radius, robot_present)

        def _move(self, state, batch, k, kk, warm, *rest):
            # early hand-over: follow the forecast instead of the reference until the next re-forecast
            return super()._move(state, batch, k, kk, warm & ~self.early, *rest)

    return LongStream


def _speed_class(cls):
    """STREAM + D7's test-time preferred-speed adapter (``realism.speed_adapter``; ported from model-fixes
    ``mf_long.py``): every 0.4 s re-forecast target of a model-driven walker is passed through ``adapt``."""
    from simplenavsim.realism import speed_adapter as SA

    class SpeedStream(cls):
        sp_patience = 0

        def _forecast(self, batch, robot, robot_present):
            target = super()._forecast(batch, robot, robot_present)
            if not self.buffer:
                return target
            cur = self.buffer[-1][0].to(target.device).double()
            if getattr(self, "_sp_prev", None) is None or self._sp_prev.shape != cur.shape:
                self._sp_sum = torch.zeros(cur.shape[:2], dtype=torch.float64)
                self._sp_n = torch.zeros(cur.shape[:2], dtype=torch.float64)
            else:
                ok = self.buffer[-1][1].cpu() & self._sp_act
                sp = torch.linalg.norm((cur - self._sp_prev).cpu(), dim=-1) / SA.DT
                w = ok & (sp > SA.WALK) & (sp < 3.0)
                self._sp_sum += torch.where(w, sp, torch.zeros_like(sp))
                self._sp_n += w.double()
            self._sp_prev, self._sp_act = cur.clone(), self.buffer[-1][1].cpu().clone()
            pref = (self._sp_sum / self._sp_n.clamp(min=1)).where(self._sp_n > 0, torch.zeros_like(self._sp_sum))
            driven = (self._model_driven > 0) & ~self.stationary
            if getattr(self, "_sp_slow", None) is None or self._sp_slow.shape != cur.shape[:2]:
                self._sp_slow = torch.zeros(cur.shape[:2], dtype=torch.long)
            new, _ = SA.adapt(cur, target.double(), self.goal.double().to(target.device), pref.to(target.device),
                              driven.to(target.device), slow=self._sp_slow, patience=self.sp_patience)
            return new.to(target.dtype)

        def reset(self, batch):
            self._sp_prev = self._sp_slow = None
            return super().reset(batch)

    return SpeedStream


def make_crowd(name: str, device="cpu", seed: int = 0, slots: int = 512, robot_aware: bool = True):
    """``streamsp<N>_<stream name>``: the same STREAM crowd + D7's preferred-speed adapter with patience N."""
    import re
    m = re.match(r"streamsp(\d*)_", name)
    if m:
        model = make_crowd(name[m.end():], device, seed, slots, robot_aware)
        model.__class__ = _speed_class(type(model))
        model.sp_patience = int(m.group(1) or 0)
        return model
    return _make_crowd(name, device, seed, slots, robot_aware)


def _make_crowd(name: str, device="cpu", seed: int = 0, slots: int = 512, robot_aware: bool = True):
    """``replay`` | ``sfm`` | ``orca`` | ``stream_s<k>`` (STREAM-dagger, all data) | ``stream_map_s<k>`` (STEPS-only
    with the floor plan) | ``stream_nomap_s<k>`` (its no-map control) | ``stream_nogoal_s<k>``.
    ``robot_aware``: delayed entry / early hand-over near the robot (``RobotAwareEntry``)."""
    if name == "replay":
        return ReplayModel()
    if name == "sfm":
        model = LongSocialForce(SocialForceParams(**load_yaml(CONFIG_DIR / "pedestrians.yaml")["social_force"]))
    elif name == "orca":
        model = LongOrca(OrcaParams(mode="goal"))
    else:
        base, _, k = name.rpartition("_s")
        if not (base in STREAM_RUNS and k.isdigit()):
            raise KeyError(name)
        from simplenavsim.longsim.atrium import ROOT
        path = ROOT / RUNS.format(run=STREAM_RUNS[base].format(k=int(k)))
        model = _long_stream_class()(path, device=str(device), seed=seed, slots=slots, max_overrun=MAX_OVERRUN,
                                     stationary_overrun=STATIONARY_OVERRUN, arrival_distance=ARRIVAL)
        model.model.decoder.always_social = ALWAYS_SOCIAL
    model.robot_aware = bool(robot_aware)
    return model
