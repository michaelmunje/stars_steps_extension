"""Hybrid crowd models: the learned STARS forecaster plans, a physics / rule-based model executes.

Every 0.4 s STARS re-forecasts 12 steps (4.8 s) from the simulated history (``sim.Stars``); an executor turns
that plan into the executed step and the result is fed back into STARS' history (closed loop). No executor
reads the oracle goal: the only inputs are the observation and STARS' own forecasts.

* ``SfmExecutor`` (learned intent + social force, cf. Neural Social Physics, Yue et al. 2022; goal-estimating
  forecasters such as PECNet / Y-Net with a classical controller): the desired velocity is the plan's mean
  velocity to its ``subgoal``-th step, i.e. ``(plan[subgoal] - pos) / (subgoal * dt)``; the calibrated Helbing
  social force then relaxes toward it (``tau``) and adds pedestrian repulsion, integrated at 0.1 s.
  ``subgoal = 1`` is a collision filter on STARS' next step; larger values follow a 1.2-4.8 s intent.
* ``OrcaExecutor``: the same preferred velocity, made collision-free by ORCA (RVO2 port) at 0.1 s.
  Soft filter (``gap`` set, usually with a smaller ``radius``): only agents whose proposed next position (STARS'
  step) comes within ``gap`` m of another agent's proposed next position are ORCA-corrected; every other agent
  executes STARS' step (speed-capped as in ORCA). ``gap = None`` corrects every agent (the hard filter).
* ``BlendExecutor``: executed step = ``w`` x STARS' step + (1 - ``w``) x the constant-velocity step (the last
  observed velocity); with ``gate``, agents whose observed path is near-straight use ``w`` and the others use
  STARS only.

Speeds are bounded as in ``sim.sfm`` / ``sim.orca`` (1.3 x the mean observed speed, at least 0.5 m/s).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import torch

from simplenavsim.core.state import PedestrianState
from simplenavsim.pedestrians.orca import OrcaParams, orca_velocities
from simplenavsim.pedestrians.social_force import SocialForceParams, integrate, social_forces

from .data import DT
from .sim import ORCA_PUBLISHED, RADIUS, SUBSTEPS, _batch, observed_motion

STRAIGHT = 0.05     # gate: observed path counts as near-straight if its mean distance from the chord is < 5 cm


def _desired(cur, plan, subgoal: int):
    """Mean plan velocity from ``cur [B, N, 2]`` to the plan's ``subgoal``-th step (float64 CPU tensors)."""
    j = min(subgoal, plan.shape[2])
    return (plan[:, :, j - 1] - cur) / (j * DT)


def _cpu(t):
    return t.detach().to("cpu", torch.float64)


def _start(x):
    agents = torch.as_tensor(np.asarray(x["agents"], bool))
    vel0, speed = observed_motion(np.asarray(x["obs"], float), np.asarray(x["obs_valid"], bool))
    return agents, torch.as_tensor(vel0), torch.as_tensor(speed)


@dataclass
class SfmExecutor:
    params: SocialForceParams = field(default_factory=SocialForceParams)
    subgoal: int = 6
    tau: float | None = None          # None: the calibrated social-force tau

    def start(self, x):
        agents, vel0, speed = _start(x)
        p = self.params if self.tau is None else replace(self.params, tau=self.tau)
        B = agents.shape[0]
        return SimpleNamespace(p=p, vel=vel0, agents=agents, batch=_batch(agents, RADIUS),
                               max_speed=(p.max_speed_factor * speed).clamp(min=0.5),
                               robot=SimpleNamespace(pos=torch.full((B, 2), 1e6, dtype=torch.float64)),
                               absent=torch.zeros(B, dtype=torch.bool))

    def step(self, s, cur, plan, node_mask):
        dev, dtype = cur.device, cur.dtype
        pos, plan = _cpu(cur), _cpu(plan)
        desired = _desired(pos, plan, self.subgoal)
        st = PedestrianState(pos, s.vel, s.agents, ~s.agents)
        for _ in range(SUBSTEPS):
            acc = social_forces(st, desired, s.batch, s.robot, 0.0, s.absent, s.p)
            new_pos, vel = integrate(st, acc, s.max_speed, DT / SUBSTEPS)
            st = PedestrianState(new_pos, vel, st.active, st.done)
        s.vel = st.vel
        return st.pos.to(dev, dtype), s


@dataclass
class OrcaExecutor:
    params: OrcaParams = field(default_factory=lambda: ORCA_PUBLISHED)
    radius: float = 0.3
    subgoal: int = 6
    gap: float | None = None          # soft filter: correct only agents whose proposed step comes within gap m

    def start(self, x):
        agents, vel0, speed = _start(x)
        return SimpleNamespace(vel=vel0, agents=agents, rad=torch.full(agents.shape, self.radius, dtype=torch.float64),
                               max_speed=(self.params.max_speed_factor * speed).clamp(min=0.5))

    def step(self, s, cur, plan, node_mask):
        dev, dtype = cur.device, cur.dtype
        pos, plan = _cpu(cur), _cpu(plan)
        pref = _desired(pos, plan, self.subgoal)
        free, limit = None, s.max_speed
        if self.gap is not None:   # soft filter: no speed governor, only collision avoidance where needed
            prop = pos + pref * DT                                                  # proposed next positions
            d = torch.linalg.norm(prop[:, :, None] - prop[:, None], dim=-1)
            pair = s.agents[:, :, None] & s.agents[:, None, :] & ~torch.eye(d.shape[1], dtype=torch.bool)[None]
            free = (torch.where(pair, d, torch.inf).min(-1).values >= self.gap)[..., None]   # [B, N, 1]
            limit = torch.maximum(s.max_speed, torch.linalg.norm(pref, dim=-1))
        for _ in range(SUBSTEPS):
            s.vel = orca_velocities(pos, s.vel, pref, s.agents, s.rad, limit, DT / SUBSTEPS, self.params)
            if free is not None:
                s.vel = torch.where(free & s.agents[..., None], pref, s.vel)
            pos = pos + s.vel * (DT / SUBSTEPS)
        return pos.to(dev, dtype), s


def near_straight(obs, valid) -> np.ndarray:
    """[B, N] observed path (valid steps) within ``STRAIGHT`` m of its start-end chord on average."""
    first = np.argmax(valid, axis=-1)
    start = np.take_along_axis(obs, first[..., None, None].repeat(2, -1), 2)[:, :, 0]
    chord = obs[:, :, -1] - start
    unit = chord / np.maximum(np.linalg.norm(chord, axis=-1, keepdims=True), 1e-9)
    rel = obs - start[:, :, None]
    perp = np.abs(rel[..., 0] * unit[:, :, None, 1] - rel[..., 1] * unit[:, :, None, 0])
    return (perp * valid).sum(-1) / np.maximum(valid.sum(-1), 1) < STRAIGHT


@dataclass
class BlendExecutor:
    weight: float = 0.5               # share of STARS' step
    gate: bool = False

    def start(self, x):
        obs, valid = np.asarray(x["obs"], float), np.asarray(x["obs_valid"], bool)
        vel0, _ = observed_motion(obs, valid)
        w = np.full(valid.shape[:2], self.weight)
        if self.gate:
            w = np.where(near_straight(obs, valid), self.weight, 1.0)
        return SimpleNamespace(vel=torch.as_tensor(vel0), w=torch.as_tensor(w)[..., None])

    def step(self, s, cur, plan, node_mask):
        dev, dtype = cur.device, cur.dtype
        pos, plan = _cpu(cur), _cpu(plan)
        nxt = pos + s.w * (plan[:, :, 0] - pos) + (1 - s.w) * s.vel * DT
        return nxt.to(dev, dtype), s


@dataclass
class ChainExecutor:
    """Executors in sequence: each later one treats the earlier one's executed step as STARS' next step (e.g. the
    CV blend, then the soft ORCA filter on the blended step). Later executors must use ``subgoal = 1``."""
    parts: tuple = ()

    def start(self, x):
        return [p.start(x) for p in self.parts]

    def step(self, states, cur, plan, node_mask):
        nxt = plan[:, :, 0]
        for i, part in enumerate(self.parts):
            if i:
                plan = torch.cat([nxt[:, :, None].to(plan.dtype), plan[:, :, 1:]], 2)
            nxt, states[i] = part.step(states[i], cur, plan, node_mask)
        return nxt, states


def cv_goal(x, horizon_s: float = 12.0) -> dict:
    """Non-privileged goal for SFM / ORCA: the constant-velocity position after ``horizon_s`` (replaces the
    oracle track end)."""
    vel, _ = observed_motion(x["obs"], x["obs_valid"])
    return {**x, "goal": x["obs"][:, :, -1] + vel * horizon_s}


def executor(spec: dict, sfm_params: SocialForceParams, orca_params: OrcaParams, orca_radius: float):
    """``{"kind": "sfm"|"orca"|"blend"|"chain", ...}`` -> executor (physics parameters: the calibrated ones)."""
    kind = spec["kind"]
    if kind == "sfm":
        return SfmExecutor(sfm_params, int(spec.get("subgoal", 6)), spec.get("tau"))
    if kind == "orca":
        return OrcaExecutor(orca_params, float(spec.get("radius") or orca_radius), int(spec.get("subgoal", 6)),
                            None if spec.get("gap") is None else float(spec["gap"]))
    if kind == "chain":
        return ChainExecutor(tuple(executor(part, sfm_params, orca_params, orca_radius) for part in spec["steps"]))
    if kind == "blend":
        return BlendExecutor(float(spec.get("weight", 0.5)), bool(spec.get("gate", False)))
    raise KeyError(kind)
