"""Test-time preferred-speed adapter (results/model_fixes_2026-12-07, round 4 B1; off unless requested).

STREAM stops walkers that should keep walking (long episodes, lone agents, freezing). The adapter keeps, per agent,
its *preferred speed*: the mean speed of its own walking steps (> ``WALK`` m/s), first from the observed history,
then from its executed steps. When an agent with a known preferred speed is more than ``GOAL_DIST`` m from its goal
and the model's next step is slower than ``TRIGGER`` x that speed, the executed step is rescaled to the preferred
speed along the model's step direction (toward the goal if the model's step is shorter than ``MIN_STEP`` m), never
past the goal. Agents never seen walking (e.g. standing since the start) are left to the model. Only the agent's own
history and its goal are used (no future information).
"""
from __future__ import annotations

import numpy as np
import torch

DT = 0.4
WALK, TRIGGER, GOAL_DIST, MIN_STEP = 0.3, 0.5, 1.5, 0.02


SCALE, NEAR = 0.9, 1.5   # round 8 variants: target x SCALE; no rescaling with a neighbour within NEAR m


def near_others(cur, active, dist: float = NEAR):
    """[B, N] agents with another active agent within ``dist`` m (same scene)."""
    d = torch.cdist(cur.double(), cur.double())
    ok = active[:, :, None] & active[:, None, :]
    d = torch.where(ok, d, torch.full_like(d, float("inf")))
    d.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    return (d < dist).any(-1)


def adapt(cur, nxt, goal, pref, active, dt: float = DT, slow=None, patience: int = 0, near=None):
    """Executed positions ``[B, N, 2]`` after the adapter (torch, any device). With ``patience`` > 0 it fires only
    once the trigger condition has held for ``patience`` consecutive steps (``slow``: the running count [B, N],
    updated in place), so short pauses are left to the model and only stalls are cut."""
    step = nxt - cur
    speed = torch.linalg.norm(step, dim=-1) / dt
    to_goal = goal - cur
    dgoal = torch.linalg.norm(to_goal, dim=-1)
    fire = active & (pref > 0) & (dgoal > GOAL_DIST) & (speed < TRIGGER * pref) & torch.isfinite(dgoal)
    if near is not None:   # leave agents with a close neighbour to the model (do not push them into others)
        fire = fire & ~near.to(fire.device)
    if patience > 0:
        slow.copy_(torch.where(fire.to(slow.device), slow + 1, torch.zeros_like(slow)))
        fire = fire & (slow.to(fire.device) >= patience)
    if not bool(fire.any()):
        return nxt, fire
    direction = torch.where((torch.linalg.norm(step, dim=-1) > MIN_STEP)[..., None], step, to_goal)
    direction = direction / torch.linalg.norm(direction, dim=-1, keepdim=True).clamp(min=1e-9)
    length = torch.minimum(pref * dt, dgoal)
    return torch.where(fire[..., None], cur + direction * length[..., None], nxt), fire


class PrefSpeed:
    """Running preferred speed per agent from its walking steps: mean (default) or median; times ``scale``."""

    def __init__(self, obs, valid, dt: float = DT, stat: str = "mean", scale: float = 1.0):
        obs = torch.as_tensor(np.asarray(obs), dtype=torch.float64)
        valid = torch.as_tensor(np.asarray(valid), dtype=torch.bool)
        sp = torch.linalg.norm(torch.diff(torch.nan_to_num(obs), dim=-2), dim=-1) / dt
        ok = valid[..., 1:] & valid[..., :-1] & (sp > WALK)
        self.samples = [torch.where(ok[..., i], sp[..., i], torch.full_like(sp[..., i], float("nan")))
                        for i in range(sp.shape[-1])]
        self.dt, self.stat, self.scale = dt, stat, scale

    def value(self, device):
        x = torch.stack(self.samples, -1)
        if self.stat == "median":
            v = torch.nanmedian(x, dim=-1).values
        else:
            v = torch.nanmean(x, dim=-1)
        return (torch.nan_to_num(v, nan=0.0) * self.scale).to(device)

    def update(self, cur, nxt):
        sp = torch.linalg.norm((nxt - cur).double().cpu(), dim=-1) / self.dt
        ok = torch.isfinite(sp) & (sp > WALK)
        self.samples.append(torch.where(ok, sp, torch.full_like(sp, float("nan"))))


class PreferredSpeedExecutor:
    """``sim.Stars.with_executor`` executor: the model's first planned step, passed through ``adapt``. Records the
    share of agent-steps it modified (``fired``)."""

    def __init__(self, patience: int = 0, stat: str = "mean", scale: float = 1.0, near_cap: bool = False):
        self.patience, self.stat, self.scale, self.near_cap = patience, stat, scale, near_cap

    def start(self, x):
        self.goal = torch.as_tensor(np.asarray(x["goal"]), dtype=torch.float64)
        self.agents = torch.as_tensor(np.asarray(x["agents"], bool))
        self.pref = PrefSpeed(x["obs"], np.asarray(x["obs_valid"], bool) & np.asarray(x["agents"], bool)[..., None],
                              stat=self.stat, scale=self.scale)
        self.fired, self.steps = 0, 0
        self.slow = torch.zeros(self.agents.shape, dtype=torch.long)
        return None

    def step(self, state, cur, plan, node_mask):
        nxt = plan[:, :, 0]
        dev, dtype = nxt.device, nxt.dtype
        act = self.agents.to(dev) & node_mask.to(dev)
        near = near_others(cur, act) if self.near_cap else None
        new, fire = adapt(cur.double(), nxt.double(), self.goal.to(dev), self.pref.value(dev),
                          act, slow=self.slow, patience=self.patience, near=near)
        self.pref.update(cur, new)
        self.fired += int(fire.sum())
        self.steps += int((self.agents.to(dev) & node_mask.to(dev)).sum())
        return new.to(dtype), state
