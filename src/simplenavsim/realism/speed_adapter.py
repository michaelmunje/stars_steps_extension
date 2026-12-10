"""(Copied verbatim from branch model-fixes ff1bc7f, D7.) Test-time preferred-speed adapter (results/model_fixes_2026-12-07, round 4 B1; off unless requested).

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


def adapt(cur, nxt, goal, pref, active, dt: float = DT, slow=None, patience: int = 0):
    """Executed positions ``[B, N, 2]`` after the adapter (torch, any device). With ``patience`` > 0 it fires only
    once the trigger condition has held for ``patience`` consecutive steps (``slow``: the running count [B, N],
    updated in place), so short pauses are left to the model and only stalls are cut."""
    step = nxt - cur
    speed = torch.linalg.norm(step, dim=-1) / dt
    to_goal = goal - cur
    dgoal = torch.linalg.norm(to_goal, dim=-1)
    fire = active & (pref > 0) & (dgoal > GOAL_DIST) & (speed < TRIGGER * pref) & torch.isfinite(dgoal)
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
    """Running preferred speed per agent: mean speed of its walking steps (sum / count)."""

    def __init__(self, obs, valid, dt: float = DT):
        obs = torch.as_tensor(np.asarray(obs), dtype=torch.float64)
        valid = torch.as_tensor(np.asarray(valid), dtype=torch.bool)
        sp = torch.linalg.norm(torch.diff(torch.nan_to_num(obs), dim=-2), dim=-1) / dt
        ok = valid[..., 1:] & valid[..., :-1] & (sp > WALK)
        self.sum, self.n, self.dt = (sp * ok).sum(-1), ok.sum(-1).double(), dt

    def value(self, device):
        return (self.sum / self.n.clamp(min=1)).where(self.n > 0, torch.zeros_like(self.sum)).to(device)

    def update(self, cur, nxt):
        sp = torch.linalg.norm((nxt - cur).double().cpu(), dim=-1) / self.dt
        ok = torch.isfinite(sp) & (sp > WALK)
        self.sum += torch.where(ok, sp, torch.zeros_like(sp))
        self.n += ok.double()


class PreferredSpeedExecutor:
    """``sim.Stars.with_executor`` executor: the model's first planned step, passed through ``adapt``. Records the
    share of agent-steps it modified (``fired``)."""

    def __init__(self, patience: int = 0):
        self.patience = patience

    def start(self, x):
        self.goal = torch.as_tensor(np.asarray(x["goal"]), dtype=torch.float64)
        self.agents = torch.as_tensor(np.asarray(x["agents"], bool))
        self.pref = PrefSpeed(x["obs"], np.asarray(x["obs_valid"], bool) & np.asarray(x["agents"], bool)[..., None])
        self.fired, self.steps = 0, 0
        self.slow = torch.zeros(self.agents.shape, dtype=torch.long)
        return None

    def step(self, state, cur, plan, node_mask):
        nxt = plan[:, :, 0]
        dev, dtype = nxt.device, nxt.dtype
        new, fire = adapt(cur.double(), nxt.double(), self.goal.to(dev), self.pref.value(dev),
                          self.agents.to(dev) & node_mask.to(dev), slow=self.slow, patience=self.patience)
        self.pref.update(cur, new)
        self.fired += int(fire.sum())
        self.steps += int((self.agents.to(dev) & node_mask.to(dev)).sum())
        return new.to(dtype), state
