"""Longer-history node features (results/model_fixes_2026-12-07, round 6 / B2; off unless requested).

STREAM reads 8 observed steps (3.2 s). Whether a standing pedestrian is about to walk on, and how fast a walker
usually walks, depends on more history than that. Per node, from up to ``WINDOW`` s of its own track before (and
including) the last observed step:

* ``still``: seconds since its last *moving* step (step speed > ``MOVING`` m/s); if it did not move in the
  available history, the length of that history; clipped at ``WINDOW``; feature = still / ``WINDOW``;
* ``pref``: its preferred walking speed, the mean speed of its moving steps (0 if none); feature = pref / ``SPEED``,
  clipped at 1;
* ``walked``: 1 if it moved at all in that history.

In closed loop the features are carried forward with every executed step (``update``): ``still`` grows while the
agent is slow and resets when it moves; ``pref`` follows an exponential average of its moving steps.
"""
from __future__ import annotations

import numpy as np
import torch

HIST_DIM = 3
DT, WINDOW, MOVING, SPEED, EMA = 0.4, 20.0, 0.3, 2.0, 0.1
STEPS = int(round(WINDOW / DT))


def from_track(steps: np.ndarray, xy: np.ndarray, end_step: int) -> np.ndarray:
    """``[HIST_DIM]`` features of one track (``steps`` sorted, ``xy [T, 2]``) at ``end_step``."""
    keep = (steps <= end_step) & (steps > end_step - STEPS)
    s, p = steps[keep], xy[keep]
    if len(s) < 2:
        return np.zeros(HIST_DIM, np.float32)
    consecutive = np.diff(s) == 1
    speed = np.linalg.norm(np.diff(p, axis=0), axis=-1) / DT
    moving = consecutive & (speed > MOVING)
    span = (end_step - s[0]) * DT
    if moving.any():
        last = s[1:][moving][-1]
        still = (end_step - last) * DT
        pref = float(speed[moving].mean())
    else:
        still, pref = span, 0.0
    return np.array([min(still, WINDOW) / WINDOW, min(pref / SPEED, 1.0), float(moving.any())], np.float32)


def from_window(obs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """``[..., HIST_DIM]`` features from observed windows only (``obs [..., T, 2]``, ``valid [..., T]``)."""
    obs, valid = np.asarray(obs, float), np.asarray(valid, bool)
    lead = obs.shape[:-2]
    out = np.zeros((*lead, HIST_DIM), np.float32)
    T = obs.shape[-2]
    for idx in np.ndindex(*lead):
        v = valid[idx]
        if v.sum() < 2:
            continue
        steps = np.flatnonzero(v)
        out[idx] = from_track(steps, obs[idx][v], T - 1)
    return out


def update(hist: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """Features after one executed step of ``speed`` (m/s) per node."""
    moving = speed > MOVING
    still = torch.where(moving, torch.zeros_like(hist[..., 0]), (hist[..., 0] + DT / WINDOW).clamp(max=1.0))
    walked = hist[..., 2] > 0
    s = (speed / SPEED).clamp(max=1.0).to(hist.dtype)
    pref = torch.where(moving, torch.where(walked, (1 - EMA) * hist[..., 1] + EMA * s, s), hist[..., 1])
    return torch.stack([still, pref, (walked | moving).to(hist.dtype)], -1)
