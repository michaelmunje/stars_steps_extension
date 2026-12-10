"""PeRoI closed-loop windows with a replayed robot (results/peroi_2026-12-07).

Data: ``datasets/peroi`` (``datasets_preprocessing/peroi/convert.py``): pedestrian tracks at 0.4 s, the robot as a
separate track, per-track Robot_Influence labels and ``splits.json`` (role of every recording, or of every time chunk of
the moving-robot recording).

Windows follow ``data.windows`` (cohort = pedestrians present at the last observed step ``t0``, oracle goal = the
track's last recorded position, scoring rule ``Window.scored``) with three changes: every window simulates exactly
``STEPS`` steps (8 s), its whole span (``start`` .. ``t0 + STEPS``) lies inside one time range of the requested split
(one recording or one chunk), and for robot windows the robot track is valid at every step of the span (robot
missing anywhere -> window dropped). ``meta`` holds the robot's observed / future positions, the recording kind
(stationary / moving / none), robot type and every cohort agent's influence label.

Simulators (``run``): the robot is replayed from the recording.

* STREAM (``Stars``): the robot is a plain pedestrian node (index 0 of every window) in every graph; after each
  re-forecast its executed step is overwritten with the recorded position (``Stars._rollout`` hook). Robot-blind
  STREAM leaves the robot out of the graph.
* SFM / ORCA: the robot is the simulators' non-responding robot (SFM robot repulsion, ORCA robot velocity obstacle with
  full responsibility on the pedestrian), radius ``ROBOT_RADIUS``, position interpolated linearly between recorded
  0.4 s positions at the 0.1 s substeps, velocity = recorded displacement / 0.4 s.
* CV ignores the robot.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from simplenavsim.core.state import PedestrianState
from simplenavsim.pedestrians.orca import orca_velocities
from simplenavsim.pedestrians.social_force import SocialForceParams, integrate, social_forces

from . import data as D
from . import sim as S

ROOT = D.ROOT / "peroi"
STEPS = 20                   # 8 s simulated per window
ROBOT_RADIUS = 0.3
KIND = {"norobot": "none", "stationary": "stationary", "dynamic": "moving"}


@dataclass
class PeroiRecording:
    rec: D.Recording
    kind: str                                  # none / stationary / moving
    robot_type: str
    labels: dict[int, str]                     # track id -> influence label
    robot: np.ndarray | None                   # [last_step + 1, 2] (NaN where missing)


def splits() -> dict:
    return json.loads((ROOT / "splits.json").read_text())


def load(name: str) -> PeroiRecording:
    frame = pd.read_parquet(ROOT / "converted" / f"{name}.traj.parquet").sort_values(["track_id", "step"])
    tracks = {int(i): (g["step"].to_numpy(np.int64), g[["x", "y"]].to_numpy(np.float64)) for i, g in frame.groupby("track_id")}
    meta = pd.read_parquet(ROOT / "tracks" / f"{name}.tracks.parquet")
    last = int(frame["step"].max())
    robot, rtype = None, "none"
    path = ROOT / "robot" / f"{name}.robot.parquet"
    if path.exists():
        r = pd.read_parquet(path)
        last = max(last, int(r.step.max()))
        robot = np.full((last + 1, 2), np.nan)
        robot[r.step.to_numpy()] = r[["x", "y"]].to_numpy()
        rtype = str(meta.robot_type.iloc[0])
    return PeroiRecording(D.Recording(name, tracks, last), KIND[name.split("_")[0]], rtype,
                          dict(zip(meta.track_id.astype(int), meta.influence.astype(str))), robot)


def ranges(split: str, kinds=("stationary", "moving")) -> list[tuple[str, int, int]]:
    """``(recording, first step, end step)`` time ranges of ``split`` for recording kinds ``kinds``."""
    sp, out = splits(), []
    for name, role in sp["recordings"].items():
        kind = KIND[name.split("_")[0]]
        if kind not in kinds:
            continue
        if role == "chunked":
            out += [(name, c["start_step"], c["end_step"]) for c in sp["chunks"][name] if c["role"] == split]
        elif role == split:
            out.append((name, 0, 10 ** 9))
    return out


SHIFT_S = 120.0   # time-shift control (branch thor-magni): the robot path SHIFT_S later in the same recording


def shifted(robot: np.ndarray, span: np.ndarray) -> np.ndarray | None:
    """Robot positions at ``span`` + the first valid cyclic offset >= SHIFT_S (5 s steps) over the recording, or None."""
    L = len(robot)
    for off in range(int(round(SHIFT_S / D.DT)), L - len(span), int(round(5 / D.DT))):
        idx = (span + off) % L
        if np.all(np.diff(idx) == 1) and not np.isnan(robot[idx]).any():
            return robot[idx].copy()
    return None


def windows(pr: PeroiRecording, lo: int, hi: int, *, stride: int, robot: bool) -> list[D.Window]:
    """Windows of ``pr`` whose span lies in [lo, hi) (and, with ``robot``, with the robot valid throughout)."""
    rec = pr.rec
    hi = min(hi, rec.last_step + 1)
    out = []
    for start in range(lo, hi - D.OBS - STEPS + 1, stride):
        t0 = start + D.OBS - 1
        span = np.arange(start, t0 + STEPS + 1)
        if robot and (pr.robot is None or np.isnan(pr.robot[span]).any()):
            continue
        ids = [i for i, (s, _) in rec.tracks.items() if s[0] <= t0 <= s[-1] and np.any(s == t0)]
        if not ids:
            continue
        hist, fut = span[:D.OBS], span[D.OBS:]
        obs, ov = zip(*(D._positions(rec, i, hist) for i in ids))
        future, fv = zip(*(D._positions(rec, i, fut) for i in ids))
        end = np.array([rec.tracks[i][0][-1] for i in ids])
        entry = np.array([s[0] for s, _ in rec.tracks.values() if t0 < s[0] <= t0 + STEPS], dtype=np.int64)
        meta = {"kind": pr.kind, "robot_type": pr.robot_type, "labels": np.array([pr.labels[i] for i in ids])}
        if robot:
            meta["robot_obs"], meta["robot_future"] = pr.robot[hist].copy(), pr.robot[fut].copy()
            sh = shifted(pr.robot, span)
            meta["robot_shift_obs"], meta["robot_shift_future"] = (sh[:D.OBS], sh[D.OBS:]) if sh is not None else (None, None)
        w = D.Window(f"peroi-{rec.name}-{start}", rec.name, rec.name, start, STEPS, np.array(ids), np.stack(obs), np.stack(ov),
                     np.stack(future), np.stack(fv), np.stack([rec.tracks[i][1][-1] for i in ids]), end,
                     end >= rec.last_step, entry, meta)
        if w.scored(12).any():
            out.append(w)
    return out


def window_set(name: str, max_windows: int | None = None) -> list[D.Window]:
    """``robot_test`` / ``robot_val`` / ``robot_train``: robot-present windows (stride 5) of that split;
    ``norobot_test``: no-robot test recordings (stride 10, seeded subsample of ``NOROBOT_WINDOWS``);
    ``norobot_testmulti``: the windows of ``norobot_test`` with 2+ pedestrians (phantom-robot landmark test)."""
    multi = name.endswith("multi")
    split, _, which = name.removesuffix("multi").partition("_")
    if split == "robot":
        wins = [w for rec, lo, hi in ranges(which) for w in windows(load(rec), lo, hi, stride=5, robot=True)]
    elif split == "norobot":
        wins = [w for rec, lo, hi in ranges(which, ("none",)) for w in windows(load(rec), lo, hi, stride=10, robot=False)]
        if len(wins) > NOROBOT_WINDOWS:
            keep = np.sort(np.random.default_rng(0).choice(len(wins), NOROBOT_WINDOWS, replace=False))
            wins = [wins[i] for i in keep]
    else:
        raise KeyError(name)
    if multi:
        wins = [w for w in wins if len(w.agent_ids) >= 2]
    return wins[:max_windows] if max_windows else wins


NOROBOT_WINDOWS = 1000
# Median of the training stationary-robot positions (stationary_hsr (1.300, 13.260), stationary_go2 (1.388, 12.895)).
PHANTOM = np.array([1.344, 13.078])


# ----------------------------------------------------------------------------- simulation


def pad(wins, with_robot) -> tuple[dict, np.ndarray | None]:
    """``sim.pad`` inputs; with ``with_robot`` the robot is agent 0 of every window (goal = its last replayed
    position; its executed steps are overwritten). Returns the inputs and the robot path
    ``[B, STEPS + 1, 2]`` (current position, then the recorded future).

    ``with_robot="shift"`` (control, branch thor-magni): the robot path ``SHIFT_S`` later in the same recording.
    ``with_robot="mirror"`` (control): the robot's whole path is point-reflected through the centroid of the
    pedestrians' last observed positions, so a node with the robot's motion is present at the robot's distance
    from the crowd but at the wrong place."""
    if isinstance(with_robot, str) and with_robot == "shift":   # time-shifted robot path (no shift found: real path)
        from dataclasses import replace
        wins = [replace(w, meta={**w.meta, "robot_obs": w.meta["robot_shift_obs"], "robot_future": w.meta["robot_shift_future"]})
                if w.meta.get("robot_shift_obs") is not None else w for w in wins]
        with_robot = True
    x = S.pad(wins)
    if not with_robot:
        return x, None
    B = len(wins)
    if isinstance(with_robot, str) and with_robot.startswith("phantom"):
        # no-robot recordings: a phantom stationary robot at PHANTOM (the usual stationary-robot spot) or, for
        # "phantom_mirror", that spot point-reflected through the pedestrians' centroid
        robot_obs = np.broadcast_to(PHANTOM, (B, D.OBS, 2)).copy()
        robot_fut = np.broadcast_to(PHANTOM, (B, STEPS, 2)).copy()
        with_robot = "mirror" if with_robot == "phantom_mirror" else True
    else:
        robot_obs = np.stack([w.meta["robot_obs"] for w in wins])            # [B, OBS, 2]
        robot_fut = np.stack([w.meta["robot_future"] for w in wins])         # [B, STEPS, 2]
    if isinstance(with_robot, str) and with_robot == "mirror":
        c = np.stack([w.obs[:, -1][w.obs_valid[:, -1]].mean(0) for w in wins])[:, None]   # [B, 1, 2]
        robot_obs, robot_fut = 2 * c - robot_obs, 2 * c - robot_fut
    x = {"obs": np.concatenate([robot_obs[:, None], x["obs"]], 1),
         "obs_valid": np.concatenate([np.ones((B, 1, D.OBS), bool), x["obs_valid"]], 1),
         "goal": np.concatenate([robot_fut[:, None, -1], x["goal"]], 1),
         "agents": np.concatenate([np.ones((B, 1), bool), x["agents"]], 1)}
    x["robot"] = np.zeros_like(x["agents"])      # read only by robot node-type checkpoints (graph["robot_type"])
    x["robot"][:, 0] = True
    return x, np.concatenate([robot_obs[:, -1:], robot_fut], 1)


def stars_replay(model, x, steps, seed, path):
    """STREAM with the robot (agent 0) replayed: ``hook`` overwrites its executed step every 0.4 s."""
    dev = torch.device(model.device)
    target = torch.as_tensor(path[:, 1:], dtype=torch.float32, device=dev)   # [B, steps, 2]

    def hook(k, nxt):
        nxt = nxt.clone()
        nxt[:, 0] = target[:, k]
        return nxt
    return model(x, steps, seed=seed, hook=hook)


def _robot_at(path, k: int, j: int, sub: int):
    """Robot position / velocity at substep j of step k (``path [B, steps + 1, 2]``: current, then future)."""
    a, b = path[:, k], path[:, k + 1]
    f = j / sub
    return torch.as_tensor(a + f * (b - a)), torch.as_tensor((b - a) / D.DT)


def sfm_robot(x, steps, path, params: SocialForceParams, radius: float = ROBOT_RADIUS):
    """``sim.sfm`` with the replayed robot (agent 0 removed from the pedestrians) as the SFM robot."""
    xp = {k: v[:, 1:] for k, v in x.items()}
    vel0, speed = S.observed_motion(xp["obs"], xp["obs_valid"])
    agents = torch.as_tensor(xp["agents"])
    batch = S._batch(agents, S.RADIUS)
    B = agents.shape[0]
    present = torch.ones(B, dtype=torch.bool)
    state = PedestrianState(torch.as_tensor(xp["obs"][:, :, -1].copy()), torch.as_tensor(vel0), agents, ~agents)
    max_speed = (params.max_speed_factor * torch.as_tensor(speed)).clamp(min=0.5)
    dt, out = D.DT / S.SUBSTEPS, []
    for k in range(steps):
        for j in range(S.SUBSTEPS):
            rpos, _ = _robot_at(path, k, j, S.SUBSTEPS)
            desired = torch.as_tensor(S._toward(state.pos.numpy(), xp["goal"], speed, D.DT))
            acc = social_forces(state, desired, batch, SimpleNamespace(pos=rpos), radius, present, params)
            pos, vel = integrate(state, acc, max_speed, dt)
            state = PedestrianState(pos, vel, state.active, state.done)
        out.append(state.pos.numpy().copy())
    return np.concatenate([path[:, None, 1:steps + 1], np.stack(out, 2)], 1)


def orca_robot(x, steps, path, params, ped_radius: float, radius: float = ROBOT_RADIUS):
    """``sim.orca`` with the replayed robot as ORCA's non-reciprocal robot (pedestrians take full responsibility)."""
    xp = {k: v[:, 1:] for k, v in x.items()}
    vel0, speed = S.observed_motion(xp["obs"], xp["obs_valid"])
    agents = torch.as_tensor(xp["agents"])
    B, N = agents.shape
    pos, vel = torch.as_tensor(xp["obs"][:, :, -1].copy()), torch.as_tensor(vel0)
    rad = torch.full((B, N), ped_radius, dtype=torch.float64)
    max_speed = (params.max_speed_factor * torch.as_tensor(speed)).clamp(min=0.5)
    present = torch.ones(B, dtype=torch.bool)
    dt, out = D.DT / S.SUBSTEPS, []
    for k in range(steps):
        for j in range(S.SUBSTEPS):
            rpos, rvel = _robot_at(path, k, j, S.SUBSTEPS)
            pref = torch.as_tensor(S._toward(pos.numpy(), xp["goal"], speed, D.DT))
            vel = orca_velocities(pos, vel, pref, agents, rad, max_speed, dt, params, robot_pos=rpos, robot_vel=rvel,
                                  robot_radius=radius, robot_present=present)
            pos = pos + vel * dt
        out.append(pos.numpy().copy())
    return np.concatenate([path[:, None, 1:steps + 1], np.stack(out, 2)], 1)


# ----------------------------------------------------------------------------- per-agent metrics


def lateral(start, vel, traj) -> np.ndarray:
    """Max |offset| of ``traj [A, T, 2]`` from the line through ``start`` along the last observed velocity [A]."""
    n = np.linalg.norm(vel, axis=-1, keepdims=True)
    u = np.where(n > 0.1, vel / np.maximum(n, 1e-9), np.nan)
    rel = traj - start[:, None]
    return np.abs(rel[..., 0] * u[:, None, 1] - rel[..., 1] * u[:, None, 0]).max(1)


def agent_rows(traj, w, horizons=(12, 20)) -> list[dict]:
    """Per scored agent and horizon: errors, min clearance to the robot and lateral deviation (predicted and real)."""
    rows = []
    has_robot = "robot_future" in w.meta
    obs = w.obs
    vel = (obs[:, -1] - obs[:, -2]) / D.DT
    for h in horizons:
        s = w.scored(h)
        if not s.any():
            continue
        p, g = traj[s, :h], w.future[s, :h]
        err = np.linalg.norm(p - g, axis=-1)
        lat_p, lat_g = lateral(obs[s, -1], vel[s], p), lateral(obs[s, -1], vel[s], g)
        base = {"horizon": h, "agent": w.agent_ids[s], "label": w.meta["labels"][s], "ade": err.mean(1), "fde": err[:, -1],
                "lat_pred": lat_p, "lat_real": lat_g}
        if has_robot:
            r = w.meta["robot_future"][None, :h]
            r0 = np.linalg.norm(obs[s, -1] - w.meta["robot_obs"][-1], axis=-1)
            base.update(clr_pred=np.linalg.norm(p - r, axis=-1).min(1), clr_real=np.linalg.norm(g - r, axis=-1).min(1), clr_start=r0)
        n = int(s.sum())
        rows += [{k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in base.items()} for i in range(n)]
    return rows
