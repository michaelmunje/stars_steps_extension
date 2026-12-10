"""THÖR-MAGNI closed-loop windows with a replayed robot (results/thor_magni_2026-12-09).

Data: ``datasets/thor_magni`` (``datasets_preprocessing/thor_magni/convert.py``): helmet-tracked participants cut into
goal-to-goal trips at 0.4 s, the robot (DARKO platform) as a separate track, per-trip role labels and ``splits.json``
(role of every recording, by recording day = participant group).

Recording kinds: ``moving`` (scenario 3A differential drive / 3B omnidirectional, teleoperated among the participants),
``stationary`` (scenarios 1A/1B/2, the robot parked at one spot as an obstacle) and ``hri`` (scenarios 4A/4B/5, the
robot carrying the ARMoD approaches and talks to participants).

Windows follow ``peroi.windows`` (cohort = participants present at ``t0``, oracle goal = the trip's last position,
8 s simulated, robot valid over the whole span). ``meta`` additionally holds the robot path of a *time-shifted* control:
the same recording's robot path ``SHIFT_S`` later (cyclically; the first valid offset at or after it, in steps of 5 s),
i.e. a real robot path in the same room, but not the one these pedestrians saw.

Simulators are ``peroi``'s (robot = node 0 of every STREAM graph, replayed; SFM / ORCA non-responding robot) with
``ROBOT_RADIUS`` for this robot. Controls (``pad``): ``"mirror"`` (path point-reflected through the pedestrians'
centroid), ``"shift"`` (time-shifted path) and robot-blind (no node).
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from . import data as D
from . import peroi as P

ROOT = D.ROOT / "thor_magni"
STEPS = P.STEPS
ROBOT_RADIUS = 0.5           # DARKO platform: markers extend 0.57 m from its centroid (median over frames)
SHIFT_S = 120.0              # time-shift control: half a 4-min recording
MOVING_M = 1.0               # robot "moving" in a window: path length over the 28-step span > 1 m


def splits() -> dict:
    return json.loads((ROOT / "splits.json").read_text())


def load(name: str) -> P.PeroiRecording:
    frame = pd.read_parquet(ROOT / "converted" / f"{name}.traj.parquet").sort_values(["track_id", "step"])
    tracks = {int(i): (g["step"].to_numpy(np.int64), g[["x", "y"]].to_numpy(np.float64)) for i, g in frame.groupby("track_id")}
    meta = pd.read_parquet(ROOT / "tracks" / f"{name}.tracks.parquet")
    r = pd.read_parquet(ROOT / "robot" / f"{name}.robot.parquet")
    last = max(int(frame["step"].max()), int(r.step.max()))
    robot = np.full((last + 1, 2), np.nan)
    robot[r.step.to_numpy()] = r[["x", "y"]].to_numpy()
    kind = splits()["kinds"][name]
    return P.PeroiRecording(D.Recording(name, tracks, last), kind, name.split("_")[0],
                            dict(zip(meta.track_id.astype(int), meta.role.astype(str))), robot)


def _shifted(robot: np.ndarray, span: np.ndarray) -> np.ndarray | None:
    """Robot positions at ``span`` + the first valid cyclic offset >= SHIFT_S (in 5 s steps), or None."""
    L = len(robot)
    base = int(round(SHIFT_S / D.DT))
    for off in range(base, L - len(span), int(round(5 / D.DT))):
        idx = (span + off) % L
        if np.all(np.diff(idx) == 1) and not np.isnan(robot[idx]).any():
            return robot[idx].copy()
    return None


def windows(pr: P.PeroiRecording, *, stride: int) -> list[D.Window]:
    out = []
    for w in P.windows(pr, 0, 10 ** 9, stride=stride, robot=True):
        span = np.arange(w.start, w.t0 + STEPS + 1)
        sh = _shifted(pr.robot, span)
        if sh is None:
            continue
        path = pr.robot[span]
        w.meta["robot_shift_obs"], w.meta["robot_shift_future"] = sh[:D.OBS], sh[D.OBS:]
        w.meta["robot_moving"] = bool(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > MOVING_M)
        w.meta["scenario"] = pr.robot_type
        out.append(replace(w, scene_id=w.scene_id.replace("peroi-", "thor-")))
    return out


def window_set(name: str, max_windows: int | None = None) -> list[D.Window]:
    """``<kind>_<split>``: kind in moving / stationary / hri, split in train / val / test / all (every recording of
    that kind). Stride 5 (stationary: 10)."""
    kind, _, split = name.partition("_")
    sp = splits()
    recs = [r for r, k in sp["kinds"].items() if k == kind and (split == "all" or sp["recordings"][r] == split)]
    if not recs:
        raise KeyError(name)
    stride = 10 if kind == "stationary" else 5
    wins = [w for r in sorted(recs) for w in windows(load(r), stride=stride)]
    return wins[:max_windows] if max_windows else wins


def pad(wins, with_robot):
    """``peroi.pad``; ``with_robot == "shift"`` replays the time-shifted robot path instead of the real one."""
    if with_robot == "shift":
        wins = [replace(w, meta={**w.meta, "robot_obs": w.meta["robot_shift_obs"], "robot_future": w.meta["robot_shift_future"]})
                for w in wins]
        with_robot = True
    return P.pad(wins, with_robot)


stars_replay = P.stars_replay


def sfm_robot(x, steps, path, params):
    return P.sfm_robot(x, steps, path, params, radius=ROBOT_RADIUS)


def orca_robot(x, steps, path, params, ped_radius):
    return P.orca_robot(x, steps, path, params, ped_radius, radius=ROBOT_RADIUS)


def agent_rows(traj, w, horizons=(12, 20)):
    rows = P.agent_rows(traj, w, horizons)
    for r in rows:
        r["robot_moving"] = w.meta["robot_moving"]
        r["scenario"] = w.meta["scenario"]
    return rows
