"""The GDC atrium (room 2.100, where STEPS was recorded) as a SimpleNavSim scene in the STEPS frame.

* **Walls** come from the aligned floor plan (``results/floorplan_2026-12-04``; ``baselines.floorplan``): every
  drawn plan line (``experiments/floorplan/steps_frame_geometry.npz``, layer ``line``) whose points lie mostly on
  plan *wall* cells (double-line walls, columns, the elevator core) becomes a wall segment, chained and simplified
  (Ramer-Douglas-Peucker, 3 cm). Single thin lines (glazing / railings, e.g. the line at STEPS x ~ 0), door
  symbols and stair treads are not walls, as in the floor-plan study. The segments block pedestrians
  (``pedestrian_walls``: slide-along guard, SFM / ORCA obstacle terms) and the robot (collision, planner).
* **Pedestrians** enter and leave over time (``mode``):

  - ``recorded``: every track of a held-out recording window enters when it appears, at its recorded position,
    follows its recorded first 3.2 s (warm-up), and walks to where the track ends (its observed exit or the
    place it was last seen). The crowd model only decides the motion in between. Ground truth for statistics is
    the recording itself.
  - ``synthetic``: no recording needed (deployment / policy training). Arrivals are a Poisson process with rate
    ``rate`` (tracks per second); each arrival re-times one whole *training* track (its entry position, first
    3.2 s, dwell and exit = track end). Tracks are drawn from the ``neighbours`` training recordings whose own
    arrival rate is closest to ``rate`` (busy and quiet sessions have different mixes of walkers and standing
    people). The process starts ``burn_in`` s before t = 0, so the initial crowd is already in steady state.
    With ``rate=None`` a random training recording sets the rate.

* The robot (if present) starts and ends inside the camera coverage, >= 0.8 m from plan obstacles and >= 1 m
  from pedestrians present at t = 0, 8-14 m apart.
* ``meta["map_id"] = 0`` makes the floor-plan STREAM checkpoint read the plan (``stream_crowd``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from simplenavsim.core.scenarios import PED_RADIUS, Scenario
from simplenavsim.datasets.trajectory_loader import Recording, _steps_recording, resample, steps_split

ROOT = Path(__file__).resolve().parents[3]
STEPS_DIR = ROOT / "datasets/steps"
GEOMETRY = ROOT / "experiments/floorplan/steps_frame_geometry.npz"
OCCUPANCY = ROOT / "experiments/floorplan/steps_frame_occupancy_0p1.npz"
BOX = (-6.0, 20.0, -9.0, 20.0)          # STEPS-frame region whose walls are kept (x0, x1, y0, y1)
COVERAGE = (0.0, 14.0, -3.0, 15.0)      # camera coverage (the STEPS crop): x0, x1, y0, y1
ROBOT_BOX = (1.0, 13.0, 0.5, 14.0)      # where robot starts / goals are drawn
WARMUP = 3.2                            # s of recorded motion before a model takes over (STREAM history)
MIN_STEPS = 5


# ----------------------------------------------------------------------------- geometry

def _rdp(points: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification of a polyline ``[n, 2]``."""
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    rel = points[1:-1] - a
    d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / n if n > 1e-12 else np.linalg.norm(rel, axis=1)
    i = int(np.argmax(d))
    if d[i] <= tol:
        return np.stack([a, b])
    left, right = _rdp(points[:i + 2], tol), _rdp(points[i + 1:], tol)
    return np.concatenate([left[:-1], right])


def _chains(seg: np.ndarray, snap: float = 1e-3) -> list[np.ndarray]:
    """Polylines through vertices of degree 2 (other vertices end a chain)."""
    key = lambda p: (int(round(p[0] / snap)), int(round(p[1] / snap)))
    nodes, coords, edges = {}, [], []
    for s in seg:
        ids = []
        for p in (s[:2], s[2:]):
            k = key(p)
            if k not in nodes:
                nodes[k] = len(coords)
                coords.append(np.asarray(p, float))
            ids.append(nodes[k])
        if ids[0] != ids[1]:
            edges.append(tuple(ids))
    adj: dict[int, list[int]] = {}
    for e, (u, v) in enumerate(edges):
        adj.setdefault(u, []).append(e), adj.setdefault(v, []).append(e)
    used = np.zeros(len(edges), bool)
    out = []

    def walk(start, e):
        path = [start]
        cur = start
        while True:
            used[e] = True
            u, v = edges[e]
            nxt = v if u == cur else u
            path.append(nxt)
            if len(adj[nxt]) != 2:
                return path
            e2 = [x for x in adj[nxt] if x != e][0]
            if used[e2]:
                return path
            cur, e = nxt, e2

    for n, es in adj.items():            # chains from endpoints / junctions
        if len(es) != 2:
            for e in es:
                if not used[e]:
                    out.append(walk(n, e))
    for e in range(len(edges)):          # closed loops (columns)
        if not used[e]:
            out.append(walk(edges[e][0], e))
    return [np.stack([coords[i] for i in p]) for p in out]


@lru_cache(maxsize=4)
def wall_segments(box: tuple = BOX, tol: float = 0.03, share: float = 0.5) -> np.ndarray:
    """``[S, 4]`` wall segments (x0, y0, x1, y1) in the STEPS frame."""
    seg = np.load(GEOMETRY)["line"].astype(np.float64)
    occ = np.load(OCCUPANCY)
    cls, x0, y0, res = occ["cls"], float(occ["x0"]), float(occ["y0"]), float(occ["res"])
    t = np.linspace(0, 1, 11)
    pts = seg[:, None, :2] + t[None, :, None] * (seg[:, None, 2:] - seg[:, None, :2])
    ix, iy = np.floor((pts[..., 0] - x0) / res).astype(int), np.floor((pts[..., 1] - y0) / res).astype(int)
    ok = (ix >= 0) & (ix < cls.shape[1]) & (iy >= 0) & (iy < cls.shape[0])
    c = np.full(ix.shape, -1)
    c[ok] = cls[iy[ok], ix[ok]]
    wall = (c == 1).mean(1) >= share
    bx0, bx1, by0, by1 = box
    inside = (np.maximum(seg[:, 0], seg[:, 2]) > bx0) & (np.minimum(seg[:, 0], seg[:, 2]) < bx1) & \
             (np.maximum(seg[:, 1], seg[:, 3]) > by0) & (np.minimum(seg[:, 1], seg[:, 3]) < by1)
    out = []
    for chain in _chains(seg[wall & inside]):
        simple = _rdp(chain, tol)
        out += [[*simple[i], *simple[i + 1]] for i in range(len(simple) - 1)]
    out = np.asarray(out, np.float32).reshape(-1, 4)
    return out[np.hypot(out[:, 2] - out[:, 0], out[:, 3] - out[:, 1]) > 1e-4]


@lru_cache(maxsize=4)
def obstacle_grid(kind: str = "model"):
    """``baselines.walkmap.Grid`` of the plan in the STEPS frame (``floorplan.steps_grid``)."""
    from baselines import floorplan as FP
    return FP.steps_grid(kind)


def clearance_map(kind: str = "model"):
    """Distance (m) from each 0.1 m cell to the nearest obstacle cell, and the grid."""
    from scipy.ndimage import distance_transform_edt
    g = obstacle_grid(kind)
    return distance_transform_edt(~g.obstacle) * g.res, g


def lookup(grid, values: np.ndarray, xy: np.ndarray, outside=0):
    ix = np.floor((xy[..., 0] - grid.x0) / grid.res).astype(np.int64)
    iy = np.floor((xy[..., 1] - grid.y0) / grid.res).astype(np.int64)
    ny, nx = values.shape
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.full(xy.shape[:-1], outside, dtype=values.dtype)
    out[ok] = values[iy[ok], ix[ok]]
    return out


# ----------------------------------------------------------------------------- recordings

@lru_cache(maxsize=4)
def recordings(split: str) -> tuple[Recording, ...]:
    """STEPS recordings of ``split`` (grouped-seed42 manifest; the calibration bag excluded)."""
    import json
    splits = steps_split(STEPS_DIR)
    excluded = set(json.loads((STEPS_DIR / "source.json").read_text()).get("excluded_recordings", []))
    names = sorted(n for n, s in splits.items() if s == split and n not in excluded)
    return tuple(_steps_recording(STEPS_DIR / "converted" / f"{n}.traj.parquet") for n in names)


def recording_windows(split: str, duration: float) -> list[tuple[str, float]]:
    """Non-overlapping ``duration`` windows ``(recording, t0)`` from each recording's start."""
    out = []
    for rec in recordings(split):
        lo, hi = rec.span
        t0 = lo
        while t0 + duration <= hi + 1e-6:
            out.append((rec.id, float(t0)))
            t0 += duration
    return out


def _tracks_in(tracks, t0: float, dt: float, steps: int):
    refs, valids = [], []
    for track in tracks:
        if track.t[-1] < t0 or track.t[0] > t0 + (steps - 1) * dt:
            continue
        xy, inside = resample(track, t0, dt, steps)
        if inside.sum() >= MIN_STEPS:
            refs.append(xy), valids.append(inside)
    return refs, valids


def recorded_pedestrians(recording: str, split: str, t0: float, duration: float, dt: float):
    rec = {r.id: r for r in recordings(split)}[recording]
    steps = int(round(duration / dt)) + 1
    return _tracks_in(rec.tracks.values(), t0, dt, steps)


@dataclass
class TrackBank:
    """Training tracks with their recording's arrival rate (tracks / s)."""
    rates: np.ndarray            # [R]
    tracks: list                 # per recording: list of Track

    @classmethod
    def from_split(cls, split: str = "train") -> "TrackBank":
        recs = recordings(split)
        rates = np.array([len(r.tracks) / max(1.0, r.span[1] - r.span[0]) for r in recs])
        return cls(rates, [list(r.tracks.values()) for r in recs])

    def pool(self, rate: float, neighbours: int) -> list:
        order = np.argsort(np.abs(np.log(self.rates + 1e-6) - math.log(rate + 1e-6)))[:neighbours]
        return [t for i in order for t in self.tracks[i]]


@lru_cache(maxsize=2)
def track_bank(split: str = "train") -> TrackBank:
    return TrackBank.from_split(split)


def synthetic_pedestrians(rng: np.random.Generator, duration: float, dt: float, *, rate: float | None = None,
                          neighbours: int = 10, burn_in: float | None = None, bank: TrackBank | None = None):
    """Poisson arrivals of re-timed training tracks (see the module docstring). Returns refs, valids, rate."""
    bank = bank or track_bank("train")
    if rate is None:
        rate = float(bank.rates[int(rng.integers(len(bank.rates)))])
    pool = bank.pool(rate, neighbours)
    lengths = np.array([t.t[-1] - t.t[0] for t in pool])
    burn = float(min(600.0, lengths.max())) if burn_in is None else float(burn_in)
    span = duration + burn
    n = int(rng.poisson(rate * span))
    arrivals = rng.uniform(-burn, duration, n)
    picks = rng.integers(len(pool), size=n)
    steps = int(round(duration / dt)) + 1
    refs, valids = [], []
    for a, i in zip(arrivals, picks):
        track = pool[int(i)]
        if a + lengths[i] < 0:
            continue
        xy, inside = resample(track, float(track.t[0] - a), dt, steps)
        if inside.sum() >= MIN_STEPS:
            refs.append(xy), valids.append(inside)
    return refs, valids, rate


# ----------------------------------------------------------------------------- scenes

def preferred_speeds(ref: np.ndarray, valid: np.ndarray, dt: float) -> np.ndarray:
    """Median recorded speed clipped to [0.5, 1.6] m/s (as ``RecordingPool``): SFM / ORCA preferred speed."""
    out = []
    for r, v in zip(ref, valid):
        step = np.linalg.norm(np.diff(r[v], axis=0), axis=-1) / dt
        out.append(float(np.clip(np.median(step) if len(step) else 1.0, 0.5, 1.6)))
    return np.asarray(out, np.float32)


def robot_start_goal(rng: np.random.Generator, ref: np.ndarray, valid: np.ndarray, attempts: int = 2000):
    clear, grid = clearance_map("model")
    x0, x1, y0, y1 = ROBOT_BOX
    here = ref[valid[:, 0], 0] if len(ref) else np.zeros((0, 2))
    for _ in range(attempts):
        p = rng.uniform([x0, y0], [x1, y1], (2, 2))
        if (lookup(grid, clear, p) < 0.8).any():
            continue
        d = float(np.linalg.norm(p[1] - p[0]))
        if not 8.0 <= d <= 14.0:
            continue
        if len(here) and (np.linalg.norm(here[:, None] - p[None], axis=-1) < 1.0).any():
            continue
        heading = math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0])
        return np.array([*p[0], heading], np.float32), p[1].astype(np.float32)
    raise RuntimeError("no free robot start / goal")


# ----------------------------------------------------------------------------- hard scenes

HARD_QUANTILE = 0.75        # dense: windows / training rates in the top quarter
HARD_LEG = (3.5, 7.0)       # robot start / goal distance from the crossing point (m)


@lru_cache(maxsize=8)
def dense_windows(split: str, duration: float, step: float = 10.0, quantile: float = HARD_QUANTILE):
    """``(recording, t0)`` windows of ``split`` (t0 every ``step`` s on the 2.5 Hz grid) whose mean number of people
    present is in the top ``1 - quantile`` of all such windows."""
    cands, score = [], []
    for rec in recordings(split):
        lo, hi = rec.span
        t = np.arange(lo, hi + 1e-6, 0.4)
        present = np.zeros(len(t))
        for tr in rec.tracks.values():
            present += (t >= tr.t[0]) & (t <= tr.t[-1])
        n = int(round(duration / 0.4))
        for t0 in np.arange(lo, hi - duration + 1e-6, step):
            i = int(round((t0 - lo) / 0.4))
            cands.append((rec.id, float(lo + i * 0.4)))
            score.append(present[i:i + n].mean())
    score = np.asarray(score)
    cut = np.quantile(score, quantile)
    return tuple(c for c, sc in zip(cands, score) if sc >= cut)


def crossing_points(ref: np.ndarray, valid: np.ndarray, dt: float, horizon: float = 30.0):
    """Places the robot should cross: centroids of standing groups (>= 2 people standing within 1.5 m of each
    other, stationary over the first ``horizon`` s) and the busiest junction (2 m cell with the most walking
    samples from >= 2 directions). Returns (groups [G, 2], junction [2] or None)."""
    k = min(ref.shape[1], int(round(horizon / dt)))
    groups = []
    if len(ref):
        r, v = ref[:, :k], valid[:, :k]
        here = v[:, 0] & v[:, -1]
        disp = np.linalg.norm(r[:, -1] - r[:, 0], axis=-1)
        stand = np.flatnonzero(here & (disp < 0.5))
        pts = r[stand, 0]
        used = np.zeros(len(stand), bool)
        for i in range(len(stand)):
            if used[i]:
                continue
            near = np.flatnonzero(np.linalg.norm(pts - pts[i], axis=-1) < 1.5)
            if len(near) >= 2:
                used[near] = True
                groups.append(pts[near].mean(0))
    junction = None
    if len(ref):
        step = np.diff(ref, axis=1)
        ok = valid[:, 1:] & valid[:, :-1] & (np.linalg.norm(step, axis=-1) / dt > 0.5)
        if ok.any():
            p = ref[:, 1:][ok]
            ang = np.arctan2(step[ok][:, 1], step[ok][:, 0])
            cell = np.floor(p / 2.0).astype(int)
            keys, inv, cnt = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
            inv = inv.ravel()
            best = None
            for c in np.argsort(-cnt)[:10]:
                a = ang[inv == c]
                spread = np.hypot(np.cos(a).mean(), np.sin(a).mean())   # < 0.7: several directions
                if spread < 0.7:
                    best = c
                    break
            best = int(np.argmax(cnt)) if best is None else int(best)
            junction = (keys[best] + 0.5) * 2.0
    return np.asarray(groups).reshape(-1, 2), junction


def hard_route(rng: np.random.Generator, ref: np.ndarray, valid: np.ndarray, dt: float, attempts: int = 3000):
    """Robot start / goal on a straight line through a standing group (probability 0.6 when there is one) or the
    busiest junction; both ends free (>= 0.8 m from plan obstacles, inside the robot box), >= 1 m from people at
    t = 0, the goal >= 1 m from anyone standing. Falls back to ``robot_start_goal``."""
    clear, grid = clearance_map("model")
    x0, x1, y0, y1 = ROBOT_BOX
    groups, junction = crossing_points(ref, valid, dt)
    targets = [("group", g) for g in groups] if len(groups) else []
    here = ref[valid[:, 0], 0] if len(ref) else np.zeros((0, 2))
    standing = ref[:, 0][valid[:, 0] & (np.linalg.norm(ref[:, -1] - ref[:, 0], axis=-1) < 0.5)] if len(ref) else here
    for _ in range(attempts):
        if targets and (junction is None or rng.random() < 0.6):
            kind, p = targets[int(rng.integers(len(targets)))]
        elif junction is not None:
            kind, p = "junction", junction
        else:
            break
        u = rng.normal(size=2)
        u /= np.linalg.norm(u)
        a, b = p - rng.uniform(*HARD_LEG) * u, p + rng.uniform(*HARD_LEG) * u
        ends = np.stack([a, b])
        if not ((ends[:, 0] >= x0) & (ends[:, 0] <= x1) & (ends[:, 1] >= y0) & (ends[:, 1] <= y1)).all():
            continue
        if (lookup(grid, clear, ends) < 0.8).any():
            continue
        if len(here) and (np.linalg.norm(here[:, None] - ends[None], axis=-1) < 1.0).any():
            continue
        if len(standing) and (np.linalg.norm(standing - b, axis=-1) < 1.0).any():
            continue
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        return np.array([*a, heading], np.float32), b.astype(np.float32), kind
    start, goal = robot_start_goal(rng, ref, valid)
    return start, goal, "random"


def atrium_scenario(rng: np.random.Generator, *, name: str, seed: int, dt: float = 0.1, duration: float = 300.0,
                    split: str = "test", mode: str | None = None, recording: str | None = None,
                    t0: float | None = None, rate: float | None = None, neighbours: int = 10,
                    hard: bool = False) -> Scenario:
    """One atrium scene (see the module docstring). ``mode`` defaults to synthetic for train, recorded otherwise.
    Recorded mode draws a random window of ``split`` unless ``recording`` / ``t0`` are given.

    ``hard``: a dense window (top quarter of mean people present; synthetic: an arrival rate from the top quarter of
    the training recordings) and a robot route through a standing group or the busiest junction (``hard_route``)."""
    mode = mode or ("synthetic" if split == "train" else "recorded")
    meta = {"map_id": 0, "pedestrian_walls": True, "mode": mode, "frame": "steps", "hard": bool(hard)}
    if hard and mode == "recorded" and recording is None:
        wins = dense_windows(split, float(duration))
        recording, t0 = wins[int(rng.integers(len(wins)))]
    if hard and mode == "synthetic" and rate is None:
        rates = track_bank("train").rates
        rate = float(rng.choice(rates[rates >= np.quantile(rates, HARD_QUANTILE)]))
    if mode == "recorded":
        if recording is None:
            recs = [r for r in recordings(split) if r.span[1] - r.span[0] >= duration]
            rec = recs[int(rng.integers(len(recs)))]
            recording, t0 = rec.id, float(rng.uniform(rec.span[0], rec.span[1] - duration))
            t0 = rec.span[0] + round((t0 - rec.span[0]) / 0.4) * 0.4     # on the STEPS 2.5 Hz grid
        refs, valids = recorded_pedestrians(recording, split, float(t0), duration, dt)
        meta.update(recording=recording, t0=float(t0))
    elif mode == "synthetic":
        # statistics always from the training recordings, whatever the split
        refs, valids, rate = synthetic_pedestrians(rng, duration, dt, rate=rate, neighbours=neighbours)
        meta.update(rate=float(rate))
    else:
        raise ValueError(f"atrium mode {mode!r}")
    steps = int(round(duration / dt)) + 1
    ref = np.stack(refs).astype(np.float32) if refs else np.zeros((0, steps, 2), np.float32)
    valid = np.stack(valids) if valids else np.zeros((0, steps), bool)
    if hard:
        start, goal, meta["route"] = hard_route(rng, ref, valid, dt)
    else:
        start, goal = robot_start_goal(rng, ref, valid)
    return Scenario(name, "atrium_hard" if hard else "atrium", seed, dt, duration, start, goal, ref, valid,
                    np.full(len(ref), PED_RADIUS, np.float32), preferred_speeds(ref, valid, dt),
                    np.zeros((0, 3), np.float32), wall_segments(), meta)
