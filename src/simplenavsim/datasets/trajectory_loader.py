"""Recorded STEPS pedestrian trajectories as recorded-traffic scenarios.

Tracks are resampled onto the simulation grid by linear interpolation; gaps longer than
``max_gap`` seconds split a track (the pedestrian leaves and re-enters). ``RecordingPool``
assigns whole recordings to train / val / test from STEPS's grouped split manifest, so
overlapping windows of one recording never cross splits.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simplenavsim.core.geometry import rectangle_segments
from simplenavsim.core.scenarios import PED_RADIUS, Scenario

STEPS_HZ = 2.5


@dataclass
class Track:
    t: np.ndarray    # [N] seconds, increasing
    xy: np.ndarray   # [N, 2]


@dataclass
class Recording:
    id: str
    tracks: dict[str, Track]

    @property
    def span(self) -> tuple[float, float]:
        return (min(float(tr.t[0]) for tr in self.tracks.values()), max(float(tr.t[-1]) for tr in self.tracks.values()))


def _steps_recording(path: Path) -> Recording:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["track_id", "step", "x", "y"]).to_pandas()
    tracks = {}
    for track_id, group in table.groupby("track_id"):
        group = group.sort_values("step")
        tracks[str(track_id)] = Track(group["step"].to_numpy(np.float64) / STEPS_HZ,
                                      group[["x", "y"]].to_numpy(np.float64))
    return Recording(path.name.removesuffix(".traj.parquet"), tracks)


def steps_split(dataset_dir) -> dict[str, str]:
    """Recording -> split from STEPS's grouped split manifest."""
    manifest = Path(dataset_dir) / "split_manifests" / "grouped-seed42.json"
    records = json.loads(manifest.read_text())["records"]
    return {r["recording"]: r["split"] for r in records}


def resample(track: Track, t0: float, dt: float, steps: int, max_gap: float = 1.0):
    """Positions ``[steps, 2]`` on ``t0 + k dt`` and presence ``[steps]`` (inside the track, no long gap)."""
    t = t0 + np.arange(steps) * dt
    inside = (t >= track.t[0]) & (t <= track.t[-1])
    xy = np.stack([np.interp(t, track.t, track.xy[:, i]) for i in range(2)], -1)
    gaps = np.diff(track.t) > max_gap
    if gaps.any():
        index = np.searchsorted(track.t, t, side="right") - 1
        in_gap = np.zeros_like(inside)
        valid_index = (index >= 0) & (index < len(gaps))
        in_gap[valid_index] = gaps[index[valid_index]]
        inside &= ~in_gap
    return xy.astype(np.float32), inside


class RecordingPool:
    """Recordings grouped by split; draws recorded-traffic scenarios for ``scenarios.make_scenario``."""

    def __init__(self, recordings: list[Recording], splits: dict[str, str], *, max_pedestrians: int = 40, min_pedestrians: int = 3, wall_margin: float = 2.0,
                 window_candidates: int = 8) -> None:
        self.by_split: dict[str, list[Recording]] = {"train": [], "val": [], "test": []}
        for rec in recordings:
            self.by_split.setdefault(splits[rec.id], []).append(rec)
        self.max_pedestrians, self.min_pedestrians, self.wall_margin = max_pedestrians, min_pedestrians, wall_margin
        self.window_candidates = window_candidates

    @classmethod
    def from_steps(cls, dataset_dir, *, limit_per_split: int | None = None, **kwargs) -> "RecordingPool":
        dataset_dir = Path(dataset_dir)
        splits = steps_split(dataset_dir)
        excluded = set(json.loads((dataset_dir / "source.json").read_text()).get("excluded_recordings", []))
        chosen, counts = [], {}
        for name, split in sorted(splits.items()):
            if name in excluded:
                continue
            if limit_per_split and counts.get(split, 0) >= limit_per_split:
                continue
            counts[split] = counts.get(split, 0) + 1
            chosen.append(_steps_recording(dataset_dir / "converted" / f"{name}.traj.parquet"))
        return cls(chosen, splits, **kwargs)

    def _window(self, rec, t0, dt, steps, duration):
        refs, valids = [], []
        for track in rec.tracks.values():
            if track.t[-1] < t0 or track.t[0] > t0 + duration:
                continue
            xy, inside = resample(track, t0, dt, steps)
            if inside.sum() >= 5:
                refs.append(xy), valids.append(inside)
        return refs, valids

    def _dense(self, rng, recordings, dt, steps, duration, *, windows: int = 24, angles: int = 6,
               near: float = 1.5):
        """policy-v2 ``recorded_dense``: in one random recording, among ``windows`` random windows x ``angles`` route angles (same route
        rule as ``scenario``: through the mid-window crowd centre, 0.9 x the occupied half-extent each way), the
        admissible route with the most person-steps within ``near`` m of the robot's straight line."""
        best = None
        rec = recordings[int(rng.integers(len(recordings)))]      # one recording per scene: keeps them diverse
        for _ in range(windows):
            lo, hi = rec.span
            if hi - lo < duration:
                continue
            t0 = float(rng.uniform(lo, hi - duration))
            refs, valids = self._window(rec, t0, dt, steps, duration)
            if len(refs) < self.min_pedestrians:
                continue
            ref, valid = np.stack(refs), np.stack(valids)
            occupied = ref[valid]
            low, high = np.percentile(occupied, 5, axis=0), np.percentile(occupied, 95, axis=0)
            middle = valid[:, steps // 3: 2 * steps // 3]
            center = ref[:, steps // 3: 2 * steps // 3][middle].mean(0) if middle.any() else (low + high) / 2
            half = np.maximum((high - low) / 2, 2.0)
            for angle in rng.uniform(0, 2 * np.pi, angles):
                direction = np.array([np.cos(angle), np.sin(angle)])
                reach = float(np.linalg.norm(half * direction)) * 0.9
                start, goal = center - reach * direction, center + reach * direction
                if (np.linalg.norm(ref[:, 0] - start, axis=-1)[valid[:, 0]] < 1.0).any():
                    continue
                if (np.linalg.norm(occupied - goal, axis=-1) < 1.0).any():
                    continue
                seg = goal - start
                u = np.clip(((occupied - start) @ seg) / (seg @ seg), 0.0, 1.0)
                dist = np.linalg.norm(occupied - (start + u[:, None] * seg), axis=-1)
                score = int((dist < near).sum())
                if best is None or score > best[0]:
                    best = (score, rec, t0, ref, valid, low, high, start, goal, direction)
        return best

    def scenario(self, rng: np.random.Generator, *, name: str, seed: int, dt: float, duration: float,
                 split: str, attempts: int = 50, dense: bool = False) -> Scenario:
        recordings = self.by_split.get(split) or []
        if not recordings:
            raise ValueError(f"No {split} recordings in the pool")
        steps = int(round(duration / dt)) + 1
        for _ in range(attempts if not dense else 0):
            # Busiest of a few random windows: recorded scenes should actually involve pedestrians.
            best = None
            for _ in range(self.window_candidates):
                rec = recordings[int(rng.integers(len(recordings)))]
                lo, hi = rec.span
                if hi - lo < duration:
                    continue
                t0 = float(rng.uniform(lo, hi - duration))
                refs, valids = [], []
                for track in rec.tracks.values():
                    if track.t[-1] < t0 or track.t[0] > t0 + duration:
                        continue
                    xy, inside = resample(track, t0, dt, steps)
                    if inside.sum() >= 5:
                        refs.append(xy), valids.append(inside)
                score = sum(int(v.sum()) for v in valids)
                if len(refs) >= self.min_pedestrians and (best is None or score > best[0]):
                    best = (score, rec, t0, refs, valids)
            if best is None:
                continue
            _, rec, t0, refs, valids = best
            ref, valid = np.stack(refs), np.stack(valids)
            occupied = ref[valid]
            low, high = np.percentile(occupied, 5, axis=0), np.percentile(occupied, 95, axis=0)
            # Route through where the crowd is mid-window, across the occupied area.
            middle = valid[:, steps // 3: 2 * steps // 3]
            center = ref[:, steps // 3: 2 * steps // 3][middle].mean(0) if middle.any() else (low + high) / 2
            half = np.maximum((high - low) / 2, 2.0)
            angle = rng.uniform(0, 2 * np.pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
            reach = float(np.linalg.norm(half * direction)) * 0.9
            start, goal = center - reach * direction, center + reach * direction
            if (np.linalg.norm(ref[:, 0] - start, axis=-1)[valid[:, 0]] < 1.0).any():
                continue
            # The goal must be reachable: not next to someone (standing pedestrians in a learned
            # crowd do not yield, and a goal inside a group cannot be reached safely).
            if (np.linalg.norm(occupied - goal, axis=-1) < 1.0).any():
                continue
            return self._finish(name, seed, dt, duration, rec, t0, ref, valid, low, high, start, goal, direction, {})
        for _ in range(attempts if dense else 0):
            best = self._dense(rng, recordings, dt, steps, duration)
            if best is None:
                continue
            score, rec, t0, ref, valid, low, high, start, goal, direction = best
            return self._finish(name, seed, dt, duration, rec, t0, ref, valid, low, high, start, goal, direction,
                                {"near_path_person_steps": score})
        raise RuntimeError(f"Could not draw a recorded scenario from {split} recordings after {attempts} attempts")

    def _finish(self, name, seed, dt, duration, rec, t0, ref, valid, low, high, start, goal, direction, extra):
        # Keep the pedestrians nearest to the robot's straight path.
        seg = goal - start
        cross = lambda d: np.abs(seg[0] * d[:, 1] - seg[1] * d[:, 0]) / np.linalg.norm(seg)
        path_distance = np.array([np.min(cross(r[v] - start)) for r, v in zip(ref, valid)])
        keep = np.argsort(path_distance)[: self.max_pedestrians]
        ref, valid = ref[keep], valid[keep]
        speeds = []
        for r, v in zip(ref, valid):
            step = np.linalg.norm(np.diff(r[v], axis=0), axis=-1) / dt
            speeds.append(float(np.clip(np.median(step) if len(step) else 1.0, 0.5, 1.6)))
        x0, y0 = np.minimum(low, np.minimum(start, goal)) - self.wall_margin
        x1, y1 = np.maximum(high, np.maximum(start, goal)) + self.wall_margin
        heading = float(np.arctan2(direction[1], direction[0]))
        return Scenario(name, "recorded", seed, dt, duration,
                        np.array([*start, heading], np.float32), goal.astype(np.float32), ref, valid,
                        np.full(len(ref), PED_RADIUS, np.float32), np.asarray(speeds, np.float32),
                        np.zeros((0, 3), np.float32), np.asarray(rectangle_segments(x0, y0, x1, y1), np.float32),
                        # The box bounds the robot's arena; recorded people cross it.
                        {"recording": rec.id, "t0": t0, "pedestrian_walls": False, **extra})
