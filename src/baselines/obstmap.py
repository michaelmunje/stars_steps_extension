"""Data-derived obstacle maps: obstacles = places near walking people where (moving) people never walk
(results/obstacle_maps_2026-12-07).

Rule (``MapSpec``; every knob is tuned against the aligned GDC floor plan on STEPS train recordings):

1. **Moving samples only.** Segments between consecutive recorded steps of a track (gap <= ``MAX_GAP`` steps) at
   ``V_MIN``-``V_MAX`` m/s, densified every ``DENSIFY`` m. Standing / seated people are agents, not obstacles, and
   the camera projection smears them radially, so their samples are not used as "visited".
2. **Visited** cell (``cell`` m grid): at least ``k`` distinct moving tracks passed through it.
3. **Walkable** = visited dilated by ``dilate`` m (a body radius: people keep that far from walls).
4. **Known region** where an unvisited cell is called an obstacle:
   * ``hull``: inside the convex hull of the visited cells (earlier walkability rule; the edge of the data is never
     an obstacle);
   * ``band``: within ``band`` m of a visited cell (the edge of the data *is* an obstacle: walls, but also camera
     field-of-view edges);
   * ``band_ends``: ``band`` minus "open" edges: cells within ``end_r`` m of a cell where at least ``end_k``
     tracks start or end (people enter / leave the camera view, or a doorway). An edge that people walk along but
     never cross is kept as an obstacle.
5. **Speckle removal**: obstacle components smaller than ``min_area`` m^2 are dropped.

Maps are ``walkmap.Grid`` objects in the recording's world frame, so they plug into ``walkmap.MapBank`` and the
egocentric patch input (``train_stars_ma --walk-maps <bank> --map-kind patch``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

DENSIFY, MAX_GAP, V_MIN, V_MAX, DT = 0.05, 2, 0.3, 3.0, 0.4
BOX = (-10.0, -10.0, 24.0, 25.0)        # STEPS frame (x0, y0, x1, y1), as the plan's 0.1 m occupancy grid


@dataclass(frozen=True)
class MapSpec:
    cell: float = 0.25
    k: int = 1
    dilate: float = 0.3
    region: str = "band_ends"     # hull | band | band_ends
    band: float = 1.0
    end_k: int = 3
    end_r: float = 1.0
    min_area: float = 0.0

    def name(self) -> str:
        return "_".join(f"{k}{v}" for k, v in asdict(self).items())


@dataclass
class Tracks:
    """Moving samples (densified), their track id and step; track endpoints (first / last recorded positions)."""
    pts: np.ndarray        # [M, 2] float32
    tid: np.ndarray        # [M] int64 (unique across recordings when concatenated with offsets)
    step: np.ndarray       # [M] int32 (segment start step)
    ends: np.ndarray       # [E, 2] float32
    end_step: np.ndarray   # [E] int32
    all_pts: np.ndarray    # [A, 2] float32: every recorded position (coverage only)

    @staticmethod
    def concat(parts: list["Tracks"]) -> "Tracks":
        off, tids = 0, []
        for p in parts:
            tids.append(p.tid + off)
            off += int(p.tid.max()) + 1 if len(p.tid) else 0
        cat = lambda a: np.concatenate([getattr(p, a) for p in parts]) if parts else np.zeros((0, 2), np.float32)
        return Tracks(cat("pts"), np.concatenate(tids) if parts else np.zeros(0, np.int64), cat("step"), cat("ends"),
                      cat("end_step"), cat("all_pts"))

    def select(self, lo: int | None = None, hi: int | None = None) -> "Tracks":
        """Samples / endpoints with step in [lo, hi)."""
        lo = -10 ** 9 if lo is None else lo
        hi = 10 ** 9 if hi is None else hi
        m, e = (self.step >= lo) & (self.step < hi), (self.end_step >= lo) & (self.end_step < hi)
        return Tracks(self.pts[m], self.tid[m], self.step[m], self.ends[e], self.end_step[e], self.all_pts[:0])


def tracks_from_frame(tid: np.ndarray, step: np.ndarray, xy: np.ndarray, min_len: int = 3) -> Tracks:
    """``tid, step, xy`` sorted by (track, step)."""
    ok = np.isfinite(xy).all(1)
    gap = np.diff(step)
    seg = (tid[1:] == tid[:-1]) & (gap <= MAX_GAP) & ok[1:] & ok[:-1]
    v = np.linalg.norm(xy[1:] - xy[:-1], axis=1) / np.maximum(gap, 1) / DT
    seg &= (v >= V_MIN) & (v <= V_MAX)
    a, b = xy[:-1][seg], xy[1:][seg]
    n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / DENSIFY).astype(np.int64))
    rep = np.repeat(np.arange(len(n)), n)
    t = (np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)) / n[rep]
    pts = a[rep] + t[:, None] * (b - a)[rep]
    # endpoints of tracks long enough to be real (>= min_len recorded steps)
    first = np.r_[True, tid[1:] != tid[:-1]]
    last = np.r_[tid[1:] != tid[:-1], True]
    length = np.diff(np.r_[np.flatnonzero(first), len(tid)])
    long_ = np.repeat(length >= min_len, length)
    e = (first | last) & long_ & ok
    return Tracks(pts.astype(np.float32), tid[:-1][seg][rep].astype(np.int64), step[:-1][seg][rep].astype(np.int32),
                  xy[e].astype(np.float32), step[e].astype(np.int32), xy[ok].astype(np.float32))


def frame_of(cell: float, box=BOX):
    x0, y0, x1, y1 = box
    return x0, y0, int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))


def cell_index(pts: np.ndarray, frame, cell: float):
    x0, y0, nx, ny = frame
    ix = np.floor((pts[:, 0] - x0) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - y0) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return iy[ok] * nx + ix[ok], ok


def track_counts(tr: Tracks, cell: float, frame=None) -> np.ndarray:
    """[ny, nx] number of distinct moving tracks through each cell."""
    frame = frame or frame_of(cell)
    idx, ok = cell_index(tr.pts, frame, cell)
    key = np.unique(tr.tid[ok] * (frame[2] * frame[3]) + idx)
    return np.bincount(key % (frame[2] * frame[3]), minlength=frame[2] * frame[3]).reshape(frame[3], frame[2])


def end_counts(tr: Tracks, cell: float, frame=None) -> np.ndarray:
    frame = frame or frame_of(cell)
    idx, _ = cell_index(tr.ends, frame, cell)
    return np.bincount(idx, minlength=frame[2] * frame[3]).reshape(frame[3], frame[2])


def disk(radius_cells: float) -> np.ndarray:
    r = int(math.floor(radius_cells + 1e-9))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= radius_cells ** 2 + 1e-9


def _dilate(m: np.ndarray, radius_cells: float) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    if radius_cells < 1:
        return m.copy()
    return binary_dilation(m, structure=disk(radius_cells))


def _hull(mask: np.ndarray) -> np.ndarray:
    from scipy.spatial import Delaunay
    iy, ix = np.nonzero(mask)
    if len(ix) < 3:
        return np.zeros_like(mask)
    tri = Delaunay(np.stack([ix, iy], 1).astype(float))
    gy, gx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    return (tri.find_simplex(np.stack([gx.ravel(), gy.ravel()], 1).astype(float)) >= 0).reshape(mask.shape)


def build(spec: MapSpec, counts: np.ndarray, ends: np.ndarray | None, frame) -> "object":
    """``walkmap.Grid`` from distinct-track ``counts`` and endpoint counts ``ends`` (both [ny, nx] on ``frame``)."""
    from scipy.ndimage import label
    from baselines.walkmap import Grid

    c = spec.cell
    visited = counts >= spec.k
    walkable = _dilate(visited, spec.dilate / c)
    seen = counts >= 1
    if spec.region == "hull":
        known = _hull(seen)
    else:
        known = _dilate(seen, spec.band / c)
        if spec.region == "band_ends":
            known &= ~_dilate(ends >= spec.end_k, spec.end_r / c)
    obstacle = known & ~walkable
    if spec.min_area > 0:
        lab, n = label(obstacle)
        if n:
            area = np.bincount(lab.ravel(), minlength=n + 1) * c * c
            obstacle &= (area >= spec.min_area)[lab]
    return Grid(frame[0], frame[1], c, obstacle, walkable, known)


def build_from_tracks(spec: MapSpec, tr: Tracks, frame=None):
    frame = frame or frame_of(spec.cell)
    return build(spec, track_counts(tr, spec.cell, frame), end_counts(tr, spec.cell, frame), frame)
