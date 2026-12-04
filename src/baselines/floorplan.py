"""Floor-plan occupancy for the STEPS atrium (GDC 2.100), built from ``experiments/floorplan/plan_layers.npz``.

Classes on a raster (``RES`` = 0.05 m for alignment / metrics):

* ``wall``   - thick solids: drawn lines (one cell wide) plus the thin cavities they enclose (double-line wall
  interiors, column interiors: enclosed free components with a maximum inscribed radius < ``CAVITY_R``), kept
  where a 3 x 3 cell opening survives (>= 0.15 m thick).
* ``thin``   - single drawn lines in the open space (glazing, railings, overhead / floor-edge lines, counters):
  ambiguous, reported separately, not used as walls for the fit.
* ``open``   - the non-wall component reachable from the 2.100 label with door symbols treated as closed (atrium,
  corridors, stair runs); single lines do not split it.
* ``behind`` - free space reachable only through a door (rooms behind door symbols) or not at all (shafts), and
  the two exterior areas outside the atrium's curtain walls (``EXTERIOR_SEEDS``).

Stair tread lines and room labels are not walls. Door symbols are not walls (a doorway is passable), they only
separate ``open`` from ``behind``.

The plan frame is metres with X east, Y north. ``Similarity`` maps STEPS ground-plane coordinates to the plan
frame and back.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ROOT / "experiments/floorplan/plan_layers.npz"
RES, LINE_W, CAVITY_R = 0.05, 0.10, 0.30
# Not floor of the building interior: the two large unlabelled rectangles either side of the atrium, outside its
# curtain walls (west: beyond the glazed wall and the double-door vestibule; east: beyond the glazed wall with doors,
# a terrace with free-standing columns), plus the outdoors west of the building. Seed points (plan metres);
# flood-filled with every drawn line as a barrier.
EXTERIOR_SEEDS = ((48.0, -58.0), (86.0, -58.0), (39.0, -60.0))
WALL, OPEN, BEHIND, THIN = 1, 0, 2, 3


def raster_segments(seg: np.ndarray, x0: float, y0: float, nx: int, ny: int, res: float, width: float) -> np.ndarray:
    """Boolean [ny, nx] mask of cells within ``width / 2`` of any segment."""
    from scipy.ndimage import binary_dilation

    m = np.zeros((ny, nx), bool)
    if len(seg):
        L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
        n = np.maximum(2, np.ceil(L / (res / 4)).astype(int) + 1)
        t = np.concatenate([np.linspace(0, 1, k) for k in n])
        rep = np.repeat(np.arange(len(seg)), n)
        px = seg[rep, 0] + t * (seg[rep, 2] - seg[rep, 0])
        py = seg[rep, 1] + t * (seg[rep, 3] - seg[rep, 1])
        ix, iy = np.floor((px - x0) / res).astype(int), np.floor((py - y0) / res).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        m[iy[ok], ix[ok]] = True
    r = width / 2 / res
    if r >= 1:
        k = int(math.floor(r))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        m = binary_dilation(m, structure=(xx ** 2 + yy ** 2) <= r * r + 1e-9)
    return m


@dataclass
class PlanRaster:
    x0: float
    y0: float
    res: float
    cls: np.ndarray            # [ny, nx] uint8 (WALL / OPEN / BEHIND / THIN), index [iy, ix]

    @property
    def extent(self):
        ny, nx = self.cls.shape
        return (self.x0, self.x0 + nx * self.res, self.y0, self.y0 + ny * self.res)

    def lookup(self, xy: np.ndarray, outside: int = BEHIND) -> np.ndarray:
        ny, nx = self.cls.shape
        ix = np.floor((xy[..., 0] - self.x0) / self.res).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.y0) / self.res).astype(np.int64)
        ins = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        out = np.full(xy.shape[:-1], outside, np.uint8)
        out[ins] = self.cls[iy[ins], ix[ins]]
        return out


def build_plan_raster(res: float = RES, layers: Path = LAYERS) -> PlanRaster:
    from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, label, maximum

    z = np.load(layers)
    rx0, ry0, rx1, ry1 = [float(v) for v in z["roi"]]
    x0, y0 = math.floor(rx0), math.floor(ry0)
    nx, ny = int(math.ceil((rx1 - x0) / res)), int(math.ceil((ry1 - y0) / res))
    lines = raster_segments(z["line"], x0, y0, nx, ny, res, 0.0)          # 1-cell, 8-connected
    doors = raster_segments(z["door"], x0, y0, nx, ny, res, LINE_W)
    # thin enclosed components of the line complement (4-connected) -> solid
    lab, n = label(~lines)
    dist = distance_transform_edt(~lines) * res
    rmax = maximum(dist, lab, index=np.arange(1, n + 1))
    cavity = np.isin(lab, 1 + np.flatnonzero(rmax < CAVITY_R))
    solid = lines | cavity
    # thick (double-line walls, columns, filled cavities) vs single drawn lines (glazing / railing / overhead /
    # floor-edge lines: ambiguous, kept as their own class)
    thick = binary_opening(solid, structure=np.ones((3, 3), bool))
    thin = solid & ~thick
    # open space: not thick, door symbols closed, connected to the 2.100 label (single lines do not partition it)
    free = ~thick & ~binary_dilation(doors, iterations=1)
    lab2, _ = label(free)
    sx, sy = z["atrium_label"]
    win = lab2[int((sy - 1 - y0) / res):int((sy + 1 - y0) / res), int((sx - 1 - x0) / res):int((sx + 1 - x0) / res)]
    seed = np.bincount(win[win > 0]).argmax()      # dominant free component within 1 m of the label
    cls = np.full((ny, nx), BEHIND, np.uint8)
    cls[lab2 == seed] = OPEN
    lab3, _ = label(~(thick | thin | binary_dilation(doors, iterations=1)))
    for ex, ey in EXTERIOR_SEEDS:
        k = lab3[int((ey - y0) / res), int((ex - x0) / res)]
        if k > 0:
            cls[lab3 == k] = BEHIND
    cls[thin & (cls == OPEN)] = THIN
    cls[thick] = WALL
    return PlanRaster(float(x0), float(y0), res, cls)


@dataclass
class Similarity:
    """plan = scale * R(theta) * diag(1, reflect) * steps + (tx, ty)."""
    theta: float
    tx: float
    ty: float
    scale: float = 1.0
    reflect: int = 1           # +1 proper, -1 mirrored (y flipped before the rotation)

    def matrix(self) -> np.ndarray:
        c, s = math.cos(self.theta), math.sin(self.theta)
        return self.scale * np.array([[c, -s], [s, c]]) @ np.diag([1.0, float(self.reflect)])

    def to_plan(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy) @ self.matrix().T + np.array([self.tx, self.ty])

    def to_steps(self, xy: np.ndarray) -> np.ndarray:
        return (np.asarray(xy) - np.array([self.tx, self.ty])) @ np.linalg.inv(self.matrix()).T

    def save(self, path: Path, **extra) -> None:
        d = asdict(self) | {"theta_deg": math.degrees(self.theta), "matrix": self.matrix().tolist(),
                            "convention": "plan_xy = matrix @ steps_xy + [tx, ty]; plan X east, Y north, metres"}
        Path(path).write_text(json.dumps(d | extra, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Similarity":
        d = json.loads(Path(path).read_text())
        return cls(d["theta"], d["tx"], d["ty"], d["scale"], d["reflect"])
