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


# ----------------------------------------------------------------------------- STEPS-frame grids for models / metrics

STEPS_OCC = ROOT / "experiments/floorplan/steps_frame_occupancy_0p1.npz"
PLAN_BANK = ROOT / "experiments/floorplan/plan_bank.pt"


def steps_grid(kind: str = "model"):
    """``walkmap.Grid`` in the STEPS frame (0.1 m) from the aligned plan.

    * ``model``: obstacle = wall or behind (non-floor); single thin lines are walkable (user decision 2026-12-04).
    * ``wall``: obstacle = wall only (wall-violation metric, primary; test-time wall constraint).
    * ``wall_thin``: wall or single thin line (wall-violation metric, secondary)."""
    from baselines.walkmap import Grid

    z = np.load(STEPS_OCC)
    cls = z["cls"]
    obstacle = {"model": np.isin(cls, (WALL, BEHIND)), "wall": cls == WALL, "wall_thin": np.isin(cls, (WALL, THIN))}[kind]
    return Grid(float(z["x0"]), float(z["y0"]), float(z["res"]), obstacle, ~obstacle, np.ones_like(obstacle))


def build_plan_bank(path: Path = PLAN_BANK) -> None:
    """MapBank with the single STEPS map (``steps_grid('model')``) and an index in the walkability format (every
    STEPS recording -> map 0 for all time folds; ``steps`` -> 0), usable with ``train_stars_ma --walk-maps``."""
    import pandas as pd
    import torch
    from baselines.walkmap import MapBank

    recs = pd.read_csv(ROOT / "datasets/steps/split_manifests/grouped-seed42.csv")
    recs = recs[recs.dataset == "steps"].recording
    index = {"steps": 0, **{f"edges|steps|{r}": [] for r in recs}, **{f"steps|{r}|0": 0 for r in recs}}
    torch.save({"bank": MapBank([steps_grid("model")]).state(), "index": index,
                "rule": {"source": "results/floorplan_2026-12-04 (aligned GDC plan, wall + behind, 0.1 m)"}}, path)


class WallConstraint:
    """Test-time wall constraint (closed-loop executor, ``sim.Stars.with_executor``; off unless requested).

    Each executed step ``cur -> nxt`` (``nxt`` = the plan's first step, or an inner executor's output) is walked in
    ``SUB`` m sub-steps against the signed clearance ``d`` = distance to the nearest wall cell (``steps_grid('wall')``;
    the single line at STEPS x ~ 0 is not a wall). The step is cut where ``d`` would drop below ``CLEAR`` and the
    rest of it slides along the wall: its component along the outward normal (gradient of ``d``) is removed when it
    points into the wall, and the slide is cut again (no second slide) where it would go below ``CLEAR``. Agents
    already closer than ``CLEAR`` (e.g. starting inside a wall) may only move to larger ``d``. Records, per step,
    which agents were modified (> 1 mm) and which slid."""

    CLEAR, SUB = 0.1, 0.02

    def __init__(self, inner=None, grid=None):
        from scipy.ndimage import distance_transform_edt
        self.inner = inner
        g = grid or steps_grid("wall")
        self.x0, self.y0, self.res = g.x0, g.y0, g.res
        out = distance_transform_edt(~g.obstacle) * g.res
        inside = distance_transform_edt(g.obstacle) * g.res
        self.d = (out - inside).astype(np.float64)               # > 0 free, < 0 inside a wall cell
        gy, gx = np.gradient(self.d, g.res)
        self.gx, self.gy = gx, gy
        self.modified, self.slid = [], []

    def _lookup(self, img, p):
        from scipy.ndimage import map_coordinates
        c = np.stack([(p[..., 1] - self.y0) / self.res - 0.5, (p[..., 0] - self.x0) / self.res - 0.5])
        return map_coordinates(img, c.reshape(2, -1), order=1, mode="nearest").reshape(p.shape[:-1])

    def start(self, x):
        self.agents = np.asarray(x["agents"], bool)
        self.modified, self.slid = [], []
        return self.inner.start(x) if self.inner is not None else None

    def _walk(self, a, b, d0):
        """Furthest point along a -> b (sub-steps) keeping d >= CLEAR (or d not decreasing when d0 < CLEAR)."""
        L = np.linalg.norm(b - a, axis=-1)
        n = min(400, max(1, int(np.ceil(L.max() / self.SUB)))) if len(L) else 1   # steps > 8 m: coarser sub-steps
        t = np.linspace(0, 1, n + 1)[1:]
        pts = a[:, None] + t[None, :, None] * (b - a)[:, None]          # [M, n, 2]
        d = self._lookup(self.d, pts)
        floor = np.minimum(d0, self.CLEAR)[:, None]
        bad = d < floor - 1e-9
        first = np.where(bad.any(1), bad.argmax(1), n)                 # index of the first bad sub-step
        frac = np.where(first > 0, t[np.clip(first - 1, 0, n - 1)], 0.0)
        frac = np.where(first == n, 1.0, frac)
        return a + frac[:, None] * (b - a), first < n

    def step(self, state, cur, plan, node_mask):
        import torch
        if self.inner is not None:
            nxt, state = self.inner.step(state, cur, plan, node_mask)
        else:
            nxt = plan[:, :, 0]
        c = cur.detach().double().cpu().numpy()
        p = nxt.detach().double().cpu().numpy()
        B, N = c.shape[:2]
        flat_c, flat_p = c.reshape(-1, 2), p.reshape(-1, 2)
        act = self.agents[:, :N].reshape(-1) if self.agents.shape[1] >= N else np.ones(B * N, bool)
        out = flat_p.copy()
        slid = np.zeros(B * N, bool)
        idx = np.flatnonzero(act & np.isfinite(flat_p).all(1) & np.isfinite(flat_c).all(1))
        if len(idx):
            a, b = flat_c[idx], flat_p[idx]
            d0 = self._lookup(self.d, a)
            q, hit = self._walk(a, b, d0)
            res = b.copy()
            res[~hit] = b[~hit]
            if hit.any():
                h = np.flatnonzero(hit)
                rest = b[h] - q[h]
                nrm = np.stack([self._lookup(self.gx, q[h]), self._lookup(self.gy, q[h])], -1)
                nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
                into = np.minimum((rest * nrm).sum(-1), 0.0)
                slide = rest - into[:, None] * nrm
                q2, _ = self._walk(q[h], q[h] + slide, self._lookup(self.d, q[h]))
                res[h] = q2
                slid[idx[h]] = np.linalg.norm(q2 - q[h], axis=-1) > 1e-3
            out[idx] = res
        moved = np.linalg.norm(out - flat_p, axis=-1) > 1e-3
        self.modified.append(moved.reshape(B, N))
        self.slid.append(slid.reshape(B, N))
        return torch.as_tensor(out.reshape(B, N, 2), dtype=nxt.dtype, device=nxt.device), state


class WaypointGoals:
    """Geodesic waypoint goals for goal-conditioned STREAM (results/model_fixes_2026-12-07, W4; off unless requested via
    ``sim.Stars.with_goal_fn``). Every step, an agent whose straight line to its goal crosses a plan obstacle
    (``steps_grid('model')``: wall or non-floor) gets instead the farthest point, within ``AHEAD`` m of path length,
    of the shortest 8-connected grid path to the goal that it can see in a straight line. The path avoids cells closer
    than ``INFLATE`` m to an obstacle (start / goal cells there are snapped to the nearest such free cell). Agents with
    a clear line of sight keep the original goal, so scenes without obstacles in the way are unchanged. No retraining:
    the model only reads a different goal."""

    AHEAD, INFLATE, LOS_STEP = 4.0, 0.2, 0.05

    def __init__(self, grid=None, ahead: float | None = None, far: bool = False):
        from scipy import sparse
        from scipy.ndimage import distance_transform_edt
        g = grid or steps_grid("model")
        self.g, self.ahead = g, self.AHEAD if ahead is None else ahead
        ny, nx = g.obstacle.shape
        self.shape = (ny, nx)
        free = distance_transform_edt(~g.obstacle) * g.res > self.INFLATE
        self.free = free
        _, (self.snap_y, self.snap_x) = distance_transform_edt(~free, return_indices=True)
        idx = np.arange(ny * nx).reshape(ny, nx)
        rows, cols, w = [], [], []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = free[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
            b = free[max(0, dy):, max(0, dx):][:a.shape[0], :a.shape[1]] if dx >= 0 else \
                free[max(0, dy):, :nx + dx][:a.shape[0], :a.shape[1]]
            ia = idx[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
            ib = idx[max(0, dy):, max(0, dx):][:a.shape[0], :a.shape[1]] if dx >= 0 else \
                idx[max(0, dy):, :nx + dx][:a.shape[0], :a.shape[1]]
            ok = a & b
            rows.append(ia[ok])
            cols.append(ib[ok])
            w.append(np.full(int(ok.sum()), g.res * (2 ** 0.5 if dx and dy else 1.0)))
        r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        self.graph = sparse.csr_matrix((np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                                       shape=(ny * nx, ny * nx))
        self.far = far          # True: keep the remaining geodesic distance (waypoint direction, goal distance)
        self.cache = {}
        self.replaced = []       # per call: share of finite agents whose goal was replaced

    def _cell(self, p):
        ny, nx = self.shape
        ix = np.clip(np.floor((p[..., 0] - self.g.x0) / self.g.res).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.floor((p[..., 1] - self.g.y0) / self.g.res).astype(np.int64), 0, ny - 1)
        return self.snap_y[iy, ix], self.snap_x[iy, ix]

    def _centre(self, iy, ix):
        return np.stack([self.g.x0 + (ix + 0.5) * self.g.res, self.g.y0 + (iy + 0.5) * self.g.res], -1)

    def _tree(self, goal):
        from scipy.sparse.csgraph import dijkstra
        gy, gx = self._cell(goal)
        key = int(gy) * self.shape[1] + int(gx)
        if key not in self.cache:
            if len(self.cache) > 512:
                self.cache.clear()
            _, pred = dijkstra(self.graph, directed=False, indices=key, return_predecessors=True)
            self.cache[key] = pred
        return key, self.cache[key]

    def visible(self, a, b):
        """[M] straight segments a -> b free of plan obstacles (``LOS_STEP`` m samples)."""
        L = np.linalg.norm(b - a, axis=-1)
        n = max(2, int(np.ceil(np.nanmax(L, initial=0.0) / self.LOS_STEP)) + 1)
        t = np.linspace(0, 1, n)
        pts = a[:, None] + t[None, :, None] * (b - a)[:, None]
        return ~self.g.lookup(pts).any(-1)

    def waypoint(self, pos, goal):
        key, pred = self._tree(goal)
        sy, sx = self._cell(pos)
        node, path = int(sy) * self.shape[1] + int(sx), []
        while node != key and node >= 0 and len(path) < 20000:
            path.append(node)
            node = int(pred[node])
        if node < 0:                     # unreachable: keep the goal
            return goal
        path.append(key)
        pts = self._centre(*np.divmod(np.array(path), self.shape[1]))
        arc = np.concatenate([[np.linalg.norm(pts[0] - pos)], np.linalg.norm(np.diff(pts, axis=0), axis=-1)]).cumsum()
        if arc[-1] <= self.ahead and self.visible(pos[None], goal[None])[0]:
            return goal
        cand = np.flatnonzero(arc <= self.ahead)
        if not len(cand):
            return pts[0]
        vis = self.visible(np.repeat(pos[None], len(cand), 0), pts[cand])
        wp = pts[cand[np.flatnonzero(vis)[-1]]] if vis.any() else pts[cand[0]]
        if self.far:   # same direction, but as far away as the goal is along the path (no early "arrival" cue)
            d = wp - pos
            return pos + d / max(np.linalg.norm(d), 1e-9) * arc[-1]
        return wp

    def __call__(self, k, pos, goal):
        pos, goal = np.asarray(pos, float), np.asarray(goal, float)
        out = goal.copy()
        flat_p, flat_g, flat_o = pos.reshape(-1, 2), goal.reshape(-1, 2), out.reshape(-1, 2)
        ok = np.isfinite(flat_p).all(1) & np.isfinite(flat_g).all(1)
        idx = np.flatnonzero(ok)
        blocked = idx[~self.visible(flat_p[idx], flat_g[idx])] if len(idx) else idx
        for i in blocked:
            flat_o[i] = self.waypoint(flat_p[i], flat_g[i])
        self.replaced.append(len(blocked) / max(1, len(idx)))
        return out
