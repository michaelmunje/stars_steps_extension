"""Approximate static-obstacle ("walkability") maps from where pedestrians walk, and per-agent ray features.

Map rule (results/walkability_2026-12-04/README.md):

* Every source track is densified (consecutive recorded steps at most ``MAX_GAP`` apart are joined by straight
  segments sampled every ``DENSIFY`` m) and rasterised on a ``RES`` = 0.25 m grid (cell visited if any sample
  falls in it).
* Walkable = visited cells dilated by ``DILATE`` = 0.3 m (one body radius; a disk of cell centres).
* Obstacle (non-walkable) = a cell that is *inside the convex hull of the source samples* and not walkable.
  Cells outside the hull (scene borders never observed) are unknown and treated as walkable, so the map edge is
  not a wall.

Ray feature (``MAP_DIM`` = 17): from an agent's current position, ``RAYS`` = 16 rays at angles
``heading + 2 pi k / 16`` (the agent's own frame, as ``stars_ma_graph.node_features``); each ray's distance to the
first obstacle cell, sampled every ``RAY_STEP`` m and capped at ``RAY_MAX`` = 4 m, divided by ``RAY_MAX``; plus
a flag that the agent's current cell is an obstacle. Agents without a map get rays 1 and flag 0.

Maps live in a ``MapBank`` (flat bool tensor + per-map grid meta). Each graph node carries
``map_ref = (map id, cx, cy, rot)``: its graph frame maps to the map's world frame by
``world = rotate(p, -rot) + (cx, cy)`` (``normalization.theta_rotation`` convention); the simulators work in world
coordinates (``(id, 0, 0, 0)``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

RES, DILATE, DENSIFY, MAX_GAP = 0.25, 0.3, 0.05, 2
RAYS, RAY_MAX, RAY_STEP = 16, 4.0, 0.125
MAP_DIM = RAYS + 1
# Egocentric occupancy patch (map_kind "patch", results/floorplan_2026-12-04): PATCH_CELLS x PATCH_CELLS cells of
# PATCH_RES m centred on the agent, rows / columns along its heading / left; each cell = the obstacle fraction of
# PATCH_SUB x PATCH_SUB sub-samples (so walls thinner than a cell are not lost). Encoded by walkmap.PatchEncoder.
PATCH_CELLS, PATCH_RES, PATCH_SUB, PATCH_DIM = 32, 0.25, 2, 32


@dataclass
class Grid:
    x0: float
    y0: float
    res: float
    obstacle: np.ndarray          # [ny, nx] bool (index [iy, ix])
    walkable: np.ndarray | None = None   # [ny, nx] bool (visited + dilation; previews only)
    hull: np.ndarray | None = None       # [ny, nx] bool (inside the hull; previews only)

    @property
    def extent(self):
        ny, nx = self.obstacle.shape
        return (self.x0, self.x0 + nx * self.res, self.y0, self.y0 + ny * self.res)

    def lookup(self, xy: np.ndarray) -> np.ndarray:
        """Obstacle flag of world points ``[..., 2]`` (outside the grid: False)."""
        ny, nx = self.obstacle.shape
        ix = np.floor((xy[..., 0] - self.x0) / self.res).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.y0) / self.res).astype(np.int64)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(xy).all(-1)
        out = np.zeros(xy.shape[:-1], bool)
        out[inside] = self.obstacle[iy[inside], ix[inside]]
        return out


def densify(steps: np.ndarray, xy: np.ndarray, *, max_gap: int = MAX_GAP, spacing: float = DENSIFY) -> np.ndarray:
    """Samples along one track ``[M, 2]``: recorded points plus segments between steps <= ``max_gap`` apart."""
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        return xy.reshape(-1, 2)
    seg = (np.diff(steps) <= max_gap) & np.isfinite(xy).all(1)[1:] & np.isfinite(xy).all(1)[:-1]
    a, b = xy[:-1][seg], xy[1:][seg]
    n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(int))
    if not len(n):
        return xy[np.isfinite(xy).all(1)]
    t = np.concatenate([np.arange(k) / k for k in n])
    rep = np.repeat(np.arange(len(n)), n)
    pts = a[rep] + t[:, None] * (b - a)[rep]
    return np.concatenate([pts, xy[np.isfinite(xy).all(1)]])


def grid_frame(points: np.ndarray, res: float = RES, pad: float = 1.0):
    lo, hi = points.min(0) - pad, points.max(0) + pad
    x0, y0 = math.floor(lo[0] / res) * res, math.floor(lo[1] / res) * res
    nx, ny = int(math.ceil((hi[0] - x0) / res)), int(math.ceil((hi[1] - y0) / res))
    return x0, y0, nx, ny


def counts(points: np.ndarray, frame, res: float = RES) -> np.ndarray:
    """Visit counts ``[ny, nx]`` of ``points`` on ``frame = (x0, y0, nx, ny)`` (points outside are dropped)."""
    x0, y0, nx, ny = frame
    ix = np.floor((points[:, 0] - x0) / res).astype(np.int64)
    iy = np.floor((points[:, 1] - y0) / res).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return np.bincount(iy[ok] * nx + ix[ok], minlength=nx * ny).reshape(ny, nx).astype(np.int32)


def _disk(radius_cells: float) -> np.ndarray:
    r = int(math.floor(radius_cells))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= radius_cells ** 2 + 1e-9


def hull_mask(points: np.ndarray, frame, res: float = RES) -> np.ndarray:
    from scipy.spatial import Delaunay

    x0, y0, nx, ny = frame
    if len(points) < 3:
        return np.zeros((ny, nx), bool)
    # hull of the unique visited cell centres (cheap, same hull up to half a cell)
    c = counts(points, frame, res) > 0
    iy, ix = np.nonzero(c)
    cells = np.stack([x0 + (ix + 0.5) * res, y0 + (iy + 0.5) * res], 1)
    try:
        tri = Delaunay(cells)
    except Exception:
        return np.zeros((ny, nx), bool)
    gy, gx = np.mgrid[0:ny, 0:nx]
    centres = np.stack([x0 + (gx.ravel() + 0.5) * res, y0 + (gy.ravel() + 0.5) * res], 1)
    return (tri.find_simplex(centres) >= 0).reshape(ny, nx)


def grid_from_counts(visit: np.ndarray, hull: np.ndarray, frame, res: float = RES, dilate: float = DILATE) -> Grid:
    from scipy.ndimage import binary_dilation

    walkable = binary_dilation(visit > 0, structure=_disk(dilate / res))
    return Grid(frame[0], frame[1], res, hull & ~walkable, walkable, hull)


def build_grid(points: np.ndarray, frame=None, res: float = RES, dilate: float = DILATE) -> Grid:
    frame = frame or grid_frame(points, res)
    return grid_from_counts(counts(points, frame, res), hull_mask(points, frame, res), frame, res, dilate)


# ----------------------------------------------------------------------------- torch bank + ray features


class MapBank:
    """Obstacle grids packed for batched lookups on any device."""

    def __init__(self, grids: list[Grid], device="cpu"):
        self.flat = torch.from_numpy(np.concatenate([g.obstacle.ravel() for g in grids]) if grids else np.zeros(0, bool)).to(device)
        sizes = [g.obstacle.size for g in grids]
        self.offset = torch.tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]) if grids else [], dtype=torch.long, device=device)
        self.meta = torch.tensor([[g.x0, g.y0, g.res, g.obstacle.shape[1], g.obstacle.shape[0]] for g in grids],
                                 dtype=torch.float64, device=device).reshape(-1, 5)

    def __len__(self):
        return int(self.meta.shape[0])

    def to(self, device) -> "MapBank":
        other = object.__new__(MapBank)
        other.flat, other.offset, other.meta = self.flat.to(device), self.offset.to(device), self.meta.to(device)
        return other

    def state(self) -> dict:
        return {"flat": self.flat.cpu(), "offset": self.offset.cpu(), "meta": self.meta.cpu()}

    @classmethod
    def from_state(cls, state: dict, device="cpu") -> "MapBank":
        other = object.__new__(cls)
        other.flat, other.offset, other.meta = (state[k].to(device) for k in ("flat", "offset", "meta"))
        return other

    def occupied(self, map_id: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Obstacle flag of world points ``xy [..., 2]`` on map ``map_id [...]`` (< 0 or outside: False)."""
        has = map_id >= 0
        mid = map_id.clamp(min=0).long()
        meta = self.meta[mid]                                                   # [..., 5]
        ix = torch.floor((xy[..., 0].double() - meta[..., 0]) / meta[..., 2]).long()
        iy = torch.floor((xy[..., 1].double() - meta[..., 1]) / meta[..., 2]).long()
        nx, ny = meta[..., 3].long(), meta[..., 4].long()
        inside = has & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        index = (self.offset[mid] + iy.clamp(min=0) * nx + ix.clamp(min=0)).clamp(0, max(0, self.flat.numel() - 1))
        return inside & self.flat[index]


def to_world(xy: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Graph-frame points ``[N, ..., 2]`` to the map frame with per-node ``ref [N, 4]``."""
    shape = (-1,) + (1,) * (xy.dim() - 2)
    rot = -ref[:, 3].view(shape).to(xy.dtype)
    c, s = torch.cos(rot), torch.sin(rot)
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack([c * x - s * y + ref[:, 1].view(shape).to(xy.dtype),
                        s * x + c * y + ref[:, 2].view(shape).to(xy.dtype)], -1)


@torch.no_grad()
def ray_features(bank: MapBank | None, origin: torch.Tensor, heading: torch.Tensor, ref: torch.Tensor | None) -> torch.Tensor:
    """``[N, MAP_DIM]``: 16 ray distances (/ RAY_MAX, capped at 1) in the agent's frame + obstacle-here flag."""
    N = origin.shape[0]
    if bank is None or ref is None or not len(bank):
        return torch.cat([origin.new_ones(N, RAYS), origin.new_zeros(N, 1)], -1)
    ref = ref.to(origin.device).double()
    o = origin.detach().double()
    world = to_world(o, ref)                                                     # [N, 2]
    wh = heading.detach().double() - ref[:, 3]
    angle = wh[:, None] + torch.arange(RAYS, device=o.device, dtype=torch.float64) * (2 * math.pi / RAYS)
    r = torch.arange(1, int(round(RAY_MAX / RAY_STEP)) + 1, device=o.device, dtype=torch.float64) * RAY_STEP
    direction = torch.stack([torch.cos(angle), torch.sin(angle)], -1)            # [N, K, 2]
    pts = world[:, None, None] + r[None, None, :, None] * direction[:, :, None]  # [N, K, S, 2]
    mid = ref[:, 0].round().long()
    occ = bank.occupied(mid[:, None, None].expand(pts.shape[:-1]), pts)          # [N, K, S]
    first = torch.where(occ.any(-1), r[occ.float().argmax(-1)], torch.full_like(occ[..., 0], RAY_MAX, dtype=torch.float64))
    here = bank.occupied(mid, world)
    return torch.cat([first / RAY_MAX, here[:, None].double()], -1).to(origin.dtype)


@torch.no_grad()
def map_patches(bank: MapBank | None, origin: torch.Tensor, heading: torch.Tensor, ref: torch.Tensor | None) -> torch.Tensor:
    """``[N, 1, PATCH_CELLS, PATCH_CELLS]`` obstacle fractions around each agent in its own frame (row = forward
    axis, column = left axis, both from -4 m to +4 m); zeros without a map (map id < 0, no bank)."""
    N = origin.shape[0]
    if bank is None or ref is None or not len(bank):
        return origin.new_zeros(N, 1, PATCH_CELLS, PATCH_CELLS)
    ref = ref.to(origin.device).double()
    world = to_world(origin.detach().double(), ref)                               # [N, 2]
    wh = heading.detach().double() - ref[:, 3]
    n = PATCH_CELLS * PATCH_SUB
    u = (torch.arange(n, device=origin.device, dtype=torch.float64) + 0.5) * (PATCH_RES / PATCH_SUB) - PATCH_CELLS * PATCH_RES / 2
    fx, ly = torch.meshgrid(u, u, indexing="ij")                                  # forward, left [n, n]
    c, s = torch.cos(wh)[:, None, None], torch.sin(wh)[:, None, None]
    pts = torch.stack([world[:, 0, None, None] + c * fx - s * ly, world[:, 1, None, None] + s * fx + c * ly], -1)
    mid = ref[:, 0].round().long()[:, None, None].expand(N, n, n)
    occ = bank.occupied(mid, pts).to(origin.dtype)                                # [N, n, n]
    occ = occ.view(N, PATCH_CELLS, PATCH_SUB, PATCH_CELLS, PATCH_SUB).mean((2, 4))
    return occ[:, None]


class PatchEncoder(torch.nn.Module):
    """Small CNN: [N, 1, 32, 32] occupancy patch -> [N, PATCH_DIM]."""

    def __init__(self, out_dim: int = PATCH_DIM):
        super().__init__()
        nn = torch.nn
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.GELU(),     # 16
                                 nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),    # 8
                                 nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GELU(),    # 4
                                 nn.Flatten(), nn.Linear(32 * 4 * 4, out_dim))

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        return self.net(patch)


def expand_state_for_map(state: dict, old_context: int) -> dict:
    """Zero-initialised map inputs: insert ``MAP_DIM`` zero input columns at ``old_context`` into every decoder
    layer that reads the context (input, CVAE prior / posterior first layers, mode head)."""
    out = dict(state)
    for key in ("decoder.input.weight", "decoder.prior.0.weight", "decoder.posterior.0.weight", "decoder.mode_head.0.weight"):
        if key in out:
            w = out[key]
            out[key] = torch.cat([w[:, :old_context], w.new_zeros(w.shape[0], MAP_DIM), w[:, old_context:]], 1)
    return out
