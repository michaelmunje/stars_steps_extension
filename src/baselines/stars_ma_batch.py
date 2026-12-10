"""Scaled multi-agent STARS data path: cached windows, batched GPU graph construction, node budgets.

``stars_ma_data.StarsMultiAgentDataset`` builds one PyG graph per window in Python, which caps
training at a few thousand graphs per second. This module is the training path instead:

* ``WindowStore`` holds every window of a split as flat node arrays (``ptr`` marks windows). It is
  extracted from the shared ``SceneDataset`` once (``build_store``, parallel) and cached on disk;
  a whole split is small enough (a few GB at most) to live on the GPU.
* ``build_batch`` gathers a set of windows into padded ``[B, N, T]`` tensors and builds all their
  graphs at once on the device -- the same quantities as ``stars_ma_graph.build_graph`` (checked in
  the tests), vectorised over graphs. ``GraphBatch.rebuild`` does the same for closed-loop
  rollouts, so multi-step training no longer rebuilds graph by graph.
* ``node_budget_batches`` groups windows of similar size into batches of at most ``max_nodes``
  nodes, so one setting works for STEPS (~20 people per window) and MADRAS (up to ~550).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from baselines.stars_data import MIN_HISTORY_POINTS, NODE_TYPE_HUMAN, NODE_TYPE_TARGET
from baselines.stars_ma_graph import MOTION_EPSILON, NODE_FEATURE_DIM, rotate

CACHE_VERSION = 1


@dataclass
class WindowStore:
    """Every forecast window of one or more splits as flat node arrays.

    Node ``ptr[w]`` is window ``w``'s benchmark target. Invalid positions are stored as 0.
    """

    obs_xy: torch.Tensor        # [M, T, 2] float32
    obs_valid: torch.Tensor     # [M, T] bool
    future: torch.Tensor        # [M, P, 2] float32
    future_valid: torch.Tensor  # [M, P] bool
    ptr: torch.Tensor           # [W + 1] long
    dataset: torch.Tensor       # [W] long, index into ``names``
    sample_index: torch.Tensor  # [W] long, index of the window's sample in its source split
    names: list[str] = field(default_factory=list)
    # Optional oracle goal per node (``build_store(goals=True)``): scene-frame x, y of the last observed
    # position of the node's track in its recording, valid, and that position's step after the last
    # observed step (``GOAL_COLUMNS``). None for stores built without goals.
    goal: torch.Tensor | None = None  # [M, 4] float32
    # Optional walkability-map reference per *window* (walkmap.py): map id, cx, cy, rot (graph frame -> map frame).
    # Not cached with the store; attached after loading (train_stars_ma --walk-maps).
    map_ref: torch.Tensor | None = None  # [W, 4] float64
    # Optional longer-history node features (baselines.history, ``build_store(history=True)``): [M, HIST_DIM].
    hist: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.ptr.numel() - 1)

    @property
    def sizes(self) -> torch.Tensor:
        return self.ptr[1:] - self.ptr[:-1]

    @property
    def device(self) -> torch.device:
        return self.obs_xy.device

    def to(self, device) -> "WindowStore":
        return WindowStore(*(getattr(self, name).to(device) for name in _TENSORS), names=list(self.names),
                           goal=None if self.goal is None else self.goal.to(device),
                           map_ref=None if self.map_ref is None else self.map_ref.to(device),
                           hist=None if self.hist is None else self.hist.to(device))

    def select(self, windows: torch.Tensor) -> "WindowStore":
        """A store of only ``windows`` (in that order)."""
        windows = torch.as_tensor(windows, dtype=torch.long, device=self.ptr.device)
        sizes = self.sizes[windows]
        nodes = _ranges(self.ptr[windows], sizes)
        ptr = torch.zeros(len(windows) + 1, dtype=torch.long, device=self.ptr.device)
        ptr[1:] = sizes.cumsum(0)
        return WindowStore(self.obs_xy[nodes], self.obs_valid[nodes], self.future[nodes], self.future_valid[nodes],
                           ptr, self.dataset[windows], self.sample_index[windows], list(self.names),
                           goal=None if self.goal is None else self.goal[nodes],
                           map_ref=None if self.map_ref is None else self.map_ref[windows],
                           hist=None if self.hist is None else self.hist[nodes])

    def state(self) -> dict:
        state = {**{name: getattr(self, name).cpu() for name in _TENSORS}, "names": list(self.names)}
        if self.goal is not None:
            state["goal"] = self.goal.cpu()
        if self.hist is not None:
            state["hist"] = self.hist.cpu()
        return state

    @classmethod
    def from_state(cls, state: dict) -> "WindowStore":
        return cls(*(state[name] for name in _TENSORS), names=list(state["names"]), goal=state.get("goal"),
                   hist=state.get("hist"))


_TENSORS = ("obs_xy", "obs_valid", "future", "future_valid", "ptr", "dataset", "sample_index")
GOAL_COLUMNS = ("x", "y", "valid", "steps_ahead")


def concat_stores(stores: list[WindowStore]) -> WindowStore:
    """One store holding every window of ``stores``; dataset ids are remapped onto the union of names."""
    names: list[str] = []
    for store in stores:
        names += [name for name in store.names if name not in names]
    ptr, offset, datasets = [torch.zeros(1, dtype=torch.long)], 0, []
    for store in stores:
        ptr.append(store.ptr[1:].cpu() + offset)
        offset += int(store.ptr[-1])
        remap = torch.tensor([names.index(name) for name in store.names], dtype=torch.long)
        datasets.append(remap[store.dataset.cpu()])
    cat = lambda name: torch.cat([getattr(store, name).cpu() for store in stores])
    goals = [store.goal is not None for store in stores]
    if any(goals) and not all(goals):
        raise ValueError("Cannot concatenate stores with and without goals")
    hists = [store.hist is not None for store in stores]
    if any(hists) and not all(hists):
        raise ValueError("Cannot concatenate stores with and without history features")
    maps = [store.map_ref is not None for store in stores]
    if any(maps) and not all(maps):
        raise ValueError("Cannot concatenate stores with and without map references")
    return WindowStore(cat("obs_xy"), cat("obs_valid"), cat("future"), cat("future_valid"), torch.cat(ptr),
                       torch.cat(datasets), cat("sample_index"), names, goal=cat("goal") if all(goals) else None,
                       map_ref=cat("map_ref") if all(maps) and stores else None,
                       hist=cat("hist") if all(hists) and stores else None)


def _ranges(starts: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Concatenated ``arange(start, start + size)`` for every pair."""
    total = int(sizes.sum())
    if not total:
        return torch.zeros(0, dtype=torch.long, device=starts.device)
    offsets = torch.repeat_interleave(starts - torch.cumsum(sizes, 0) + sizes, sizes)
    return offsets + torch.arange(total, device=starts.device)


# ----------------------------------------------------------------------------- extraction and cache


def extract_window(scene, observation_steps: int, prediction_steps: int, track_ends: dict | None = None,
                   tracks: dict | None = None):
    """One sample's forecast nodes (target first) as numpy arrays, or None if the target is not a node.

    With ``track_ends`` (``{track id: (last step, x, y)}`` of the scene's recording, world frame) a
    fifth array holds each node's goal (``GOAL_COLUMNS``) in the scene's coordinate frame.
    """
    xy = np.asarray(scene.xy, dtype=np.float32)
    valid = np.asarray(scene.valid, dtype=bool)
    obs = observation_steps
    if xy.shape[0] != obs + prediction_steps:
        raise ValueError(f"Scene has {xy.shape[0]} steps, expected {obs + prediction_steps}")
    observed = valid[:obs]
    agents = np.flatnonzero(observed[-1] & (observed.sum(axis=0) >= MIN_HISTORY_POINTS))
    if not len(agents) or agents[0] != 0:
        return None
    xy = np.where(valid[..., None], np.nan_to_num(xy), 0.0).astype(np.float32)
    window = (xy[:obs, agents].transpose(1, 0, 2), observed[:, agents].T,
              xy[obs:, agents].transpose(1, 0, 2), valid[obs:, agents].T)
    if track_ends is not None:
        window = (*window, scene_goals(scene, agents, track_ends))
    if tracks is not None:   # longer-history features (baselines.history) from the recording's tracks
        from baselines import history
        ids = [scene.primary_track_id, *scene.neighbor_track_ids]
        hist = np.zeros((len(agents), history.HIST_DIM), np.float32)
        for row, agent in enumerate(agents):
            track = tracks.get(ids[agent].rsplit(":", 1)[1])
            if track is not None:
                hist[row] = history.from_track(track[0], track[1], scene.observation_end_step)
        window = (*window, hist)
    return window


def recording_tracks(source, recording: str) -> dict:
    """``{track id: (steps [T] sorted, xy [T, 2])}`` of one of ``source``'s recordings (world frame)."""
    track_ids, steps, xs, ys = source._window_cache._columns(source.recordings[recording])
    track_ids, steps = np.asarray(track_ids), np.asarray(steps)
    xy = np.stack([np.asarray(xs), np.asarray(ys)], -1)
    order = np.lexsort((steps, track_ids))
    track_ids, steps, xy = track_ids[order], steps[order], xy[order]
    cut = np.flatnonzero(np.r_[True, track_ids[1:] != track_ids[:-1], True])
    return {str(track_ids[a]): (steps[a:b], xy[a:b]) for a, b in zip(cut[:-1], cut[1:])}


def scene_goals(scene, agents: np.ndarray, track_ends: dict) -> np.ndarray:
    """``[len(agents), 4]`` goals (``GOAL_COLUMNS``): each agent's track end, in the scene's frame."""
    from normalization import theta_rotation

    if (scene.augmentation or {}).get("applied"):
        raise ValueError("Goals assume no training augmentation (the steps_default preset has none)")
    ids = [scene.primary_track_id, *scene.neighbor_track_ids]
    goal = np.zeros((len(agents), 4), dtype=np.float32)
    for row, agent in enumerate(agents):
        end = track_ends.get(ids[agent].rsplit(":", 1)[1])
        if end is None:
            continue
        step, x, y = end
        world = np.array([[[x, y]]], dtype=np.float32) - np.asarray(scene.center, dtype=np.float32)
        goal[row, :2] = theta_rotation(world, scene.rotation)[0, 0]
        goal[row, 2:] = 1.0, float(step - scene.observation_end_step)
    return goal


def recording_track_ends(source, recording: str) -> dict:
    """``{track id: (last step, x, y)}`` for every track of one of ``source``'s recordings (world frame)."""
    track_ids, steps, xs, ys = source._window_cache._columns(source.recordings[recording])
    order = np.lexsort((steps, track_ids))
    ordered = np.asarray(track_ids)[order]
    last = order[np.r_[ordered[1:] != ordered[:-1], True]]
    return {str(track_ids[i]): (int(steps[i]), float(xs[i]), float(ys[i])) for i in last}


class _Extract(torch.utils.data.Dataset):
    def __init__(self, source, indices, obs, pred, goals=False, history=False):
        self.source, self.indices, self.obs, self.pred = source, indices, obs, pred
        self.goals, self.ends = goals, {}
        self.history, self.tracks = history, {}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        scene = self.source[index]
        ends = None
        if self.goals:
            if scene.recording not in self.ends:
                self.ends[scene.recording] = recording_track_ends(self.source, scene.recording)
            ends = self.ends[scene.recording]
        tracks = None
        if self.history:
            if scene.recording not in self.tracks:
                self.tracks = {scene.recording: recording_tracks(self.source, scene.recording)}   # one at a time
            tracks = self.tracks[scene.recording]
        return index, extract_window(scene, self.obs, self.pred, ends, tracks)


def build_store(source, name: str, observation_steps: int, prediction_steps: int, *, windows: str = "unique",
                workers: int = 0, limit: int | None = None, progress=None, goals: bool = False,
                history: bool = False) -> WindowStore:
    """Extract a split's windows from a ``SceneDataset`` (``windows`` as in ``StarsMultiAgentDataset``).

    ``goals`` also stores every node's oracle goal (``WindowStore.goal``).
    """
    from baselines.stars_ma_data import unique_window_indices

    if windows not in {"unique", "all"}:
        raise ValueError("windows must be 'unique' or 'all'")
    indices = unique_window_indices(source) if windows == "unique" else list(range(len(source)))
    if limit is not None:
        indices = indices[:limit]
    loader = torch.utils.data.DataLoader(_Extract(source, indices, observation_steps, prediction_steps, goals, history),
                                         batch_size=64, num_workers=workers, collate_fn=list,
                                         prefetch_factor=4 if workers else None)
    parts = {key: [] for key in ("obs_xy", "obs_valid", "future", "future_valid") + (("goal",) if goals else ())
             + (("hist",) if history else ())}
    sizes, sample_index = [], []
    for chunk in (progress(loader) if progress else loader):
        for index, window in chunk:
            if window is None:
                continue
            for key, value in zip(parts, window):
                parts[key].append(value)
            sizes.append(len(window[0]))
            sample_index.append(index)
    if not sizes:
        raise RuntimeError(f"{name}: no forecastable windows")
    ptr = torch.zeros(len(sizes) + 1, dtype=torch.long)
    ptr[1:] = torch.tensor(sizes).cumsum(0)
    cat = lambda key, dtype: torch.from_numpy(np.concatenate(parts[key]).astype(dtype))
    return WindowStore(cat("obs_xy", np.float32), cat("obs_valid", bool), cat("future", np.float32),
                       cat("future_valid", bool), ptr, torch.zeros(len(sizes), dtype=torch.long),
                       torch.tensor(sample_index, dtype=torch.long), [name],
                       goal=cat("goal", np.float32) if goals else None,
                       hist=cat("hist", np.float32) if history else None)


def cache_key(source, name: str, split: str, observation_steps: int, prediction_steps: int, windows: str,
              forecasting: dict, goals: bool = False, history: bool = False) -> str:
    """Hash of everything a cached store depends on: source index, split, window and preset config."""
    from data import _index_path

    spec, cfg = source.spec, source.cfg
    index = _index_path(spec, cfg.seeds.data_seed, cfg.split_strategy, cfg.held_out_scene)
    stat = index.stat()
    # The index file's identity (name, size, mtime; kept by ``rsync -a``) stands for the data, so a
    # copied dataset reuses copied caches; the absolute path is deliberately not part of the key.
    payload = {"version": CACHE_VERSION, "name": name, "split": split,
               "fraction": spec.fraction, "split_strategy": cfg.split_strategy, "data_seed": cfg.seeds.data_seed,
               "index": [index.name, stat.st_size, stat.st_mtime_ns], "windows": windows,
               "obs": observation_steps, "pred": prediction_steps, "forecasting": forecasting, "rows": len(source)}
    if goals:  # only then, so stores cached before goals existed keep their keys
        payload["goals"] = True
    if history:
        payload["history"] = True
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cached_store(source, name: str, split: str, observation_steps: int, prediction_steps: int, *, windows: str,
                 forecasting: dict, cache_dir: Path, workers: int = 0, log=print, goals: bool = False,
                 history: bool = False) -> WindowStore:
    """Load a split's store from ``cache_dir`` or build and save it (atomically)."""
    key = cache_key(source, name, split, observation_steps, prediction_steps, windows, forecasting, goals, history)
    path = Path(cache_dir) / f"{name}-{split}-{windows}-{key}.pt"
    if path.exists():
        return WindowStore.from_state(torch.load(path, map_location="cpu", weights_only=False))
    log(f"building window cache {path.name} ({len(source)} samples, {workers} workers)")
    store = build_store(source, name, observation_steps, prediction_steps, windows=windows, workers=workers,
                        goals=goals, history=history)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(store.state(), temporary)
    os.replace(temporary, path)
    return store


# ----------------------------------------------------------------------------- batched graphs


def fill_observed_padded(xy: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``stars_ma_graph.fill_observed`` for ``[..., T, 2]`` / ``[..., T]``: interpolate gaps, hold the ends."""
    steps = valid.shape[-1]
    step = torch.arange(steps, device=xy.device).expand_as(valid)
    before = torch.cummax(torch.where(valid, step, torch.full_like(step, -1)), dim=-1).values
    after = torch.flip(torch.cummin(torch.flip(torch.where(valid, step, torch.full_like(step, steps)), [-1]),
                                    dim=-1).values, [-1])
    before, after = torch.where(before >= 0, before, after), torch.where(after < steps, after, before)
    before, after = before.clamp(0, steps - 1), after.clamp(0, steps - 1)
    t0, t1 = before.to(xy.dtype), after.to(xy.dtype)
    weight = torch.where(t1 > t0, (step.to(xy.dtype) - t0) / (t1 - t0).clamp(min=1.0), torch.zeros_like(t0))
    gather = lambda index: torch.gather(xy, -2, index[..., None].expand(*index.shape, 2))
    value = (1.0 - weight[..., None]) * gather(before) + weight[..., None] * gather(after)
    return torch.where(valid[..., None], xy, value)


def headings_padded(xy: torch.Tensor, backfill: bool = True) -> torch.Tensor:
    """``headings_from_motion(xy, backfill=backfill)`` for ``[..., T, 2]`` positions: ``[..., T]``."""
    displacement = xy[..., 1:, :] - xy[..., :-1, :]
    moving = displacement.abs().sum(dim=-1) > MOTION_EPSILON
    angle = torch.atan2(displacement[..., 1], displacement[..., 0])
    if not displacement.shape[-2]:
        return torch.zeros_like(xy[..., 0])
    step = torch.arange(moving.shape[-1], device=xy.device).expand_as(moving)
    last = torch.cummax(torch.where(moving, step, torch.full_like(step, -1)), dim=-1).values
    held = torch.where(last >= 0, torch.gather(angle, -1, last.clamp(min=0)), torch.zeros_like(angle))
    theta = torch.cat([torch.zeros_like(held[..., :1]), held], dim=-1)
    if not backfill:  # STARS's _xy_to_theta: 0 (the scene x axis) until an agent first moves
        return theta
    has_moved = moving.any(dim=-1, keepdim=True)
    first = moving.float().argmax(dim=-1, keepdim=True)
    initial = torch.gather(angle, -1, first)
    position = torch.arange(theta.shape[-1], device=xy.device)
    return torch.where(has_moved & (position <= first), initial, theta)


@dataclass
class GraphBatch:
    """A batch of window graphs, flattened like a PyG ``Batch`` and remembering its padded layout."""

    node_type: torch.Tensor
    node_attr: torch.Tensor     # [Nt, T, 7]
    valid_mask: torch.Tensor    # [Nt, T] float
    edge_index: torch.Tensor    # [2, E]
    edge_attr: torch.Tensor     # [E, T, 8]
    origin: torch.Tensor        # [Nt, 2]
    heading: torch.Tensor       # [Nt]
    obs_xy: torch.Tensor        # [Nt, T, 2], gaps filled
    future: torch.Tensor        # [Nt, P, 2]
    future_valid: torch.Tensor  # [Nt, P] bool
    is_target: torch.Tensor     # [Nt] bool
    batch: torch.Tensor         # [Nt] graph of each node
    ptr: torch.Tensor           # [B + 1]
    node_mask: torch.Tensor     # [B, N] padded layout
    dataset: torch.Tensor       # [B]
    windows: torch.Tensor       # [B] store window ids
    knn: int | None = None
    radius: float | None = None
    dt: float = 0.4
    goal: torch.Tensor | None = None  # [Nt, 3] scene-frame goal x, y and valid (None: no goals)
    map_ref: torch.Tensor | None = None  # [Nt, 4] walkability map id, cx, cy, rot (walkmap.py; None: no map)
    hist: torch.Tensor | None = None     # [Nt, HIST_DIM] longer-history features (baselines.history; None: none)
    # STARS-fidelity options (ablation ladder; defaults = the multi-agent graph): see ``batched_graph``
    resample: int | None = None
    heading_backfill: bool = True
    target_slot: bool = False

    @property
    def num_graphs(self) -> int:
        return int(self.ptr.numel() - 1)

    @property
    def num_nodes(self) -> int:
        return int(self.node_type.numel())

    def to_padded(self, values: torch.Tensor, fill: float = 0.0, *, node_dim: int = 0) -> torch.Tensor:
        """Flat per-node ``values`` (nodes along ``node_dim``) in the padded ``[B, N]`` layout."""
        B, N = self.node_mask.shape
        values = values.movedim(node_dim, 0)
        out = values.new_full((B * N, *values.shape[1:]), fill)
        out[self.node_mask.flatten()] = values
        return out.view(B, N, *values.shape[1:]).movedim((0, 1), (node_dim, node_dim + 1))

    def rebuild(self, window: torch.Tensor, valid: torch.Tensor) -> "GraphBatch":
        """The same windows' graphs from new per-node scene-frame states ``[Nt, T, 2]`` / ``[Nt, T]``."""
        graph = batched_graph(self.to_padded(window), self.to_padded(valid.to(torch.bool), False), self.node_mask,
                              dt=self.dt, knn=self.knn, radius=self.radius, resample=self.resample,
                              heading_backfill=self.heading_backfill)
        if self.target_slot:
            graph["node_type"][self.ptr[:-1]] = NODE_TYPE_TARGET
        return GraphBatch(**graph, future=self.future, future_valid=self.future_valid, is_target=self.is_target,
                          batch=self.batch, ptr=self.ptr, node_mask=self.node_mask, dataset=self.dataset,
                          windows=self.windows, knn=self.knn, radius=self.radius, dt=self.dt, goal=self.goal,
                          map_ref=self.map_ref, resample=self.resample, heading_backfill=self.heading_backfill, target_slot=self.target_slot,
                          hist=self.hist)


def batched_graph(xy: torch.Tensor, valid: torch.Tensor, node_mask: torch.Tensor, *, dt: float,
                  knn: int | None, radius: float | None, resample: int | None = None,
                  heading_backfill: bool = True) -> dict[str, torch.Tensor]:
    """``build_graph`` for padded ``xy [B, N, T, 2]``, ``valid [B, N, T]``, ``node_mask [B, N]``, flattened.

    Every real node must be valid at the last step. Edges follow ``neighbourhood_edges``: no
    self-loops, endpoints share a valid step, within ``radius`` of the destination at the last step,
    and each destination keeps its ``knn`` nearest sources (``None``/``None``: fully connected).

    STARS-fidelity options: ``resample`` (e.g. 40) linearly resamples node/edge features and the
    validity mask onto STARS's fixed grid (``stars_data.resample_linear`` / ``resample_valid``); origin,
    heading and ``obs_xy`` stay at the native rate. ``heading_backfill=False`` is STARS's heading rule.
    """
    with torch.autocast(device_type=xy.device.type, enabled=False):
        graph = _batched_graph(xy.float(), valid, node_mask, dt=dt, knn=knn, radius=radius, backfill=heading_backfill)
    if resample and resample != xy.shape[2]:
        graph["node_attr"] = resample_steps(graph["node_attr"], resample)
        graph["edge_attr"] = resample_steps(graph["edge_attr"], resample)
        graph["valid_mask"] = resample_valid_steps(graph["valid_mask"].bool(), resample).to(graph["valid_mask"].dtype)
    return graph


def _grid(steps: int, size: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    position = torch.linspace(0.0, steps - 1, size, dtype=torch.float64, device=device)
    low = torch.floor(position).long()
    high = (low + 1).clamp(max=steps - 1)
    return position, low, high, (position - low).float()


def resample_steps(values: torch.Tensor, size: int) -> torch.Tensor:
    """``[S, T, F]`` -> ``[S, size, F]``, linear with aligned corners (``stars_data.resample_linear``)."""
    _, low, high, weight = _grid(values.shape[1], size, values.device)
    weight = weight[None, :, None].to(values.dtype)
    return (1.0 - weight) * values[:, low] + weight * values[:, high]


def resample_valid_steps(valid: torch.Tensor, size: int) -> torch.Tensor:
    """``[S, T]`` validity on the resampled grid: both bracketing steps valid (``stars_data.resample_valid``)."""
    position, low, high, _ = _grid(valid.shape[1], size, valid.device)
    exact = torch.isclose(position, low.double())
    return valid[:, low] & (exact | valid[:, high])


def _batched_graph(xy, valid, node_mask, *, dt, knn, radius, backfill=True):
    B, N, T, _ = xy.shape
    valid = valid & node_mask[..., None]
    filled = fill_observed_padded(xy, valid)
    theta = headings_padded(filled, backfill)
    origin, heading = filled[:, :, -1], theta[:, :, -1]
    local = rotate(filled - origin[:, :, None], -heading[:, :, None])
    velocity = torch.cat([torch.zeros_like(local[:, :, :1]), (local[:, :, 1:] - local[:, :, :-1]) / dt], dim=2)
    relative = theta - heading[..., None]
    node_attr = torch.cat([local, velocity, torch.linalg.norm(velocity, dim=-1, keepdim=True),
                           torch.cos(relative)[..., None], torch.sin(relative)[..., None]], dim=-1)

    with torch.no_grad():
        vf = valid.to(torch.float32)
        allowed = (vf @ vf.transpose(1, 2)) > 0
        allowed &= node_mask[:, :, None] & node_mask[:, None, :]
        allowed &= ~torch.eye(N, dtype=torch.bool, device=xy.device)
        if radius is not None or knn is not None:
            last = filled[:, :, -1].detach()
            distance = torch.cdist(last, last)  # [B, source, destination]
            if radius is not None:
                allowed &= distance <= radius
            if knn is not None and knn < N - 1:
                ranked = distance.masked_fill(~allowed, math.inf)
                nearest = ranked.topk(knn, dim=1, largest=False).indices
                chosen = torch.zeros_like(allowed)
                chosen.scatter_(1, nearest, True)
                allowed &= chosen
        graph_id, source, destination = torch.nonzero(allowed, as_tuple=True)
        flat = torch.cumsum(node_mask.flatten().to(torch.long), 0) - 1
        edge_index = torch.stack([flat[graph_id * N + source], flat[graph_id * N + destination]])

    mask = node_mask.flatten()
    flatten = lambda value: value.reshape(B * N, *value.shape[2:])[mask]
    theta_i, theta_j = theta[graph_id, source].transpose(0, 1), theta[graph_id, destination].transpose(0, 1)
    pos_i, pos_j = filled[graph_id, source].transpose(0, 1), filled[graph_id, destination].transpose(0, 1)
    cos_i, sin_i, cos_j, sin_j = torch.cos(theta_i), torch.sin(theta_i), torch.cos(theta_j), torch.sin(theta_j)
    dx, dy = pos_j[..., 0] - pos_i[..., 0], pos_j[..., 1] - pos_i[..., 1]
    pose = torch.stack([cos_i * dx + sin_i * dy, -sin_i * dx + cos_i * dy,
                        cos_j * cos_i + sin_j * sin_i, sin_j * cos_i - cos_j * sin_i], dim=-1)  # [T, E, 4]
    delta = torch.cat([torch.zeros_like(pose[:1]), pose[1:] - pose[:-1]], dim=0)
    nodes = int(mask.sum())
    return {
        "node_type": torch.full((nodes,), NODE_TYPE_HUMAN, dtype=torch.long, device=xy.device),
        "node_attr": flatten(node_attr),
        "valid_mask": flatten(valid).to(xy.dtype),
        "edge_index": edge_index,
        "edge_attr": torch.cat([pose, delta], dim=-1).transpose(0, 1),
        "origin": flatten(origin),
        "heading": flatten(heading),
        "obs_xy": flatten(filled),
    }


def build_batch(store: WindowStore, windows: torch.Tensor, *, dt: float, knn: int | None,
                radius: float | None, resample: int | None = None, heading_backfill: bool = True,
                target_slot: bool = False) -> GraphBatch:
    """Gather ``windows`` of ``store`` (on the store's device) and build their graphs at once.

    ``target_slot``: each window's first node (its target, see ``per_target_store``) takes STARS's
    robot slot (node type 0), as the single-target STARS probe (``stars_data``)."""
    windows = torch.as_tensor(windows, dtype=torch.long, device=store.ptr.device)
    sizes = store.sizes[windows]
    B, N = len(windows), int(sizes.max())
    node_mask = torch.arange(N, device=store.ptr.device)[None] < sizes[:, None]
    nodes = _ranges(store.ptr[windows], sizes)
    pad = lambda value, fill: _scatter_padded(value[nodes], node_mask, fill)
    graph = batched_graph(pad(store.obs_xy, 0.0), pad(store.obs_valid, False), node_mask, dt=dt, knn=knn, radius=radius,
                          resample=resample, heading_backfill=heading_backfill)
    ptr = torch.zeros(B + 1, dtype=torch.long, device=store.ptr.device)
    ptr[1:] = sizes.cumsum(0)
    if target_slot:
        graph["node_type"][ptr[:-1]] = NODE_TYPE_TARGET
    is_target = torch.zeros(len(nodes), dtype=torch.bool, device=store.ptr.device)
    is_target[ptr[:-1]] = True
    return GraphBatch(**graph, future=store.future[nodes], future_valid=store.future_valid[nodes], is_target=is_target,
                      batch=torch.repeat_interleave(torch.arange(B, device=store.ptr.device), sizes), ptr=ptr,
                      node_mask=node_mask, dataset=store.dataset[windows], windows=windows, knn=knn, radius=radius,
                      dt=dt, goal=None if store.goal is None else store.goal[nodes, :3], resample=resample,
                      map_ref=None if store.map_ref is None else torch.repeat_interleave(store.map_ref[windows], sizes, 0),
                      heading_backfill=heading_backfill, target_slot=target_slot,
                      hist=None if store.hist is None else store.hist[nodes])


GRAPH_OPTIONS = ("resample", "heading_backfill", "target_slot")


def graph_options(graph: dict) -> dict:
    """``build_batch`` keyword arguments of a checkpoint's ``graph`` entry (old checkpoints: knn/radius only)."""
    return {"knn": graph["knn"], "radius": graph["radius"],
            **{key: graph[key] for key in GRAPH_OPTIONS if key in graph}}


def per_target_store(store: WindowStore, *, targets: str, max_graph_nodes: int | None = None,
                     seed: int = 0) -> tuple[WindowStore, torch.Tensor]:
    """One window per (window, target), the target first, as the single-target STARS probe's graphs.

    ``targets``: ``"scored"`` = every node observed at all observed and future steps (the benchmark's scored
    agents), ``"one"`` = one node per window drawn (seeded) among the nodes observed at every observed step
    (self-supervised pretraining), ``"observed"`` = all of those. ``max_graph_nodes`` keeps the target and its
    nearest other nodes at the last observed step (STARS's graphs have at most 18 nodes). Returns the new store
    and, per new window, the target's node index in ``store``.
    """
    store = store.to("cpu")
    full_obs = store.obs_valid.all(1)
    eligible = full_obs & store.future_valid.all(1) if targets == "scored" else full_obs
    window_of = torch.repeat_interleave(torch.arange(len(store)), store.sizes)
    if targets == "one":
        g = torch.Generator().manual_seed(seed)
        score = torch.rand(len(eligible), generator=g).masked_fill(~eligible, -1.0)
        best = torch.full((len(store),), -1.0).scatter_reduce(0, window_of, score, "amax")
        chosen = eligible & (score == best[window_of])
    else:
        chosen = eligible
    target_nodes = torch.nonzero(chosen).flatten()
    ptr = store.ptr
    order, sizes = [], []
    last = store.obs_xy[:, -1]
    for node in target_nodes.tolist():
        w = int(window_of[node])
        a, b = int(ptr[w]), int(ptr[w + 1])
        others = torch.tensor([i for i in range(a, b) if i != node], dtype=torch.long)
        if max_graph_nodes is not None and len(others) > max_graph_nodes - 1:
            distance = torch.linalg.norm(last[others] - last[node], dim=-1)
            others = others[torch.argsort(distance, stable=True)[: max_graph_nodes - 1]]
        order.append(torch.cat([torch.tensor([node]), others]))
        sizes.append(len(others) + 1)
    nodes = torch.cat(order)
    new_ptr = torch.zeros(len(sizes) + 1, dtype=torch.long)
    new_ptr[1:] = torch.tensor(sizes).cumsum(0)
    windows = window_of[target_nodes]
    out = WindowStore(store.obs_xy[nodes], store.obs_valid[nodes], store.future[nodes], store.future_valid[nodes],
                      new_ptr, store.dataset[windows], store.sample_index[windows], list(store.names),
                      goal=None if store.goal is None else store.goal[nodes])
    return out, target_nodes


def graph_batch_from_padded(xy: torch.Tensor, valid: torch.Tensor, node_mask: torch.Tensor, *, dt: float,
                            knn: int | None, radius: float | None, prediction_steps: int = 12,
                            goal: torch.Tensor | None = None, map_ref: torch.Tensor | None = None,
                            hist: torch.Tensor | None = None) -> GraphBatch:
    """A ``GraphBatch`` from padded observed windows ``xy [B, N, T, 2]`` / ``valid [B, N, T]``.

    Used for inference outside the datasets (e.g. pedestrians in a simulator); futures are empty.
    Every masked-in node must be valid at the last step. ``goal [B, N, 3]``: optional scene-frame
    goal x, y and valid per node (for goal-conditioned models).
    """
    B, N = node_mask.shape
    graph = batched_graph(xy, valid, node_mask, dt=dt, knn=knn, radius=radius)
    sizes = node_mask.sum(dim=1)
    ptr = torch.zeros(B + 1, dtype=torch.long, device=xy.device)
    ptr[1:] = sizes.cumsum(0)
    nodes = int(ptr[-1])
    is_target = torch.zeros(nodes, dtype=torch.bool, device=xy.device)
    return GraphBatch(**graph, future=xy.new_zeros(nodes, prediction_steps, 2),
                      future_valid=torch.zeros(nodes, prediction_steps, dtype=torch.bool, device=xy.device),
                      is_target=is_target, batch=torch.repeat_interleave(torch.arange(B, device=xy.device), sizes),
                      ptr=ptr, node_mask=node_mask, dataset=torch.zeros(B, dtype=torch.long, device=xy.device),
                      windows=torch.arange(B, device=xy.device), knn=knn, radius=radius, dt=dt,
                      goal=None if goal is None else goal[node_mask].to(xy.dtype),
                      map_ref=None if map_ref is None else map_ref[node_mask],
                      hist=None if hist is None else hist[node_mask].to(xy.dtype))


def _scatter_padded(values: torch.Tensor, node_mask: torch.Tensor, fill) -> torch.Tensor:
    B, N = node_mask.shape
    out = values.new_full((B * N, *values.shape[1:]), fill)
    out[node_mask.flatten()] = values
    return out.view(B, N, *values.shape[1:])


# ----------------------------------------------------------------------------- batching


def window_weights(store: WindowStore, dataset_weights: dict[str, float] | None) -> torch.Tensor | None:
    """Per-window sampling weights: each window of a dataset counts ``weight`` times (None = all 1).

    A dataset's share of an epoch is therefore proportional to ``weight x its window count``; equal
    weights give the natural mixture.
    """
    if not dataset_weights or all(dataset_weights.get(name, 1.0) == 1.0 for name in store.names):
        return None
    per_dataset = torch.tensor([dataset_weights.get(name, 1.0) for name in store.names], dtype=torch.float64)
    return per_dataset[store.dataset.cpu()]


def node_budget_batches(sizes: torch.Tensor, max_nodes: int, *, generator: torch.Generator | None = None,
                        shuffle: bool = True, weights: torch.Tensor | None = None, max_graphs: int | None = None,
                        pool: int = 64) -> list[torch.Tensor]:
    """Window-id batches of at most ``max_nodes`` nodes (a larger window gets its own batch).

    Windows are drawn in random order (or with replacement, proportionally to ``weights``, for one
    epoch's worth), then sorted by size inside pools of ~``pool`` batches so a batch holds windows
    of similar size (little padding); the batches themselves are shuffled.
    """
    sizes = sizes.cpu()
    count = len(sizes)
    if weights is not None:
        order = torch.multinomial(weights, count, replacement=True, generator=generator)
    elif shuffle:
        order = torch.randperm(count, generator=generator)
    else:
        order = torch.arange(count)
    mean = float(sizes.float().mean()) if count else 1.0
    chunk = max(1, int(pool * max_nodes / max(mean, 1.0)))
    batches = []
    for start in range(0, count, chunk):
        part = order[start:start + chunk]
        part = part[torch.argsort(sizes[part], stable=True)] if shuffle or weights is not None else part
        current, total = [], 0
        for window, size in zip(part.tolist(), sizes[part].tolist()):
            if current and (total + size > max_nodes or (max_graphs and len(current) >= max_graphs)):
                batches.append(torch.tensor(current))
                current, total = [], 0
            current.append(window)
            total += size
        if current:
            batches.append(torch.tensor(current))
    if shuffle or weights is not None:
        batches = [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]
    return batches
