"""Obstacle probe (results/walkability_2026-12-04/probe): does STREAM † + walkability map use the map?

A moving pedestrian of a held-out window gets a counterfactual goal on the far side of a non-walkable region of the
window's evaluation map (the same leakage-safe map the map model reads); everyone else keeps the window's own goals
and the whole cohort is simulated jointly in closed loop (no filter) by the same model. A model that uses the map
should walk around the region; a model without it should walk straight through.

Case rule (``select``, fixed seed ``SEED``):

* window sets: STEPS held-out test (``paper_bench.window_set('steps')``, atrium map from the STEPS train recordings)
  and ETH/UCY (``window_set('ethucy')``, per-window leave-out maps), reported separately and pooled;
* probed pedestrian: full 8-step history, mean observed speed >= ``MIN_SPEED``, current cell walkable and at least
  ``START_CLEAR`` from non-walkable cells;
* goal: centre of a walkable cell with clearance >= ``GOAL_CLEAR`` from non-walkable cells, at straight-line distance
  ``DIST`` from the pedestrian, within 90 deg of its current heading; the straight segment crosses non-walkable cells
  for >= ``MIN_CROSS`` (sampled every 0.05 m) and passes through a non-walkable cell at least ``MIN_DEPTH`` from the
  nearest walkable / unknown cell (cell centres; excludes grazing thin slivers at the map edge); a walkable detour exists (8-connected Dijkstra on the walkable cells,
  no corner cutting) of length <= ``MAX_DETOUR`` x the straight line. One goal per pedestrian, drawn uniformly from
  its valid goals;
* spread: at most one case per window; candidates are grouped by obstacle (connected non-walkable component that the
  segment crosses most; ETH/UCY: labelled on the scene's preview map) and drawn round-robin over obstacles, and within
  an obstacle round-robin over recordings, up to ``N_CASES`` per set.

Metrics of the probed pedestrian over ``STEPS`` x 0.4 s (``metrics``): enters non-walkable cells (path densified every
0.05 m), time inside (0.4 s per executed position inside), reaches the goal (within 0.5 m), detour ratio ((path length
to first arrival + remaining distance) / straight-line distance; arriving runs only), minimum clearance to non-walkable cells (until
arrival). Map vs control paired per case (mean over 2 rollouts), 95 % bootstrap CI over cases, per training seed.

    PYTHONPATH=src python simplenavsim/scripts/walkability_probe.py select
    PYTHONPATH=src python simplenavsim/scripts/walkability_probe.py sim --methods stream_goal_map_s1,... --device cuda
    PYTHONPATH=src python simplenavsim/scripts/walkability_probe.py metrics
    PYTHONPATH=src python simplenavsim/scripts/walkability_probe.py figures
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as PB  # noqa: E402
from walkability import load_grids  # noqa: E402

from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import sim as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/walkability_2026-12-04/probe"
BANK = REPO / "experiments/walkability/eval_bank.pt"
GRIDS = REPO / "experiments/walkability/eval_bank_grids.npz"
SEED, N_CASES = 20261204, 100
MIN_SPEED, GOAL_CLEAR, START_CLEAR, DIST, MIN_CROSS, MAX_DETOUR = 0.5, 0.5, 0.0, (2.5, 6.0), 1.0, 2.0
MIN_DEPTH = 0.5   # the segment passes through a non-walkable cell >= 0.5 m (cell centres) from any other cell
STEPS, DT, REACH, SAMPLE = 30, 0.4, 0.5, 0.05
ROLLOUTS = 2
STREAM = ("stream_goal_nofilter", "stream_goal_ftctl", "stream_goal_map", "stream_goal_map_blank")
# "<row>_blank": the map model with its map input blanked (map id -1: rays = 4 m, no obstacle anywhere); same
# weights and rollout seeds, so map vs blank isolates the effect of the map input itself.
BLANK = "_blank"
REFS = ("goal_straight", "orca")


# ----------------------------------------------------------------------------- map helpers


def cell_of(g, p):
    return int(math.floor((p[1] - g.y0) / g.res)), int(math.floor((p[0] - g.x0) / g.res))


def centre(g, iy, ix):
    return np.array([g.x0 + (ix + 0.5) * g.res, g.y0 + (iy + 0.5) * g.res])


def geodesic(passable: np.ndarray, src, limit: float, res: float) -> np.ndarray:
    """Dijkstra distances (m) on ``passable`` cells, 8-connected without corner cutting, up to ``limit``."""
    ny, nx = passable.shape
    dist = np.full((ny, nx), np.inf)
    dist[src] = 0.0
    heap = [(0.0, src)]
    moves = [(dy, dx, math.hypot(dy, dx) * res) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while heap:
        d, (y, x) = heapq.heappop(heap)
        if d > dist[y, x] or d > limit:
            continue
        for dy, dx, c in moves:
            yy, xx = y + dy, x + dx
            if not (0 <= yy < ny and 0 <= xx < nx) or not passable[yy, xx]:
                continue
            if dy and dx and not (passable[y, xx] and passable[yy, x]):
                continue
            if d + c < dist[yy, xx]:
                dist[yy, xx] = d + c
                heapq.heappush(heap, (d + c, (yy, xx)))
    return dist


def box_clearance(g, pts: np.ndarray, tree, centres) -> np.ndarray:
    """Distance (m) from points ``[M, 2]`` to the nearest non-walkable cell (0 inside one)."""
    if tree is None:
        return np.full(len(pts), np.inf)
    _, idx = tree.query(pts, k=min(9, len(centres)))
    idx = np.atleast_2d(idx).reshape(len(pts), -1)
    c = centres[idx]                                                    # [M, k, 2]
    d = np.maximum(np.abs(pts[:, None] - c) - g.res / 2, 0.0)
    return np.linalg.norm(d, axis=-1).min(1)


class MapInfo:
    def __init__(self, g):
        from scipy.ndimage import distance_transform_edt
        from scipy.spatial import cKDTree
        self.g = g
        self.passable = g.walkable & ~g.obstacle
        oy, ox = np.nonzero(g.obstacle)
        self.centres = np.stack([g.x0 + (ox + 0.5) * g.res, g.y0 + (oy + 0.5) * g.res], 1)
        self.tree = cKDTree(self.centres) if len(self.centres) else None
        self.clear = distance_transform_edt(~g.obstacle) * g.res - g.res / 2 if len(self.centres) else np.full(g.obstacle.shape, np.inf)
        self.depth = distance_transform_edt(g.obstacle) * g.res      # obstacle cells: distance to the nearest other cell

    def clearance(self, pts):
        return box_clearance(self.g, np.asarray(pts, float).reshape(-1, 2), self.tree, self.centres)


def densify_path(p: np.ndarray, spacing: float = SAMPLE) -> np.ndarray:
    seg = np.diff(p, axis=0)
    n = np.maximum(1, np.ceil(np.linalg.norm(seg, axis=1) / spacing).astype(int))
    t = np.concatenate([np.arange(k) / k for k in n])
    rep = np.repeat(np.arange(len(n)), n)
    return np.concatenate([p[:-1][rep] + t[:, None] * seg[rep], p[-1:]])


# ----------------------------------------------------------------------------- selection


def load_maps():
    import torch
    payload = torch.load(BANK, map_location="cpu", weights_only=False)
    return payload["index"], load_grids(GRIDS)


def map_id(set_name: str, w, index) -> int:
    return int(index["steps"] if set_name == "steps" else index[w.scene_id])


def candidates(set_name: str, wins, index, grids, rng) -> list[dict]:
    from scipy import ndimage
    labels = {}
    if set_name == "steps":
        labels["steps"] = (grids[index["steps"]], ndimage.label(grids[index["steps"]].obstacle)[0])
    else:
        for scene in {w.dataset for w in wins}:
            g = grids[index[f"preview:{scene}"]]
            labels[scene] = (g, ndimage.label(g.obstacle)[0])
    infos, out = {}, []
    for w in wins:
        mid = map_id(set_name, w, index)
        if mid not in infos:
            infos[mid] = MapInfo(grids[mid])
        info = infos[mid]
        g = info.g
        if not g.obstacle.any():
            continue
        x = w.inputs()
        vel, speed = S.observed_motion(x["obs"][None], x["obs_valid"][None])
        vel, speed = vel[0], speed[0]
        ny, nx = g.obstacle.shape
        gy, gx = np.mgrid[0:ny, 0:nx]
        cell_xy = np.stack([g.x0 + (gx + 0.5) * g.res, g.y0 + (gy + 0.5) * g.res], -1)
        goal_ok = info.passable & (info.clear >= GOAL_CLEAR)
        lab_g, lab = labels["steps" if set_name == "steps" else w.dataset]
        for i in range(len(w.agent_ids)):
            if not x["obs_valid"][i].all() or speed[i] < MIN_SPEED or np.linalg.norm(vel[i]) < 1e-3:
                continue
            p = x["obs"][i, -1]
            sy, sx = cell_of(g, p)
            if not (0 <= sy < ny and 0 <= sx < nx) or not info.passable[sy, sx] or info.clearance(p)[0] < START_CLEAR:
                continue
            rel = cell_xy - p
            d = np.linalg.norm(rel, axis=-1)
            fwd = (rel @ (vel[i] / np.linalg.norm(vel[i]))) >= 0
            cand = np.argwhere(goal_ok & (d >= DIST[0]) & (d <= DIST[1]) & fwd)
            if not len(cand):
                continue
            # straight-line crossing length (vectorised over candidates)
            t = np.arange(0, 1 + 1e-9, SAMPLE / DIST[1])
            ends = cell_xy[cand[:, 0], cand[:, 1]]
            pts = p + t[None, :, None] * (ends - p)[:, None]                  # [C, K, 2]
            occ = g.lookup(pts)
            cross = occ.sum(1) * (d[cand[:, 0], cand[:, 1]] * SAMPLE / DIST[1])
            py = np.clip(np.floor((pts[..., 1] - g.y0) / g.res).astype(int), 0, ny - 1)
            px = np.clip(np.floor((pts[..., 0] - g.x0) / g.res).astype(int), 0, nx - 1)
            depth = np.where(occ, info.depth[py, px], 0.0).max(1)
            keep = (cross >= MIN_CROSS) & (depth >= MIN_DEPTH - 1e-6)
            if not keep.any():
                continue
            cand, ends, cross, occ, pts = cand[keep], ends[keep], cross[keep], occ[keep], pts[keep]
            geo = geodesic(info.passable, (sy, sx), MAX_DETOUR * DIST[1] + 1.0, g.res)
            straight = np.linalg.norm(ends - p, axis=-1)
            gd = geo[cand[:, 0], cand[:, 1]]
            ok = np.isfinite(gd) & (gd <= MAX_DETOUR * straight)
            if not ok.any():
                continue
            j = int(rng.choice(np.flatnonzero(ok)))
            crossed = pts[j][occ[j]]
            ly = np.floor((crossed[:, 1] - lab_g.y0) / lab_g.res).astype(int)
            lx = np.floor((crossed[:, 0] - lab_g.x0) / lab_g.res).astype(int)
            inb = (ly >= 0) & (ly < lab.shape[0]) & (lx >= 0) & (lx < lab.shape[1])
            ids = lab[ly[inb], lx[inb]]
            ids = ids[ids > 0]
            if len(ids):
                obstacle = f"{w.dataset}:{np.bincount(ids).argmax()}"
            else:   # not an obstacle on the preview map: key by the crossed region's centre (1 m)
                c = np.round(crossed.mean(0)).astype(int)
                obstacle = f"{w.dataset}:c{c[0]}_{c[1]}"
            out.append({"set": set_name, "scene_id": w.scene_id, "dataset": w.dataset, "recording": w.recording,
                        "agent": i, "map_id": mid, "obstacle": obstacle, "speed": float(speed[i]),
                        "start_x": float(p[0]), "start_y": float(p[1]), "goal_x": float(ends[j][0]), "goal_y": float(ends[j][1]),
                        "straight": float(straight[j]), "cross": float(cross[j]), "geodesic": float(gd[j]),
                        "n_valid_goals": int(ok.sum()), "start_clear": float(info.clearance(p)[0]),
                        "goal_clear": float(info.clearance(ends[j])[0])})
    return out


def spread(cands: list[dict], n: int, rng) -> list[dict]:
    """At most one case per window; round-robin over obstacles, within an obstacle over recordings."""
    by_win = {}
    for c in rng.permutation(len(cands)):
        by_win.setdefault(cands[c]["scene_id"], cands[c])
    pool = list(by_win.values())
    obstacles = {}
    for c in pool:
        obstacles.setdefault(c["obstacle"], {}).setdefault(c["recording"], []).append(c)
    queues = []
    for ob in sorted(obstacles):
        recs = obstacles[ob]
        order, names = [], sorted(recs)
        rng.shuffle(names)
        while any(recs[r] for r in names):
            for r in names:
                if recs[r]:
                    order.append(recs[r].pop(0))
        queues.append(order)
    rng.shuffle(queues)
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


def cmd_select(args) -> None:
    index, grids = load_maps()
    rows, summary = [], {}
    for set_name in ("steps", "ethucy"):
        rng = np.random.default_rng(SEED)
        wins = PB.window_set(set_name)
        cands = candidates(set_name, wins, index, grids, rng)
        pick = spread(cands, N_CASES, rng)
        summary[set_name] = {"windows": len(wins), "candidates": len(cands),
                             "windows_with_candidate": len({c["scene_id"] for c in cands}),
                             "obstacles_with_candidate": len({c["obstacle"] for c in cands}),
                             "selected": len(pick), "selected_obstacles": len({c["obstacle"] for c in pick}),
                             "selected_recordings": len({c["recording"] for c in pick})}
        print(set_name, summary[set_name], flush=True)
        rows += pick
    cases = pd.DataFrame(rows)
    cases.insert(0, "case", [f"{s}-{k:03d}" for s, k in zip(cases["set"], cases.groupby("set").cumcount())])
    args.out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out / "cases.csv", index=False)
    (args.out / "selection.json").write_text(json.dumps({"rule": {"seed": SEED, "n_cases": N_CASES, "min_speed": MIN_SPEED,
        "goal_clearance": GOAL_CLEAR, "start_clearance": START_CLEAR, "distance": DIST, "min_cross": MIN_CROSS, "min_depth": MIN_DEPTH, "max_detour": MAX_DETOUR}, **summary}, indent=1))
    print(cases.groupby(["set", "obstacle"]).size().to_string())


# ----------------------------------------------------------------------------- simulation


def case_windows(cases: pd.DataFrame) -> dict:
    wins = {}
    for set_name in cases["set"].unique():
        need = set(cases.loc[cases["set"] == set_name, "scene_id"])
        wins.update({w.scene_id: w for w in PB.window_set(set_name) if w.scene_id in need})
    return wins


def case_inputs(cases: pd.DataFrame, wins: dict) -> dict:
    x = S.pad([wins[s] for s in cases["scene_id"]])
    b = np.arange(len(cases))
    x["goal"][b, cases["agent"].to_numpy()] = cases[["goal_x", "goal_y"]].to_numpy()
    x["map_id"] = cases["map_id"].to_numpy()
    return x


def cmd_sim(args) -> None:
    cases = pd.read_csv(args.out / "cases.csv")
    wins = case_windows(cases)
    tdir = args.out / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    for method in args.methods.split(","):
        seeds = range(ROLLOUTS) if PB.stochastic(method) else [0]
        fn = None
        for seed in seeds:
            path = tdir / f"{method}_r{seed}.npz"
            if path.exists():
                continue
            blank = BLANK + "_s" in method
            fn = fn or PB.make_sim(method.replace(BLANK, ""), "steps", args.device)
            res = {}
            for lo in range(0, len(cases), 32):
                part = cases.iloc[lo:lo + 32]
                x = case_inputs(part, wins)
                if blank:
                    x["map_id"] = np.full(len(part), -1)
                traj = fn(x, STEPS, seed=seed, dataset="")
                for b, (_, c) in enumerate(part.iterrows()):
                    res[c["case"]] = np.asarray(traj[b, :len(wins[c["scene_id"]].agent_ids)], np.float32)
            np.savez_compressed(path, **res)
            print(f"{method} r{seed}: done", flush=True)


# ----------------------------------------------------------------------------- metrics


def case_metrics(info: MapInfo, start, goal, path) -> dict:
    p = np.concatenate([start[None], path])                       # [T+1, 2]
    straight = float(np.linalg.norm(goal - start))
    dg = np.linalg.norm(p - goal, axis=-1)
    arrive = np.flatnonzero(dg <= REACH)
    reached = len(arrive) > 0
    end = int(arrive[0]) if reached else len(p) - 1
    seglen = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    dense = densify_path(p)
    inside_steps = info.g.lookup(path)
    upto = densify_path(p[:end + 1]) if end > 0 else p[:1]
    return {"enters": float(info.g.lookup(dense).any()), "time_inside": float(inside_steps.sum() * DT),
            "reached": float(reached), "detour": float((seglen[:end].sum() + dg[end]) / straight) if reached else np.nan,
            "min_clearance": float(info.clearance(upto).min()), "min_goal_dist": float(dg.min()),
            "final_goal_dist": float(dg[-1])}


METRICS = ("enters", "time_inside", "detour", "reached", "min_clearance", "min_goal_dist", "final_goal_dist")
FIG_METRICS = METRICS[:5]


def methods_runs() -> list[tuple[str, str, int, int]]:
    """(row, method file, training seed, rollout seed)."""
    out = [(r, r, 0, 0) for r in REFS]
    for m in STREAM:
        for k in PB.SEEDS:
            for r in range(ROLLOUTS):
                out.append((m, f"{m}_s{k}", k, r))
    return out


def cmd_metrics(args) -> None:
    cases = pd.read_csv(args.out / "cases.csv")
    index, grids = load_maps()
    infos = {mid: MapInfo(grids[mid]) for mid in cases["map_id"].unique()}
    rows = []
    for row, method, k, r in methods_runs():
        path = args.out / "trajectories" / f"{method}_r{r}.npz"
        if not path.exists():
            print("missing", path)
            continue
        traj = np.load(path)
        for _, c in cases.iterrows():
            t = traj[c["case"]][int(c["agent"])]
            m = case_metrics(infos[c["map_id"]], np.array([c["start_x"], c["start_y"]]), np.array([c["goal_x"], c["goal_y"]]), t)
            rows.append({"case": c["case"], "set": c["set"], "row": row, "seed": k, "rollout": r, **m})
    per = pd.DataFrame(rows)
    per.to_csv(args.out / "per_case.csv", index=False)
    stats(per, args.out)
    deviation(cases, args.out)


def deviation(cases: pd.DataFrame, out: Path) -> None:
    """Mean / final distance (m) between the probed pedestrian's paths of two runs: map vs blanked map (same weights
    and rollout seed: the map input's effect) next to rollout r0 vs r1 of the map model (sampling noise)."""
    rows = []
    load = lambda m, r: np.load(out / "trajectories" / f"{m}_r{r}.npz")
    for k in PB.SEEDS:
        try:
            runs = {(m, r): load(f"{m}_s{k}", r) for m in ("stream_goal_map", "stream_goal_map_blank", "stream_goal_ftctl")
                    for r in range(ROLLOUTS)}
        except FileNotFoundError:
            continue
        for _, c in cases.iterrows():
            i = int(c["agent"])
            P = lambda m, r: runs[(m, r)][c["case"]][i]
            for name, a, b in (("map vs blank (r0)", ("stream_goal_map", 0), ("stream_goal_map_blank", 0)),
                               ("map vs blank (r1)", ("stream_goal_map", 1), ("stream_goal_map_blank", 1)),
                               ("map r0 vs r1", ("stream_goal_map", 0), ("stream_goal_map", 1)),
                               ("map vs control (r0)", ("stream_goal_map", 0), ("stream_goal_ftctl", 0))):
                d = np.linalg.norm(P(*a) - P(*b), axis=-1)
                rows.append({"case": c["case"], "set": c["set"], "seed": k, "pair": name, "mean": float(d.mean()),
                             "final": float(d[-1]), "at_4s": float(d[9])})
    dev = pd.DataFrame(rows)
    dev.to_csv(out / "deviation_per_case.csv", index=False)
    summ = dev.groupby(["pair", "seed"])[["at_4s", "mean", "final"]].mean()
    summ.to_csv(out / "deviation.csv")
    print(summ.to_string())


def boot_ci(x: np.ndarray, rng, reps: int = 2000) -> tuple[float, float, float]:
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    b = x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# "strict": cases whose goal is >= 0.75 m and start >= 0.25 m from non-walkable cells (fewer grazing cases)
SUBSETS = ((("steps",), "steps"), (("ethucy",), "ethucy"), (("steps", "ethucy"), "pooled"), ("strict", "pooled_strict"))
STRICT = (0.75, 0.25)


def subset(mean: pd.DataFrame, sets) -> pd.DataFrame:
    if sets == "strict":
        return mean[mean["strict"]]
    return mean[mean["set"].isin(sets)]


def stats(per: pd.DataFrame, out: Path) -> None:
    rng = np.random.default_rng(0)
    cases = pd.read_csv(out / "cases.csv").set_index("case")
    strict = (cases["goal_clear"] >= STRICT[0]) & (cases["start_clear"] >= STRICT[1])
    mean = per.groupby(["set", "row", "seed", "case"])[list(METRICS)].mean().reset_index()   # mean over rollouts
    mean["strict"] = mean["case"].map(strict)
    level = []
    for sets, name in SUBSETS:
        sub = subset(mean, sets)
        for row, g in sub.groupby("row"):
            seed_case = g.groupby("case")[list(METRICS)].mean()          # mean over training seeds
            for metric in METRICS:
                mu, lo, hi = boot_ci(seed_case[metric].to_numpy(), rng)
                level.append({"set": name, "row": row, "metric": metric, "mean": mu, "lo": lo, "hi": hi,
                              "n": int(seed_case[metric].notna().sum()),
                              **{f"s{k}": float(g[g.seed == k][metric].mean()) for k in PB.SEEDS if (g.seed == k).any()}})
    levels = pd.DataFrame(level)
    levels.to_csv(out / "levels.csv", index=False)
    pairs = []
    for a, b in (("stream_goal_map", "stream_goal_ftctl"), ("stream_goal_map", "stream_goal_map_blank"),
                 ("stream_goal_map", "stream_goal_nofilter"),
                 ("stream_goal_ftctl", "stream_goal_nofilter")):
        for sets, name in SUBSETS:
            sub = subset(mean, sets)
            for metric in METRICS:
                rec = {"set": name, "a": a, "b": b, "metric": metric}
                signs = []
                for k in PB.SEEDS:
                    A = sub[(sub.row == a) & (sub.seed == k)].set_index("case")[metric]
                    B = sub[(sub.row == b) & (sub.seed == k)].set_index("case")[metric]
                    if not len(A) or not len(B):
                        signs.append(None)
                        continue
                    d = (A - B).dropna()
                    mu, lo, hi = boot_ci(d.to_numpy(), rng)
                    rec.update({f"s{k}": mu, f"s{k}_lo": lo, f"s{k}_hi": hi, f"s{k}_n": len(d)})
                    signs.append(1 if lo > 0 else -1 if hi < 0 else 0)
                rec["claim"] = ("yes (+)" if all(s == 1 for s in signs) else "yes (-)" if all(s == -1 for s in signs)
                                else "incomplete" if None in signs else "no")
                pairs.append(rec)
    pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)
    print(levels.to_string(), "\n", pd.DataFrame(pairs).to_string())


# ----------------------------------------------------------------------------- figures

ROWS = ("goal_straight", "orca", "stream_goal_nofilter", "stream_goal_ftctl", "stream_goal_map", "stream_goal_map_blank")
NAMES = {"goal_straight": "Straight to goal", "orca": "ORCA †\n(no obstacles)", "stream_goal_nofilter": "STREAM †",
         "stream_goal_ftctl": "STREAM † FT\n(no map, control)", "stream_goal_map": "STREAM † FT\n+ map", "stream_goal_map_blank": "STREAM † FT + map,\nmap input blanked"}
COL = {"goal_straight": "#999999", "orca": "#56B4E9", "stream_goal_nofilter": "#E69F00", "stream_goal_ftctl": "#D55E00",
       "stream_goal_map": "#0072B2", "stream_goal_map_blank": "#CC79A7"}
MLABEL = {"enters": ("Enters non-walkable\n(% of runs)", 100), "time_inside": ("Time inside\nnon-walkable (s)", 1),
          "detour": ("Detour ratio\n(path / straight line)", 1), "reached": ("Reaches goal\nwithin 12 s (%)", 100),
          "min_clearance": ("Min. clearance to\nnon-walkable (m)", 1)}


def theme():
    import seaborn as sns
    from paper_figure_qual import FLOOR
    sns.set_theme(context="paper", style="white", font="DejaVu Sans",
                  rc={"axes.facecolor": "white", "axes.edgecolor": "#d6d6d2", "pdf.fonttype": 42})
    return FLOOR


def fig_bars(out: Path, set_name: str) -> Path:
    import matplotlib.pyplot as plt
    from paper_figure_qual import INK
    theme()
    lv = pd.read_csv(out / "levels.csv")
    lv = lv[lv["set"] == set_name]
    fig, axes = plt.subplots(1, len(FIG_METRICS), figsize=(7.16, 2.3), gridspec_kw={"wspace": 0.55})
    for ax, metric in zip(axes, FIG_METRICS):
        label, scale = MLABEL[metric]
        for j, row in enumerate(ROWS):
            r = lv[(lv.row == row) & (lv.metric == metric)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.bar(j, r["mean"] * scale, color=COL[row], width=0.72, edgecolor="none")
            ax.errorbar(j, r["mean"] * scale, yerr=[[(r["mean"] - r["lo"]) * scale], [(r["hi"] - r["mean"]) * scale]],
                        color=INK, lw=0.8, capsize=1.6)
            seeds = [r[f"s{k}"] for k in PB.SEEDS if f"s{k}" in r and pd.notna(r[f"s{k}"])]
            if row.startswith("stream") and seeds:
                ax.scatter(np.full(len(seeds), j) + np.array([-0.18, 0, 0.18])[:len(seeds)], np.array(seeds) * scale,
                           s=6, color="white", edgecolor=INK, linewidth=0.5, zorder=4)
        ax.set_title(label, fontsize=7, color=INK)
        ax.set_xticks([])
        ax.tick_params(labelsize=6.5, length=2)
        if metric == "detour":
            ax.axhline(1, color="#bbbbbb", lw=0.6, zorder=0)
            ax.set_ylim(0.9, None)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[r]) for r in ROWS]
    fig.legend(handles, [NAMES[r].replace("\n", " ") for r in ROWS], loc="lower center", ncol=6, fontsize=6.2,
               frameon=False, bbox_to_anchor=(0.5, -0.06), handlelength=1.2, columnspacing=1.2)
    n = int(lv[(lv.metric == "enters") & (lv.row == "stream_goal_map")]["n"].iloc[0]) if len(lv) else 0
    title = {"steps": "STEPS atrium (held out)", "ethucy": "ETH/UCY (zero-shot)", "pooled": "STEPS + ETH/UCY"}[set_name]
    fig.suptitle(f"Obstacle probe, {title}: {n} cases; mean, 95% bootstrap CI over cases, dots = training seeds",
                 fontsize=7.5, color=INK, y=1.1)
    stem = out / "figures" / f"probe_bars_{set_name}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03, dpi=250)
    plt.close(fig)
    return stem.with_suffix(".png")


def fig_example(out: Path, case: str, seed: int = 1, rollout: int = 0) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from paper_figure_qual import GREY, INK, person, heading_of
    floor = theme()
    cases = pd.read_csv(out / "cases.csv").set_index("case")
    c = cases.loc[case]
    index, grids = load_maps()
    g = grids[int(c["map_id"])]
    w = case_windows(cases.loc[[case]].reset_index())[c["scene_id"]]
    i = int(c["agent"])
    start, goal = np.array([c["start_x"], c["start_y"]]), np.array([c["goal_x"], c["goal_y"]])
    per = pd.read_csv(out / "per_case.csv")
    panels = [("stream_goal_ftctl", "STREAM † FT, no map (control)"), ("stream_goal_map", "STREAM † FT + map"),
              ("recorded", "Recorded (real context)")]
    sims = {m: np.load(out / "trajectories" / f"{m}_s{seed}_r{rollout}.npz")[case] for m, _ in panels[:2]}
    T = STEPS
    fut = np.where(w.future_valid[..., None], w.future, np.nan)[:, :T]
    sims["recorded"] = fut
    pts = np.concatenate([start[None], goal[None], sims["stream_goal_ftctl"][i], sims["stream_goal_map"][i]])
    lo, hi = pts.min(0) - 2.0, pts.max(0) + 2.0
    c0, half = (lo + hi) / 2, (hi - lo) / 2
    half = np.maximum(half, max(half) * 0.75)
    lim = ((c0[0] - half[0], c0[0] + half[0]), (c0[1] - half[1], c0[1] + half[1]))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 7.16 / 3 * half[1] / half[0] + 0.55), gridspec_kw={"wspace": 0.04})
    cmap = ListedColormap([(0, 0, 0, 0), (0.62, 0.63, 0.66, 0.85)])
    probe = "#0072B2"
    for ax, (m, title) in zip(axes, panels):
        ax.set_facecolor(floor)
        ax.imshow(g.obstacle.astype(int), origin="lower", extent=g.extent, cmap=cmap, vmin=0, vmax=1,
                  interpolation="nearest", zorder=0)
        ax.set_xlim(lim[0]); ax.set_ylim(lim[1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d6d6d2"); s.set_linewidth(0.8)
        sim = sims[m]
        for j in range(len(w.agent_ids)):
            if j == i:
                continue
            p = np.concatenate([w.obs[j, -1:], sim[j]])
            ax.plot(p[:, 0], p[:, 1], color=GREY, lw=0.5, alpha=0.8, zorder=1)
        hist = w.obs[i][w.obs_valid[i]]
        ax.plot(hist[:, 0], hist[:, 1], color=probe, lw=0.7, alpha=0.35, zorder=2)
        p = np.concatenate([start[None], sim[i]])
        ok = np.isfinite(p).all(1)
        p = p[ok]
        if m == "recorded":
            ax.plot(p[:, 0], p[:, 1], color=probe, lw=1.0, ls=(0, (2.4, 1.6)), zorder=3)
        else:
            ax.plot(p[:, 0], p[:, 1], color=probe, lw=1.1, zorder=3, solid_capstyle="round")
            ticks = [k for k in range(1, len(p)) if k % 5 == 0]
            ax.scatter(p[ticks, 0], p[ticks, 1], s=4, color=probe, zorder=4, linewidths=0)
        person(ax, start, heading_of(np.concatenate([hist, p[1:]]), len(hist) - 1), probe, start=True, scale=1.6, z=5)
        if len(p) > 2:
            person(ax, p[-1], heading_of(p, len(p) - 1), probe, scale=1.6, z=6)
        ax.scatter([goal[0]], [goal[1]], marker="*", s=70, color="#D55E00", edgecolor="white", linewidth=0.5, zorder=7)
        ax.add_patch(plt.Circle(goal, REACH, fill=False, ec="#D55E00", lw=0.6, ls=":", zorder=7))
        if m != "recorded":
            r = per[(per.case == case) & (per.row == m) & (per.seed == seed) & (per.rollout == rollout)].iloc[0]
            sub = f"inside {r['time_inside']:.1f} s, clearance {r['min_clearance']:.2f} m, " + ("reached" if r["reached"] else "not reached")
        else:
            sub = f"recorded track: {w.future_valid[i, :T].sum() * DT:.1f} s of 12 s (goal is counterfactual)"
        ax.set_title(title, fontsize=8, color=INK, pad=11)
        ax.text(0.5, 1.012, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3, color="#555b6e")
    x1, y0 = lim[0][1] - 0.4, lim[1][0] + 0.4
    axes[0].plot([x1 - 1, x1], [y0, y0], color=INK, lw=1.6, solid_capstyle="butt", zorder=9)
    axes[0].text(x1 - 0.5, y0 + 0.12, "1 m", ha="center", va="bottom", fontsize=6.5, color=INK, zorder=9)
    fig.text(0.5, 0.005, f"{case} ({c['scene_id']}), training seed {seed}, rollout {rollout}. Blue = probed pedestrian "
             "(faint: observed 3.2 s; dots every 2 s; 12 s), star = probe goal (0.5 m ring), grey cells = non-walkable map, "
             "grey lines = other pedestrians", ha="center", va="bottom", fontsize=5.8, color="#555b6e", wrap=True)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.07)
    stem = out / "figures" / f"probe_example_{case}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03, dpi=250)
    plt.close(fig)
    return stem.with_suffix(".png")


def fig_effect(out: Path) -> Path:
    """How far the probed pedestrian's path moves when the map input is blanked (same weights, same rollout seed),
    next to sampling noise (two rollouts of the map model) and map vs control."""
    import matplotlib.pyplot as plt
    from paper_figure_qual import INK
    theme()
    dev = pd.read_csv(out / "deviation_per_case.csv")
    dev["pair"] = dev["pair"].str.replace(r" \(r[01]\)", "", regex=True)
    per_seed = dev.groupby(["pair", "seed"])[["at_4s", "final"]].mean().reset_index()
    pairs = [("map vs blank", "map input\nblanked", "#CC79A7"),
             ("map r0 vs r1", "other rollout\nseed", "#999999"),
             ("map vs control", "control\nfine-tune", "#D55E00")]
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.0), gridspec_kw={"wspace": 0.3})
    rng = np.random.default_rng(0)
    for ax, col, title in zip(axes, ("at_4s", "final"), ("after 4 s", "after 12 s")):
        for j, (name, _, colour) in enumerate(pairs):
            case = dev[dev.pair == name].groupby("case")[col].mean().to_numpy()
            mu, lo, hi = boot_ci(case, rng)
            ax.bar(j, mu, color=colour, width=0.7)
            ax.errorbar(j, mu, yerr=[[mu - lo], [hi - mu]], color=INK, lw=0.8, capsize=1.6)
            sv = per_seed[per_seed.pair == name][col].to_numpy()
            ax.scatter(j + np.array([-0.18, 0, 0.18])[:len(sv)], sv, s=6, color="white", edgecolor=INK, linewidth=0.5, zorder=4)
        ax.tick_params(labelsize=6.3, length=2)
        ax.set_xticks(range(len(pairs)), [p[1] for p in pairs], fontsize=6.3)
        ax.set_title(f"Path change {title} (m)", fontsize=7, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Probed pedestrian of STREAM † FT + map vs the same run with ...\n(distance between the two paths; mean, "
                 "95% bootstrap CI over cases, dots = training seeds)", fontsize=6.5, color=INK, y=1.08)
    stem = out / "figures" / "probe_map_effect"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03, dpi=250)
    plt.close(fig)
    return stem.with_suffix(".png")


def example_cases(out: Path, seed: int = 1) -> list[str]:
    """Documented pick: cases where the control enters non-walkable cells in (seed, rollout 0); the one with the
    longest straight-line crossing in STEPS and in each of the two ETH/UCY scenes with the most such cases."""
    cases = pd.read_csv(out / "cases.csv").set_index("case")
    per = pd.read_csv(out / "per_case.csv")
    ctl = per[(per.row == "stream_goal_ftctl") & (per.seed == seed) & (per.rollout == 0) & (per.enters > 0)]
    pool = cases.loc[ctl["case"]]
    pick = [pool[pool["set"] == "steps"]["cross"].idxmax()] if (pool["set"] == "steps").any() else []
    eu = pool[pool["set"] == "ethucy"]
    for scene in eu["dataset"].value_counts().index[:2]:
        pick.append(eu[eu["dataset"] == scene]["cross"].idxmax())
    return pick


def cmd_figures(args) -> None:
    for s in ("steps", "ethucy", "pooled"):
        print(fig_bars(args.out, s))
    print(fig_effect(args.out))
    if args.cases == "auto":
        args.cases = ",".join(example_cases(args.out, args.seed))
    for case in (args.cases.split(",") if args.cases else []):
        print(fig_example(args.out, case, args.seed))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "sim", "metrics", "figures"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--methods", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cases", default="")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    {"select": cmd_select, "sim": cmd_sim, "metrics": cmd_metrics, "figures": cmd_figures}[args.cmd](args)


if __name__ == "__main__":
    main()
