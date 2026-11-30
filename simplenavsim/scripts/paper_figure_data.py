"""Real data for the vector overview figures of the STREAM paper (results/paper_runs_2026-11-27/figures).

Nothing here is hand-made: every coordinate comes from the converted 2.5 Hz world-coordinate tracks
(``datasets/<name>/converted/*.traj.parquet``, metres, one step = 0.4 s), from the saved closed-loop rollouts
(``results/paper_runs_2026-11-27/ethucy/trajectories``) or from a re-run of STREAM's soft ORCA filter that records the
filter's internals. Every item carries its dataset / recording / window id / start step / track ids / source files and
the selection rule, so the choice is reproducible. All selection is deterministic (sorted inputs, fixed seed).

Stages:

* ``capture`` (GPU, ~minutes): STREAM-goal † and STREAM goal-free (model seeds 1-3, rollout seed 0) closed loop on the
  549 ETH/UCY windows (``paper_bench.window_set("ethucy")``), batched exactly as ``paper_bench.simulate`` (so the
  rollouts reproduce ``stream_*_s<k>_r0.npz``), with the soft ORCA filter (``hybrid.OrcaExecutor``, r = 0.15 m,
  gap = 0.4 m, subgoal 1) replaced by a numerically identical copy that records, per agent and 0.4 s step, the current
  position, STREAM's proposed next position, whether the agent was corrected (``free`` mask) and the executed
  position after the 4 x 0.1 s ORCA substeps. Writes ``figures/figure_data_cache/capture_<method>.npz``.
* ``build`` (CPU): items 1-6 -> ``figures/figure_real_data.json`` + one preview PNG per item in
  ``figures/figure_data_preview/``; prints the two log numbers.

    PYTHONPATH=src python simplenavsim/scripts/paper_figure_data.py capture --device cuda
    PYTHONPATH=src python simplenavsim/scripts/paper_figure_data.py build
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as P  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import hybrid as H  # noqa: E402
from simplenavsim.realism import sim as S  # noqa: E402

REPO = P.REPO
RUN = REPO / "results/paper_runs_2026-11-27"
FIG = RUN / "figures"
CACHE = FIG / "figure_data_cache"
PREVIEW = FIG / "figure_data_preview"
OUT_JSON = FIG / "figure_real_data.json"
TRAJ = RUN / "ethucy/trajectories"
CAPTURE_METHODS = [f"stream_goal_s{k}" for k in P.SEEDS] + [f"stream_nogoal_s{k}" for k in P.SEEDS]
MOVED = 1e-3                      # paper_diag.MOVED: an agent-step counts as modified if |executed - proposed| > 1 mm
H8 = 20                           # 8 s = 20 steps of 0.4 s


def rel(p: Path) -> str:
    """Repository-relative path (symlinks such as ``datasets/`` are kept, not resolved)."""
    p = Path(p).absolute()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


# ============================================================================ capture (soft-filter internals)


class RecordingOrca(H.OrcaExecutor):
    """``hybrid.OrcaExecutor.step`` line for line (same float64 CPU arithmetic, so the executed steps are identical),
    additionally recording per step: current position, proposed next position ``pos + pref * dt`` (= STREAM's first
    forecast step for subgoal 1), the ``free`` mask (True = executes STREAM's step unchanged) and the 4 substep
    positions. One record list per ``start`` (= per batch of windows)."""

    def start(self, x):
        if not hasattr(self, "records"):
            self.records = []
        self.records.append([])
        return super().start(x)

    def step(self, s, cur, plan, node_mask):
        dev, dtype = cur.device, cur.dtype
        pos, plan = H._cpu(cur), H._cpu(plan)
        pos0 = pos.clone()
        pref = H._desired(pos, plan, self.subgoal)
        free, limit = None, s.max_speed
        prop = pos + pref * D.DT
        if self.gap is not None:
            d = torch.linalg.norm(prop[:, :, None] - prop[:, None], dim=-1)
            pair = s.agents[:, :, None] & s.agents[:, None, :] & ~torch.eye(d.shape[1], dtype=torch.bool)[None]
            free = (torch.where(pair, d, torch.inf).min(-1).values >= self.gap)[..., None]
            limit = torch.maximum(s.max_speed, torch.linalg.norm(pref, dim=-1))
        subs = []
        for _ in range(S.SUBSTEPS):
            s.vel = H.orca_velocities(pos, s.vel, pref, s.agents, s.rad, limit, D.DT / S.SUBSTEPS, self.params)
            if free is not None:
                s.vel = torch.where(free & s.agents[..., None], pref, s.vel)
            pos = pos + s.vel * (D.DT / S.SUBSTEPS)
            subs.append(pos.clone())
        out = pos.to(dev, dtype)
        self.records[-1].append({"cur": pos0.numpy(), "plan0": plan[:, :, 0].numpy(), "prop": prop.numpy(),
                                 "free": (free[..., 0] if free is not None else torch.zeros_like(s.agents)).numpy(),
                                 "subs": torch.stack(subs, 2).numpy(), "exec": out.double().cpu().numpy()})
        return out, s


def capture_path(method, steps):
    return CACHE / (f"capture_{method}.npz" if steps == D.MAX_STEPS else f"capture_{method}_{steps}steps.npz")


def groups_of(wins):
    """``paper_bench.simulate``'s batching (sorted by dataset / recording / cohort size, <= 32, one dataset each)."""
    order = sorted(wins, key=lambda w: (w.dataset, w.recording, len(w.agent_ids)))
    groups, cur = [], []
    for w in order:
        if cur and (len(cur) == 32 or cur[0].dataset != w.dataset):
            groups.append(cur)
            cur = []
        cur.append(w)
    return groups + ([cur] if cur else [])


def cmd_capture(args):
    wins = P.window_set("ethucy")
    cal = P.calibration()
    sfm_p, (orca_p, orca_r) = S.calibrated(cal["sfm"], "sfm"), S.calibrated(cal["orca"], "orca")
    spec = cal["hybrid"]["orcas"]
    base_ex = H.executor(spec, sfm_p, orca_p, orca_r)
    CACHE.mkdir(parents=True, exist_ok=True)
    for method in args.methods.split(","):
        path = capture_path(method, args.steps)
        if path.exists() and not args.force:
            print("exists", path)
            continue
        variant, k = re.fullmatch(r"(stream_[a-z]+)_s(\d)", method).groups()
        ckpt = P.RUNS / P.VARIANT[variant].format(k=k) / "checkpoints/best.pt"
        rec = RecordingOrca(base_ex.params, base_ex.radius, base_ex.subgoal, base_ex.gap)
        model = S.Stars(ckpt, device=args.device).with_oversample(1).with_executor(rec)
        out = {}
        groups = groups_of(wins)
        for gi, g in enumerate(groups[:args.max_groups] if args.max_groups else groups):
            traj = model(S.pad(g), args.steps, seed=0, dataset=g[0].dataset)
            r = rec.records[-1]
            stack = lambda key: np.stack([s[key] for s in r], 2)          # [B, N, T(, ...)]
            cur, prop, free, subs, ex = stack("cur"), stack("prop"), stack("free"), stack("subs"), stack("exec")
            plan0 = stack("plan0")
            for b, w in enumerate(g):
                n = len(w.agent_ids)
                sid = w.scene_id
                out[f"{sid}|traj"] = np.asarray(traj[b, :n], np.float64)          # [n, steps, 2]
                out[f"{sid}|cur"], out[f"{sid}|prop"], out[f"{sid}|plan0"] = cur[b, :n], prop[b, :n], plan0[b, :n]
                out[f"{sid}|free"], out[f"{sid}|exec"] = free[b, :n], ex[b, :n]
                if variant == "stream_goal" and k == "1":
                    out[f"{sid}|subs"] = subs[b, :n]                              # [n, 50, 4, 2]
            rec.records.clear()
            print(method, g[0].scene_id, len(g), flush=True)
        if args.max_groups:   # smoke test: compare with the saved rollout, do not save
            with np.load(TRAJ / f"{method}_r0.npz") as f:
                dev = max(float(np.nanmax(np.abs(f[k.split('|')[0]][:, :v.shape[1]] - v[:, :f[k.split('|')[0]].shape[1]])))
                          for k, v in out.items() if k.endswith("|traj"))
            print("smoke: max |re-run - saved| =", dev)
            continue
        meta = {"method": method, "checkpoint": rel(ckpt), "rollout_seed": 0, "steps": args.steps,
                "executor": spec, "orca_params": {k2: (float(v) if isinstance(v, (int, float)) else str(v)) for k2, v in vars(orca_p).items()}, "device": args.device,
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        np.savez_compressed(path.with_suffix(".tmp.npz"), __meta__=json.dumps(meta), **out)
        path.with_suffix(".tmp.npz").rename(path)
        print("wrote", path, flush=True)


# ============================================================================ item 1: training-dataset slices

SLICE_STEPS = 20                  # 8 s
STATIONARY_M = 0.5                # stationary: net displacement over the 8 s < 0.5 m
GC_TRAIN_LAST_STEP = 4799         # last step of any Grand Central train window (indices/scenes-seed42-temporal.parquet)
MIN_STRAIGHT = 0.9               # moving agents (not STEPS): net displacement / path length >= 0.9
SLICES = {   # dataset key -> (dataset dir, paper label, crop width m, agent range, moving net displacement m)
    "ptdpes": ("PTDPES", "PTDPES (outdoor streets)", 12.0, (6, 10), 2.0),
    "steps": ("steps", "Indoor Atrium (STEPS)", 12.0, (5, 8), 2.0),
    "grand_central": ("grand_central", "Grand Central", 14.0, (10, 14), 2.0),
    "madras": ("madras", "MADRAS (dense crowd)", 10.0, (8, 12), 1.0),
}


def train_recordings(ds_dir: str) -> list[str]:
    if ds_dir == "grand_central":   # temporal split: one recording, train = steps 0..4799
        return ["grand_central"]
    m = pd.read_csv(D.ROOT / ds_dir / "split_manifests/grouped-seed42.csv")
    return sorted(m[m.split == "train"].recording)


def dense_tracks(path: Path):
    """``(steps [T], ids [M], xy [T, M, 2] with NaN where a track is absent)``."""
    f = pd.read_parquet(path, columns=["track_id", "step", "x", "y"])
    steps = np.arange(int(f.step.min()), int(f.step.max()) + 1)
    ids = np.sort(f.track_id.unique())
    xy = np.full((len(steps), len(ids), 2), np.nan)
    xy[f.step.to_numpy() - steps[0], np.searchsorted(ids, f.track_id.to_numpy())] = f[["x", "y"]].to_numpy()
    return steps, ids, xy


def angdiff(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def streams(direction: np.ndarray, min_angle: float):
    """Largest two direction streams (agents within 30 deg of a reference agent's direction) whose reference
    directions differ by >= ``min_angle``: returns (min stream size, both streams' members)."""
    best = (0, [], [])
    for i in range(len(direction)):
        a = np.flatnonzero(angdiff(direction, direction[i]) <= np.radians(30))
        for j in range(len(direction)):
            if angdiff(direction[i], direction[j]) < min_angle:
                continue
            b = np.flatnonzero(angdiff(direction, direction[j]) <= np.radians(30))
            b = np.setdiff1d(b, a)
            key = (min(len(a), len(b)), len(a) + len(b))
            if key > (min(len(best[1]), len(best[2])), len(best[1]) + len(best[2])):
                best = (key[0], a, b)
    return best[0], best[1], best[2]


def slice_candidates(name: str, rec: str, path: Path, stride: int):
    """Scored candidate crops of one recording (see ``SLICE_RULES``)."""
    ds_dir, _, width, (lo, hi), move_m = SLICES[name]
    steps, ids, xy = dense_tracks(path)
    last = len(steps) - SLICE_STEPS
    if name == "grand_central":
        last = min(last, GC_TRAIN_LAST_STEP - SLICE_STEPS + 1 - int(steps[0]))
    out = []
    for t in range(0, last + 1, stride):
        seg = xy[t:t + SLICE_STEPS]                                   # [20, M, 2]
        present = ~np.isnan(seg[..., 0])
        full = present.all(0)
        if full.sum() < lo:
            continue
        P_ = seg[:, full]                                             # [20, F, 2]
        fid = ids[full]
        net = np.linalg.norm(P_[-1] - P_[0], axis=-1)
        jitter = np.linalg.norm(P_[2:] - 2 * P_[1:-1] + P_[:-2], axis=-1).mean(0)   # m per step^2
        straight = net / np.maximum(np.linalg.norm(np.diff(P_, axis=0), axis=-1).sum(0), 1e-9)
        any_pts = seg[:, ~full]                                       # partial tracks (in time)
        tried = set()
        for c0 in P_[SLICE_STEPS // 2]:
            centre = c0.copy()
            for _ in range(2):   # recentre on the included agents
                inside = (np.abs(P_ - centre) <= width / 2).all(-1).all(0)
                if not inside.any():
                    break
                q = P_[:, inside].reshape(-1, 2)
                centre = (q.min(0) + q.max(0)) / 2
            inside = (np.abs(P_ - centre) <= width / 2).all(-1).all(0)
            key = tuple(np.flatnonzero(inside))
            if key in tried or not (lo <= inside.sum() <= hi):
                continue
            tried.add(key)
            touch = (np.abs(P_ - centre) <= width / 2).all(-1).any(0) & ~inside
            touch_p = (np.abs(np.nan_to_num(any_pts, nan=1e9) - centre) <= width / 2).all(-1).any(0)
            n_partial = int(touch.sum() + touch_p.sum())
            idx = np.flatnonzero(inside)
            stat = net[idx] < STATIONARY_M
            moving = net[idx] >= move_m
            direction = np.arctan2(*(P_[-1, idx] - P_[0, idx])[:, ::-1].T)
            pts = P_[:, idx]
            nn = np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1) + np.eye(len(idx)) * 1e9
            cand = {"dataset": name, "recording": rec, "t": t, "start_step": int(steps[t]), "centre": centre,
                    "track_ids": fid[idx], "xy": pts, "stationary": stat, "moving": moving, "net": net[idx],
                    "jitter": float(jitter[idx].mean()), "jitter_max": float(jitter[idx].max()),
                    "n_partial": n_partial, "straightness": straight[idx], "mean_nn": float(nn.min(-1).mean()), "min_sep": float(nn.min()),
                    "width": width}
            score = rule_score(name, cand, direction)
            if score is not None:
                cand["score"] = score
                out.append(cand)
    return out


SLICE_RULES = {
    "common": "8 s = 20 consecutive 0.4 s steps of one TRAIN-split recording; square crop of the given width, "
              "recentred twice on the bounding box of the included tracks; an agent is included iff its track has all "
              "20 steps and every position inside the crop (tracks that enter/leave the crop or start/end inside the "
              "8 s are excluded and counted as n_partial_excluded). stationary = net displacement over the 8 s "
              f"< {STATIONARY_M} m. jitter = mean |p[t+1] - 2 p[t] + p[t-1]| per agent. Candidates: every 5th start "
              "step (Grand Central: every 10th), crop centres at every full track's position at step 10; ranked by the "
              "dataset rule below, ties by lower jitter / fewer partial tracks; best candidate per dataset. Except for "
              f"STEPS (curving passers-by), every moving agent must have straightness (net / path length) >= {MIN_STRAIGHT} "
              "(rejects tracker zigzag).",
    "ptdpes": "6-10 agents, >= 5 moving (net >= 2 m), <= 1 stationary, two direction streams (agents within 30 deg "
              "of a reference direction) whose directions differ by >= 60 deg (crossing) or >= 135 deg (opposing), "
              "each >= 2 agents, minimum separation >= 0.3 m; score = 2 x smaller stream + opposing bonus - "
              "partial tracks - 20 x mean jitter.",
    "steps": "3-4 stationary agents within 2.5 m of their centroid (standing cluster) plus 2-4 moving passers-by "
             "(net >= 2 m) that pass within 3.5 m of the cluster centroid and curve (max deviation from their chord "
             ">= 0.2 m); no other agents in the crop; score = passers-by + mean curvature - partial tracks - "
             "20 x mean jitter.",
    "grand_central": "10-14 agents, >= 8 moving (net >= 2 m), two direction streams differing >= 60 deg, each >= 3 "
                     "agents (intersecting flows); minimum separation >= 0.3 m; score = smaller stream + stream "
                     "coverage - 0.5 x partial tracks - 20 x mean jitter.",
    "madras": "8-12 agents, >= 70% moving (net >= 1 m), dense (mean nearest-neighbour distance <= 1.2 m), one "
              "dominant direction stream (>= 60% of moving agents within 30 deg); minimum separation >= 0.25 m; "
              "score = agents in the main stream - 2 x mean NN distance - 0.5 x partial tracks - 20 x mean jitter.",
}


def chord_dev(xy):
    """Max distance of a path [T, 2] from its start-end chord."""
    a, b = xy[0], xy[-1]
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    r = xy - a
    return float(np.abs(r[:, 0] * u[1] - r[:, 1] * u[0]).max())


def rule_score(name, c, direction):
    stat, moving, n = c["stationary"], c["moving"], len(c["stationary"])
    jit = 20 * c["jitter"]
    if name != "steps" and moving.any() and c["straightness"][moving].min() < MIN_STRAIGHT:
        return None   # tracker back-and-forth / zigzag on a moving track
    if name == "ptdpes":
        if moving.sum() < 5 or stat.sum() > 1 or c["min_sep"] < 0.3:
            return None
        d = direction[moving]
        k, a, b = streams(d, np.radians(60))
        if k < 2:
            return None
        opposing = angdiff(np.angle(np.exp(1j * d[a]).mean()), np.angle(np.exp(1j * d[b]).mean())) >= np.radians(135)
        return 2 * k + 1.5 * opposing - c["n_partial"] - jit
    if name == "steps":
        if not (3 <= stat.sum() <= 4):
            return None
        sxy = c["xy"][:, stat].reshape(-1, 2)
        cen = sxy.mean(0)
        if np.linalg.norm(sxy - cen, axis=-1).max() > 2.5:
            return None
        passers = np.flatnonzero(moving)
        if not (2 <= len(passers) <= 4) or stat.sum() + len(passers) != n:
            return None
        close = [np.linalg.norm(c["xy"][:, i] - cen, axis=-1).min() for i in passers]
        curve = [chord_dev(c["xy"][:, i]) for i in passers]
        if max(close) > 3.5 or min(curve) < 0.2:
            return None
        c["cluster_centroid"] = cen
        return len(passers) + float(np.mean(curve)) - c["n_partial"] - jit
    if name == "grand_central":
        if moving.sum() < 8 or c["min_sep"] < 0.3:
            return None
        k, a, b = streams(direction[moving], np.radians(60))
        if k < 3:
            return None
        return k + (len(a) + len(b)) / moving.sum() - 0.5 * c["n_partial"] - jit
    if name == "madras":
        if moving.mean() < 0.7 or c["mean_nn"] > 1.2 or c["min_sep"] < 0.25:
            return None
        d = direction[moving]
        main = max(int((angdiff(d, x) <= np.radians(30)).sum()) for x in d)
        if main < 0.6 * moving.sum():
            return None
        return main - 2 * c["mean_nn"] - 0.5 * c["n_partial"] - jit
    raise KeyError(name)


def item_slices(log):
    out, rules = {}, {"common": SLICE_RULES["common"]}
    for name, (ds_dir, label, width, rng_, move_m) in SLICES.items():
        recs = train_recordings(ds_dir)
        stride = 10 if name == "grand_central" else 5
        cands = []
        for rec in recs:
            path = D.ROOT / ds_dir / "converted" / f"{rec}.traj.parquet"
            cands += slice_candidates(name, rec, path, stride)
        log(f"[slices] {name}: {len(recs)} train recordings, {len(cands)} candidates")
        if not cands:
            out[name] = {"error": "no candidate satisfies the rule"}
            continue
        cands.sort(key=lambda c: (-c["score"], c["jitter"], c["n_partial"], c["recording"], c["t"]))
        out[name] = slice_json(cands[0], ds_dir, label, len(cands))
        out[name]["runner_ups"] = [{"recording": c["recording"], "start_step": c["start_step"], "score": round(c["score"], 3)}
                                   for c in cands[1:4]]
        rules[name] = SLICE_RULES[name]
    out["selection_rule"] = rules
    return out


def r3(a):
    """Coordinates rounded to 3 decimals; NaN (missing observation) -> null."""
    a = np.round(np.asarray(a, float), 3)
    return np.where(np.isnan(a), None, a).tolist() if np.isnan(a).any() else a.tolist()


def slice_json(c, ds_dir, label, n_cands):
    cx, cy = c["centre"]
    h = c["width"] / 2
    split = "temporal train (steps 0-4799)" if ds_dir == "grand_central" else "train (split_manifests/grouped-seed42.csv)"
    agents = [{"id": int(i), "stationary": bool(s), "xy": r3(c["xy"][:, k]), "net_displacement_m": round(float(c["net"][k]), 3)}
              for k, (i, s) in enumerate(zip(c["track_ids"], c["stationary"]))]
    out = {"scene_id": f"{c['dataset']}-{c['recording']}-{c['start_step']}", "bbox": r3([cx - h, cx + h, cy - h, cy + h]),
           "agents": agents, "label": label, "dataset": c["dataset"], "recording": c["recording"], "split": split,
           "start_step": c["start_step"], "end_step": c["start_step"] + SLICE_STEPS - 1,
           "t_sec": round(c["start_step"] * D.DT, 3), "steps": SLICE_STEPS, "dt": D.DT,
           "source_file": rel(D.ROOT / ds_dir / "converted" / f"{c['recording']}.traj.parquet"),
           "split_source": rel(D.ROOT / ds_dir / ("indices/scenes-seed42-temporal.parquet" if ds_dir == "grand_central"
                                                  else "split_manifests/grouped-seed42.csv")),
           "stationary_rule": f"net displacement over the 8 s < {STATIONARY_M} m",
           "n_partial_excluded": c["n_partial"], "mean_jitter_m": round(c["jitter"], 4),
           "mean_nn_dist_m": round(c["mean_nn"], 3), "min_separation_m": round(c["min_sep"], 3),
           "score": round(c["score"], 3), "candidates": n_cands}
    if "cluster_centroid" in c:
        out["cluster_centroid"] = r3(c["cluster_centroid"])
    return out


# ============================================================================ ETH/UCY helpers

STREAM_CKPT = P.RUNS / P.VARIANT["stream_goal"].format(k=1) / "checkpoints/best.pt"    # STREAM-goal † model seed 1


def ethucy_windows():
    return {w.scene_id: w for w in P.window_set("ethucy")}


def win_trace(w):
    return {"scene_id": w.scene_id, "dataset": w.dataset, "recording": w.recording, "window_start_step": int(w.start),
            "t0_step": int(w.t0), "t0_sec": round(w.t0 * D.DT, 3),
            "source_file": rel(D.ROOT / D.SOURCE.get(w.recording, "ucy") / "converted" / f"{w.recording}.traj.parquet"),
            "window_rule": "simplenavsim.realism.data.benchmark_windows(stride=10) (paper_bench.window_set('ethucy')): "
                           "window start every 10 steps, 8 observed steps, cohort = tracks present at t0"}


def load_traj(name):
    with np.load(TRAJ / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def pairwise_min(xy):
    """Min distance over pairs and steps of [N, T, 2] (NaN-safe) and the (i, j, t) argmin."""
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    n = len(xy)
    d[np.arange(n), np.arange(n)] = np.inf
    d = np.where(np.isnan(d), np.inf, d)
    i, j, t = np.unravel_index(np.argmin(d), d.shape)
    return float(d[i, j, t]), (int(i), int(j), int(t))


# ============================================================================ item 2: relative-pose scene graph


def model_heading(obs, valid):
    """The model's heading of every node at the last observed step (``stars_ma_graph.build_graph``: positions
    filled over missing steps, direction of the last non-zero displacement, backfilled)."""
    from baselines.stars_ma_graph import fill_observed, headings_from_motion
    xy = torch.as_tensor(obs, dtype=torch.float64).transpose(0, 1)          # [T, N, 2]
    v = torch.as_tensor(valid).T
    filled = fill_observed(torch.nan_to_num(xy), v)
    return headings_from_motion(filled, backfill=True)[-1].numpy(), filled


def model_edges(w, nodes):
    """Edge set of the model's graph at t0 (24-NN within 10 m, ``neighbourhood_edges`` on the window's nodes)."""
    from baselines.stars_ma_graph import build_graph
    payload = torch.load(STREAM_CKPT, map_location="cpu", weights_only=False)["graph"]
    xy = torch.as_tensor(w.obs[nodes], dtype=torch.float64).transpose(0, 1)
    v = torch.as_tensor(w.obs_valid[nodes]).T
    g = build_graph(xy, v, dt=D.DT, knn=payload["knn"], radius=payload["radius"])
    return g["edge_index"].numpy(), payload


SNAPSHOT_RULE = ("ETH/UCY benchmark windows of zara2 (preferred) then univ; nodes = cohort tracks visible at t0 with "
                 ">= 2 observed points (the model's node rule). Focal: full 8-step history, speed >= 0.8 m/s both over "
                 "the last observed step and averaged over the history, recorded position 12 steps (4.8 s) after t0 "
                 "available. neighbors_in = every other node within 10 m of the focal at t0 (4-6 of them, all with a "
                 "full history); neighbors_out = cohort tracks 10.5-13 m away (1-2); no track between 10 and 10.5 m. "
                 "Ranked by scene preference, |n_in - 5|, number of neighbours moving > 0.3 m/s (desc), focal path "
                 "straightness (desc), then scene id / track id.")


def item_snapshot(wins, log):
    cands = []
    for w in wins.values():
        if w.dataset not in ("zara2", "univ"):
            continue
        full = w.obs_valid.all(1)
        node = w.obs_valid[:, -1] & (w.obs_valid.sum(1) >= 2)
        last = w.obs[:, -1]
        sp_last = np.linalg.norm(w.obs[:, -1] - w.obs[:, -2], axis=-1) / D.DT
        sp_mean = np.linalg.norm(np.diff(w.obs, axis=1), axis=-1).mean(1) / D.DT
        for f in np.flatnonzero(full & node):
            if sp_last[f] < 0.8 or np.nanmean(sp_mean[f]) < 0.8 or w.steps < 12 or not w.future_valid[f, :12].all():
                continue
            dist = np.linalg.norm(last - last[f], axis=-1)
            others = np.arange(len(dist)) != f
            inn = np.flatnonzero(others & node & (dist <= 10.0))
            out = np.flatnonzero(others & (dist >= 10.5) & (dist <= 13.0))
            gap = np.flatnonzero(others & (dist > 10.0) & (dist < 10.5))
            if not (4 <= len(inn) <= 6) or not (1 <= len(out) <= 2) or len(gap) or not full[inn].all():
                continue
            moving = int((sp_last[inn] > 0.3).sum())
            path = w.obs[f]
            straight = np.linalg.norm(path[-1] - path[0]) / np.linalg.norm(np.diff(path, axis=0), axis=-1).sum()
            cands.append(((0 if w.dataset == "zara2" else 1, abs(len(inn) - 5), -moving, -straight, w.scene_id, int(w.agent_ids[f])),
                          w, f, inn, out, dist))
    cands.sort(key=lambda c: c[0])
    log(f"[snapshot] {len(cands)} candidates")
    _, w, f, inn, out, dist = cands[0]
    nodes = np.flatnonzero(w.obs_valid[:, -1] & (w.obs_valid.sum(1) >= 2))
    theta, _ = model_heading(w.obs[nodes], w.obs_valid[nodes])
    th = {int(n): float(t) for n, t in zip(nodes, theta)}
    edges, payload = model_edges(w, nodes)
    ids = w.agent_ids[nodes]
    fi = int(np.flatnonzero(nodes == f)[0])
    incoming = sorted(int(ids[s_]) for s_, d_ in edges.T if d_ == fi)
    outgoing = sorted(int(ids[d_]) for s_, d_ in edges.T if s_ == fi)
    nb = lambda i: {"id": int(w.agent_ids[i]), "xy_hist": r3(w.obs[i]), "pos": r3(w.obs[i, -1]),
                    "dist_m": round(float(dist[i]), 3), "theta": round(th[int(i)], 4) if int(i) in th else None}
    res = {**win_trace(w), "scene_id": w.scene_id, "t_sec": round(w.t0 * D.DT, 3),
           "focal": {"id": int(w.agent_ids[f]), "xy_hist": r3(w.obs[f]), "pos": r3(w.obs[f, -1]),
                     "theta": round(th[int(f)], 4), "goal": r3(w.future[f, 11]), "goal_track_end": r3(w.goal[f]),
                     "speed_last_mps": round(float(np.linalg.norm(w.obs[f, -1] - w.obs[f, -2]) / D.DT), 3),
                     "speed_mean_mps": round(float(np.linalg.norm(np.diff(w.obs[f], axis=0), axis=-1).mean() / D.DT), 3),
                     "track_end_step": int(w.end_step[f])},
           "neighbors_in": [nb(i) for i in inn], "neighbors_out": [nb(i) for i in out],
           "graph_edges_focal": {"incoming_source_ids": incoming, "outgoing_destination_ids": outgoing,
                                 "rule": f"stars_ma_graph.neighbourhood_edges at the last observed step: each destination keeps "
                                         f"its knn={payload['knn']} nearest sources within radius={payload['radius']} m "
                                         f"(checkpoint {rel(STREAM_CKPT)}); edges are (source -> destination); the graph "
                                         f"has {len(nodes)} nodes and {edges.shape[1]} edges",
                                 "all_edges_ids": [[int(ids[a]), int(ids[b])] for a, b in edges.T]},
           "conventions": {"xy_hist": "8 observed positions (3.2 s), oldest first, last = pos (t0)",
                           "theta": "radians, the model's heading: direction of the last non-zero displacement of the "
                                    "(gap-filled) observed track (stars_ma_graph.headings_from_motion(backfill=True))",
                           "goal": "recorded position 12 steps (4.8 s) after t0",
                           "goal_track_end": "the track's last recorded position = the oracle goal STREAM-goal † / SFM † / "
                                             "ORCA † receive in the simulator",
                           "dist_m": "Euclidean distance to the focal at t0"},
           "selection_rule": SNAPSHOT_RULE, "candidates": len(cands),
           "runner_ups": [{"scene_id": c[1].scene_id, "focal_id": int(c[1].agent_ids[c[2]])} for c in cands[1:4]]}
    return res


# ============================================================================ item 4: 4-way contrast


CONTRAST_SCENE = "zara2-crowds_zara02-641"
CONTRAST_MODELS = {"replay": "ground_truth_r0", "orca": "orca_r0", "socialvae_iter": "socialvae_r0", "stream": "stream_goal_s1_r0"}
CONTRAST_RULE = ("Shown set = Window.scored(20) (full 3.2 s history, recorded track continuous through 8 s and continuing "
                 "after). Windows with 4-6 shown agents are scored on the shown agents over the first 20 steps (8 s): "
                 "socialvae_violation = max(0, 0.2 m - SocialVAE min pairwise distance); orca_group_split = max over "
                 "observed walking-group pairs (within 1 m at t0, velocity difference < 0.3 m/s, the sim.Stars group rule) "
                 "of (ORCA max separation - replay max separation) in m. Eligible (rule B, used) if STREAM † (s1, r0) has no "
                 "pair < 0.2 m and its ADE@8 s over the shown agents is lower than both ORCA †'s and SocialVAE's in the same "
                 "window. Rule A (the brief's example, reported): no STREAM pair < 0.2 m and STREAM ADE@8 s <= the median "
                 "STREAM ADE@8 s over all windows with 4-6 shown agents. Score = socialvae_violation / 0.2 + "
                 "orca_group_split. The paper-figure scene zara2-crowds_zara02-641 is used if it is eligible under rule B; "
                 "its rank under both rules is reported.")


def contrast_checks(w, trajs):
    sh = np.flatnonzero(w.scored(H8))
    if not (4 <= len(sh) <= 6):
        return None
    t = {m: trajs[m][w.scene_id][sh, :H8] for m in CONTRAST_MODELS}
    gt = t["replay"]
    obs = w.obs[sh]
    vel = (obs[:, -1] - obs[:, -2]) / D.DT
    group = [(a, b) for a in range(len(sh)) for b in range(a + 1, len(sh))
             if np.linalg.norm(obs[a, -1] - obs[b, -1]) < 1.0 and np.linalg.norm(vel[a] - vel[b]) < 0.3]
    sep = lambda x, a, b: float(np.linalg.norm(x[a] - x[b], axis=-1).max())
    split = max([sep(t["orca"], a, b) - sep(gt, a, b) for a, b in group], default=0.0)
    out = {"shown": int(len(sh)), "groups": [[int(w.agent_ids[sh[a]]), int(w.agent_ids[sh[b]])] for a, b in group],
           "orca_group_split_m": split}
    for m in CONTRAST_MODELS:
        md, (i, j, k) = pairwise_min(t[m])
        out[f"{m}_min_dist_m"] = md
        out[f"{m}_min_dist_pair"] = [int(w.agent_ids[sh[i]]), int(w.agent_ids[sh[j]]), int(k + 1)]
        if m != "replay":
            e = np.linalg.norm(t[m] - gt, axis=-1)
            out[f"{m}_ade8_m"], out[f"{m}_fde8_m"] = float(e.mean()), float(e[:, -1].mean())
    sv = t["socialvae_iter"]
    out["socialvae_path_len_m"] = float(np.linalg.norm(np.diff(sv, axis=1), axis=-1).sum(1).mean())
    out["replay_path_len_m"] = float(np.linalg.norm(np.diff(gt, axis=1), axis=-1).sum(1).mean())
    out["socialvae_stalled_agents"] = int((np.linalg.norm(sv[:, -1] - sv[:, 0], axis=-1) < 0.5).sum())
    return out


def item_contrast(wins, log):
    trajs = {m: load_traj(f) for m, f in CONTRAST_MODELS.items()}
    rows = {}
    for sid, w in wins.items():
        c = contrast_checks(w, trajs)
        if c is not None:
            rows[sid] = c
    med = float(np.median([c["stream_ade8_m"] for c in rows.values()]))
    for c in rows.values():
        ok = c["stream_min_dist_m"] >= 0.2
        c["eligible_rule_a"] = bool(ok and c["stream_ade8_m"] <= med)
        c["eligible"] = bool(ok and c["stream_ade8_m"] < min(c["orca_ade8_m"], c["socialvae_iter_ade8_m"]))
        c["score"] = max(0.0, 0.2 - c["socialvae_iter_min_dist_m"]) / 0.2 + max(0.0, c["orca_group_split_m"])
    order = lambda key: sorted((sid for sid in rows if rows[sid][key]), key=lambda s_: (-rows[s_]["score"], s_))
    ranked, ranked_a = order("eligible"), order("eligible_rule_a")
    chosen = CONTRAST_SCENE if CONTRAST_SCENE in rows and rows[CONTRAST_SCENE]["eligible"] else ranked[0]
    log(f"[contrast] {len(rows)} windows with 4-6 shown agents, {len(ranked)} eligible (rule B), {len(ranked_a)} (rule A); "
        f"chosen {chosen} (rank B {ranked.index(chosen) + 1 if chosen in ranked else None}); top B {ranked[:3]}, top A {ranked_a[:3]}")
    w = wins[chosen]
    sh = np.flatnonzero(w.scored(H8))
    models = {}
    for m, f in CONTRAST_MODELS.items():
        fut = trajs[m][chosen][sh, :H8]
        models[m] = [{"id": int(w.agent_ids[i]), "xy": r3(np.concatenate([w.obs[i], fut[k]], 0))} for k, i in enumerate(sh)]
    allxy = np.concatenate([np.concatenate([w.obs[sh], trajs[m][chosen][sh, :H8]], 1).reshape(-1, 2) for m in CONTRAST_MODELS])
    lo, hi = np.nanmin(allxy, 0) - 1.0, np.nanmax(allxy, 0) + 1.0
    checks = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[chosen].items()}
    return {**win_trace(w), "scene_id": chosen, "is_probe": False, "bbox": r3([lo[0], hi[0], lo[1], hi[1]]), "intruder_xy": None,
            "models": models, "history_steps": D.OBS, "future_steps": H8,
            "xy_convention": "each xy = 8 observed positions (3.2 s, identical for all models; index 7 = t0) followed by "
                             "20 simulated / recorded positions (8 s)",
            "context_agents_not_shown": [int(i) for i in w.agent_ids if i not in set(w.agent_ids[sh])],
            "source_files": {m: rel(TRAJ / f"{f}.npz") for m, f in CONTRAST_MODELS.items()},
            "model_labels": {"replay": "Real (replay)", "orca": "ORCA † (oracle goal = track end)",
                             "socialvae_iter": "SocialVAE rolled out (predict 12, execute 4), rollout seed 0",
                             "stream": "STREAM † (goal, model seed 1, rollout seed 0, soft ORCA filter)"},
            "checks": checks, "stream_ade8_median_over_candidates_m": round(med, 3),
            "rank_rule_b": ranked.index(chosen) + 1 if chosen in ranked else None, "eligible_windows_rule_b": len(ranked),
            "rank_rule_a": ranked_a.index(chosen) + 1 if chosen in ranked_a else None, "eligible_windows_rule_a": len(ranked_a),
            "top_rule_b": [{"scene_id": s_, "score": round(rows[s_]["score"], 3)} for s_ in ranked[:5]],
            "top_rule_a": [{"scene_id": s_, "score": round(rows[s_]["score"], 3)} for s_ in ranked_a[:5]],
            "selection_rule": CONTRAST_RULE}


# ============================================================================ item 5: 4.8 s unroll


UNROLL_RULE = ("ETH/UCY agents scored at 4.8 s (Window.scored(12)) in STREAM † (model seed 1, rollout seed 0, "
               "stream_goal_s1_r0.npz, first 12 closed-loop steps); per-agent ADE over the 12 steps. 'Moderately "
               "curved': recorded 4.8 s future with path length >= 3 m and max deviation from its start-end chord "
               "between 0.3 and 0.8 m. Choose the agent whose ADE is closest to UNROLL_TARGET = 0.419 m, the Table 3 STREAM † "
               "ADE@4.8 s (pooled over 3 model x 5 rollout seeds; it is a mean over agents, not a median); ties: scene id, "
               "track id. The agent closest to the per-agent median ADE of this rollout is given as 'alternative_median'.")
UNROLL_TARGET = 0.419


def item_unroll(wins, log):
    pred = load_traj("stream_goal_s1_r0")
    rows = []
    for sid, w in sorted(wins.items()):
        sc = np.flatnonzero(w.scored(12))
        for i in sc:
            gt, pr = w.future[i, :12], pred[sid][i, :12]
            e = np.linalg.norm(pr - gt, axis=-1)
            rows.append((sid, i, float(e.mean()), float(e[-1]), float(np.linalg.norm(np.diff(np.vstack([w.obs[i, -1:], gt]), axis=0), axis=-1).sum()),
                         chord_dev(np.vstack([w.obs[i, -1:], gt]))))
    ade = np.array([r[2] for r in rows])
    med = float(np.median(ade))
    ok = [r for r in rows if r[4] >= 3.0 and 0.3 <= r[5] <= 0.8]
    pick = lambda target: sorted(ok, key=lambda r: (abs(r[2] - target), r[0], int(wins[r[0]].agent_ids[r[1]])))[0]
    sid, i, a, fde, plen, cdev = pick(UNROLL_TARGET)
    alt = pick(med)
    w = wins[sid]
    log(f"[unroll] {len(rows)} scored agents, median ADE@4.8 s {med:.3f} (mean {ade.mean():.3f}); {len(ok)} curved; "
        f"chosen {sid} id {w.agent_ids[i]} ADE {a:.3f} FDE {fde:.3f}")
    return {**win_trace(w), "scene_id": sid, "id": int(w.agent_ids[i]), "t_sec": round(w.t0 * D.DT, 3),
            "hist_xy": r3(w.obs[i]), "start_xy": r3(w.obs[i, -1]), "gt_xy": r3(w.future[i, :12]), "pred_xy": r3(pred[sid][i, :12]),
            "ade_m": round(a, 3), "fde_m": round(fde, 3), "gt_path_len_m": round(plen, 3), "gt_chord_dev_m": round(cdev, 3),
            "median_agent_ade_m": round(med, 3), "mean_agent_ade_m": round(float(ade.mean()), 3), "scored_agents": len(rows),
            "target_ade_m": UNROLL_TARGET, "curved_candidates": len(ok),
            "alternative_median": {"scene_id": alt[0], "id": int(wins[alt[0]].agent_ids[alt[1]]), "ade_m": round(alt[2], 3),
                                   "fde_m": round(alt[3], 3), "hist_xy": r3(wins[alt[0]].obs[alt[1]]),
                                   "gt_xy": r3(wins[alt[0]].future[alt[1], :12]), "pred_xy": r3(pred[alt[0]][alt[1], :12])},
            "conventions": "hist_xy = 8 observed positions (last = start_xy, t0); gt_xy / pred_xy = the 12 positions at "
                           "t0 + 0.4 s ... t0 + 4.8 s (recorded / STREAM † closed loop: re-forecast every 0.4 s, first step "
                           "executed through the soft ORCA filter, all cohort agents simulated jointly)",
            "source_files": [rel(TRAJ / "stream_goal_s1_r0.npz"), win_trace(w)["source_file"]],
            "selection_rule": UNROLL_RULE}


# ============================================================================ capture readers (items 3 and 6)


def load_capture(method):
    """The full 50-step capture if present, else the 8 s (20-step) one; None if neither exists."""
    path = capture_path(method, D.MAX_STEPS)
    if not path.exists():
        path = capture_path(method, H8)
    if not path.exists():
        return None, None, None
    f = np.load(path)
    meta = json.loads(str(f["__meta__"]))
    out = {}
    for k in f.files:
        if k == "__meta__":
            continue
        sid, key = k.split("|")
        out.setdefault(sid, {})[key] = f[k]
    return out, meta, path


def reproduction(cap, saved, wins):
    """Max |re-run - saved| over the saved steps of every window, and per window."""
    per = {}
    for sid, w in wins.items():
        n = min(w.steps, cap[sid]["traj"].shape[1])
        per[sid] = float(np.nanmax(np.abs(cap[sid]["traj"][:, :n] - saved[sid][:, :n])))
    return max(per.values()), per


FILTER_RULE = ("STREAM † (model seed 1, rollout seed 0) re-run on all 549 ETH/UCY windows with the soft ORCA filter "
               "instrumented (capture stage). At each 0.4 s step the filter decides ONCE which agents it corrects: agent "
               "i is corrected iff some other agent's proposed next position lies within the gap (0.4 m) of i's proposed "
               "next position (strictly: min_j |prop_i - prop_j| < 0.4 m); all others execute STREAM's proposed step "
               "unchanged. Corrected agents are moved by 4 ORCA substeps of 0.1 s (radius 0.15 m, calibrated ORCA "
               "time horizon / neighbour distance) toward the proposed velocity. Pair (A, B) chosen among steps 0-19 "
               "(first 8 s): A and B corrected, each other's nearest proposed neighbour, no third agent within 0.4 m of "
               "either proposed position (an isolated pair), |prop_A - prop_B| < 0.35 m (falls back to < 0.4 m), both "
               "moving >= 0.5 m/s, approaching (current distance >= proposed distance + 0.03 m), ORCA separation "
               "|orca_A - orca_B| >= 0.3 m (= 2 x radius) and > the proposed distance, each correction 0.02-0.25 m; "
               "unchanged agents C, D: not corrected (|executed - proposed| <= 1 mm), moving >= 0.3 m/s, current "
               "position within 4 m of the pair midpoint (the 2 nearest); the window's re-run must reproduce the saved "
               "rollout to <= 0.01 m up to the step after the trigger. Ranked by the smaller of the two corrections "
               "(desc: most visible), then step, scene id.")


def item_filter(wins, log):
    cap, meta, path = load_capture("stream_goal_s1")
    if cap is None:
        return {"status": "PENDING: run the capture stage for stream_goal_s1"}
    saved = load_traj("stream_goal_s1_r0")
    dev_all, dev = reproduction(cap, saved, wins)
    log(f"[filter] re-run vs saved stream_goal_s1_r0: max deviation {dev_all:.3g} m over all windows/steps")
    cands = []
    for thr in (0.35, 0.4):
        for sid in sorted(cap):
            c, w = cap[sid], wins[sid]
            for k in range(min(H8, w.steps)):
                free = c["free"][:, k].astype(bool)
                if free.all():
                    continue
                cur, prop, ex = c["cur"][:, k], c["prop"][:, k], c["exec"][:, k]
                dp = np.linalg.norm(prop[:, None] - prop[None], axis=-1)
                np.fill_diagonal(dp, np.inf)
                speed = np.linalg.norm(prop - cur, axis=-1) / D.DT
                corr = np.linalg.norm(ex - prop, axis=-1)
                for a in np.flatnonzero(~free):
                    b = int(np.argmin(dp[a]))
                    if b <= a or int(np.argmin(dp[b])) != a or free[b] or dp[a, b] >= thr:
                        continue
                    others = np.setdiff1d(np.arange(len(free)), [a, b])
                    if (dp[a, others] < 0.4).any() or (dp[b, others] < 0.4).any():
                        continue
                    dcur, dex = np.linalg.norm(cur[a] - cur[b]), np.linalg.norm(ex[a] - ex[b])
                    if min(speed[a], speed[b]) < 0.5 or dcur < dp[a, b] + 0.03 or dex < 0.3 or dex <= dp[a, b]:
                        continue
                    if not (0.02 <= corr[a] <= 0.25 and 0.02 <= corr[b] <= 0.25):
                        continue
                    mid = (cur[a] + cur[b]) / 2
                    un = [j for j in others if free[j] and corr[j] <= MOVED and speed[j] >= 0.3 and np.linalg.norm(cur[j] - mid) <= 4.0]
                    if not un:
                        continue
                    un = sorted(un, key=lambda j: np.linalg.norm(cur[j] - mid))[:2]
                    rdev = float(np.nanmax(np.abs(c["traj"][:, :k + 1] - saved[sid][:, :k + 1])))
                    if rdev > 0.01:
                        continue
                    cands.append((-min(corr[a], corr[b]), k, sid, a, b, un, rdev))
        if cands:
            break
    cands.sort(key=lambda x: x[:3])
    log(f"[filter] {len(cands)} candidate pairs (threshold {thr} m)")
    score, k, sid, a, b, un, rdev = cands[0]
    c, w = cap[sid], wins[sid]
    path_of = lambda i: np.concatenate([w.obs[i], c["traj"][i]], 0)      # index OBS - 1 + k = position at step k
    ent = lambda i: {"id": int(w.agent_ids[i]), "pos": r3(c["cur"][i, k]), "proposed_next": r3(c["prop"][i, k]),
                     "orca_next": r3(c["exec"][i, k]),
                     "orca_substeps": r3(c["subs"][i, k]), "correction_m": round(float(np.linalg.norm(c["exec"][i, k] - c["prop"][i, k])), 4),
                     "xy_prev": r3(path_of(i)[max(0, D.OBS - 1 + k - 4):D.OBS - 1 + k + 1]),
                     "xy_next_executed": r3(path_of(i)[D.OBS + k:D.OBS + k + 3])}
    dprop = float(np.linalg.norm(c["prop"][a, k] - c["prop"][b, k]))
    dorca = float(np.linalg.norm(c["exec"][a, k] - c["exec"][b, k]))
    free = c["free"][:, k].astype(bool)
    return {**win_trace(w), "scene_id": sid, "t_sec": round((w.t0 + k) * D.DT, 3), "sim_step": int(k),
            "triggered_pair": [ent(a), ent(b)], "unchanged_agents": [ent(j) for j in un],
            "min_dist_proposed_m": round(dprop, 4), "min_dist_orca_m": round(dorca, 4),
            "min_dist_current_m": round(float(np.linalg.norm(c["cur"][a, k] - c["cur"][b, k])), 4),
            "corrected_agents_in_frame": int((~free).sum()), "agents_in_frame": int(len(free)),
            "conventions": {"t_sec": "recording time of 'pos' = (t0 + sim_step) x 0.4 s; proposed_next / orca_next are "
                                     "0.4 s later", "pos": "executed position at sim_step (start of the 0.4 s step)",
                            "proposed_next": "pos + STREAM's proposed displacement (first step of its 4.8 s re-forecast)",
                            "orca_next": "position actually executed after the filter's 4 ORCA substeps of 0.1 s "
                                         "(= proposed_next for unchanged agents)",
                            "orca_substeps": "the 4 substep positions (0.1, 0.2, 0.3, 0.4 s)",
                            "xy_prev": "up to 5 positions before and including pos (observed history / executed)",
                            "trigger": "corrected iff min distance between proposed next positions < gap 0.4 m (the "
                                       "brief's '< 0.4 m'); body radius in ORCA 0.15 m"},
            "filter": meta["executor"], "orca_params": meta["orca_params"], "capture_device": meta["device"],
            "capture_steps": meta["steps"],
            "reproduction": {"saved_rollout": rel(TRAJ / "stream_goal_s1_r0.npz"), "capture_file": rel(path),
                             "max_abs_dev_this_window_up_to_trigger_m": rdev,
                             "max_abs_dev_this_window_all_steps_m": dev[sid],
                             "max_abs_dev_all_549_windows_m": dev_all,
                             "note": "the capture re-runs the same batch of 32 windows (paper_bench.simulate batching, "
                                     "same seed and noise draws) on the device in capture_device; the saved rollouts were "
                                     "made on GPU, so float differences (CPU vs GPU) grow over the closed-loop steps"},
            "candidates": len(cands), "selection_rule": FILTER_RULE}


def item_filter_share(wins, log):
    """Share of agent-steps whose executed step differs from STREAM's proposal by > 1 mm (paper_diag definition)."""
    rows = []
    csv = pd.read_csv(RUN / "diagnostics/filter_diagnostics.csv")
    for method in CAPTURE_METHODS:
        cap, meta, path = load_capture(method)
        variant, k = re.fullmatch(r"(stream_[a-z]+)_s(\d)", method).groups()
        r = {"variant": variant, "model_seed": int(k)}
        if variant == "stream_goal":
            ref = csv[(csv.set == "ethucy") & (csv.model_seed == int(k)) & (csv["filter"] == "soft")]
            r["filter_diagnostics_csv_share_full"] = float(ref.corrected_share.iloc[0])
        if cap is None:
            r["status"] = "PENDING: no capture"
            rows.append(r)
            log(f"[share] {method}: PENDING (no capture)")
            continue
        steps = int(meta["steps"])
        dmax, _ = reproduction(cap, load_traj(f"{method}_r0"), wins)
        r.update({"capture_file": rel(path), "capture_steps": steps, "capture_device": meta["device"],
                  "reproduction_max_abs_dev_m": dmax})
        for label, h in (("8s", H8), ("full_50", D.MAX_STEPS)):
            if h > steps:
                r[f"share_{label}"] = None
                continue
            d = np.concatenate([np.linalg.norm(cap[s]["exec"][:, :h] - cap[s]["plan0"][:, :h], axis=-1).ravel() for s in sorted(cap)])
            dw = np.concatenate([np.linalg.norm(cap[s]["exec"][:, :min(h, wins[s].steps)] - cap[s]["plan0"][:, :min(h, wins[s].steps)],
                                                axis=-1).ravel() for s in sorted(cap)])
            c = d[d > MOVED]
            r[f"share_{label}"] = float((d > MOVED).mean())
            r[f"agent_steps_{label}"] = int(d.size)
            r[f"mean_correction_m_{label}"] = float(c.mean()) if c.size else 0.0
            r[f"share_{label}_recorded_steps_only"] = float((dw > MOVED).mean())
            r[f"corrected_set_share_{label}"] = float(np.concatenate([1 - cap[s]["free"][:, :h].ravel() for s in sorted(cap)]).mean())
        rows.append(r)
        pct = lambda x: "pending" if x is None else f"{100 * x:.2f}%"
        log(f"[share] {method}: 8 s {pct(r['share_8s'])}  full {pct(r['share_full_50'])}  (capture {steps} steps on "
            f"{meta['device']}, reproduction {dmax:.3g} m)")
    summary = {}
    for v in ("stream_goal", "stream_nogoal"):
        rs = [r for r in rows if r["variant"] == v]
        for lab in ("8s", "full_50"):
            vals = [r.get(f"share_{lab}") for r in rs]
            summary.setdefault(v, {})[f"{lab}_pct_per_seed"] = [None if x is None else round(100 * x, 3) for x in vals]
            summary[v][f"{lab}_pct_mean"] = None if None in vals else round(float(np.mean(vals)) * 100, 3)
        if v == "stream_goal":
            summary[v]["full_50_pct_per_seed_from_filter_diagnostics_csv"] = [round(100 * r["filter_diagnostics_csv_share_full"], 3) for r in rs]
            summary[v]["full_50_pct_mean_from_filter_diagnostics_csv"] = round(float(np.mean([100 * r["filter_diagnostics_csv_share_full"] for r in rs])), 3)
    return {"definition": "share of agent-steps (all cohort agents of the 549 ETH/UCY windows, rollout seed 0) whose "
                          "executed 0.4 s step differs from STREAM's proposed step (first forecast step) by > 1 mm "
                          "(paper_diag.py MOVED); '8s' = closed-loop steps 1-20, 'full_50' = all 50 simulated steps (20 s; "
                          "the horizon of diagnostics/filter_diagnostics.csv, which simulates 50 steps for every window "
                          "even where the recording ends earlier). *_recorded_steps_only restricts to steps <= the "
                          "window's recorded length. corrected_set_share = share of agent-steps the filter selected for "
                          "ORCA (proposed positions within 0.4 m), whether or not ORCA then changed the step.",
            "summary_pct": summary, "rows": rows}


def item_window_counts():
    out = {}
    for run in [f"ep_tsg_pre4_s{k}" for k in P.SEEDS] + [f"ep_rft_tsg_s{k}" for k in P.SEEDS] + [f"ep_ts_pre4_s{k}" for k in P.SEEDS]:
        log = P.RUNS / run / "training.log"
        found = None
        for line in log.read_text().splitlines():
            if '"datasets_ready"' in line:
                d = json.loads(line)
                found = {k: d[k] for k in ("n_train_windows", "n_val_windows", "n_train_nodes", "train_windows_per_dataset", "val_datasets")}
        out[run] = {"log": rel(log), **(found or {"error": "no datasets_ready line"})}
    ref = out["ep_tsg_pre4_s1"]
    return {"stream_dagger_pretraining_run": "ep_tsg_pre4_s1 (STREAM-goal † before RFT; RFT run ep_rft_tsg_s1 fine-tunes it)",
            "n_train_windows": ref["n_train_windows"], "train_windows_per_dataset": ref["train_windows_per_dataset"],
            "n_val_windows": ref["n_val_windows"], "n_train_nodes": ref["n_train_nodes"],
            "note": "multi-agent scene windows (8 observed + 12 future steps at 2.5 Hz): every pedestrian visible at the "
                    "last observed step is a node and is forecast jointly, so a window is one scene window, not one "
                    "target; n_train_nodes counts the agent nodes over those windows. Train splits: STEPS / PTDPES / "
                    "MADRAS grouped-seed42 manifests, Grand Central temporal split (first 40%).",
            "per_run": out}


# ============================================================================ previews

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7", "#F0E442", "#000000"]
FLOOR = "#f6f5f1"


def _ax(ax, bbox=None):
    ax.set_facecolor(FLOOR)
    ax.set_aspect("equal")
    if bbox is not None:
        ax.set_xlim(bbox[0], bbox[1])
        ax.set_ylim(bbox[2], bbox[3])
    ax.tick_params(labelsize=6, length=2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
        sp.set_color("#999999")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs, ys = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([xs, xs + 1.0], [ys, ys], color="k", lw=1.2, solid_capstyle="butt")
    ax.text(xs + 0.5, ys + 0.02 * (y1 - y0), "1 m", ha="center", va="bottom", fontsize=6)


def _path(ax, xy, col, lw=0.9, ls="-", alpha=1.0, start=True, end=True, ms=2.5):
    xy = np.asarray([[np.nan, np.nan] if p is None or p[0] is None else p for p in xy], float)
    ax.plot(xy[:, 0], xy[:, 1], color=col, lw=lw, ls=ls, alpha=alpha, solid_capstyle="round")
    v = xy[~np.isnan(xy[:, 0])]
    if start and len(v):
        ax.plot(*v[0], "o", ms=ms * 0.7, mfc="white", mec=col, mew=0.7, alpha=alpha)
    if end and len(v):
        ax.plot(*v[-1], "o", ms=ms, color=col, alpha=alpha)


def preview_all(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="white", context="paper")
    out.mkdir(parents=True, exist_ok=True)
    files = []

    def save(fig, name):
        fig.tight_layout()
        p = out / name
        fig.savefig(p, dpi=200)
        plt.close(fig)
        files.append(rel(p))

    for name, it in data.get("training_slices", {}).items():
        if name == "selection_rule" or "agents" not in it:
            continue
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        for k, a in enumerate(it["agents"]):
            col = OKABE_ITO[k % len(OKABE_ITO)]
            _path(ax, a["xy"], col, lw=0.9 if not a["stationary"] else 0.7)
            if a["stationary"]:
                ax.plot(*a["xy"][-1], "s", ms=3.2, mfc="none", mec=col, mew=0.8)
        _ax(ax, it["bbox"])
        ax.set_title(f"{it['label']}\n{it['recording'][-40:]} @ step {it['start_step']} ({len(it['agents'])} agents, "
                     f"{sum(a['stationary'] for a in it['agents'])} stationary)", fontsize=6)
        save(fig, f"item1_slice_{name}.png")

    if "scene_graph_snapshot" in data:
        preview_snapshot(data["scene_graph_snapshot"], plt, save)
    if "triggered_pair" in data.get("soft_orca_trigger", {}):
        preview_trigger(data["soft_orca_trigger"], plt, save)
    if "simulator_contrast" in data:
        preview_contrast(data["simulator_contrast"], plt, save)
    if "multistep_unroll" in data:
        preview_unroll(data["multistep_unroll"], plt, save)
    return files


def preview_snapshot(g, plt, save):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    fx, fy = g["focal"]["pos"]
    ax.add_patch(plt.Circle((fx, fy), 10.0, fill=False, lw=0.6, ls="--", color="#777777"))
    ids = {n["id"] for n in g["neighbors_in"]}
    for k, n in enumerate(g["neighbors_in"] + g["neighbors_out"]):
        col = OKABE_ITO[(k + 1) % len(OKABE_ITO)]
        inside = n["id"] in ids
        _path(ax, n["xy_hist"], col, alpha=1.0 if inside else 0.45)
        if inside:
            ax.plot([fx, n["pos"][0]], [fy, n["pos"][1]], color="#555555", lw=0.5, ls=":")
            ax.text(n["pos"][0], n["pos"][1] + 0.3, f"{n['id']} ({n['dist_m']:.1f} m)", fontsize=5, ha="center")
        else:
            ax.text(n["pos"][0], n["pos"][1] + 0.3, f"{n['id']} out ({n['dist_m']:.1f} m)", fontsize=5, ha="center", color="#777777")
    f = g["focal"]
    _path(ax, f["xy_hist"], "#000000", lw=1.2)
    ax.arrow(fx, fy, 0.9 * np.cos(f["theta"]), 0.9 * np.sin(f["theta"]), width=0.04, color="#000000", length_includes_head=True)
    ax.plot(*f["goal"], "*", ms=7, color="#D55E00")
    ax.plot(*f["goal_track_end"], "*", ms=7, mfc="none", mec="#D55E00", mew=0.7)
    ax.set_title(f"{g['scene_id']} t={g['t_sec']} s  focal {f['id']}  theta={f['theta']:.2f} rad\n"
                 f"star: goal +4.8 s; hollow star: track end", fontsize=6)
    _ax(ax, [fx - 13.5, fx + 13.5, fy - 13.5, fy + 13.5])
    save(fig, "item2_scene_graph.png")


def preview_trigger(t, plt, save):
    fig, ax = plt.subplots(figsize=(3.8, 3.8))
    pts = []
    for k, a in enumerate(t["triggered_pair"] + t["unchanged_agents"]):
        col = OKABE_ITO[k % len(OKABE_ITO)]
        trig = k < 2
        _path(ax, a["xy_prev"], col, lw=0.6, alpha=0.5, end=False)
        ax.plot(*a["pos"], "o", ms=3, color=col)
        ax.plot([a["pos"][0], a["proposed_next"][0]], [a["pos"][1], a["proposed_next"][1]], color=col, lw=0.8,
                ls="--" if trig else "-")
        if trig:
            sub = [a["pos"]] + a["orca_substeps"]
            ax.plot(*np.array(sub).T, color=col, lw=1.0)
            ax.add_patch(plt.Circle(a["proposed_next"], 0.15, fill=False, lw=0.5, ls="--", color=col))
            ax.add_patch(plt.Circle(a["orca_next"], 0.15, fill=False, lw=0.7, color=col))
        ax.text(a["pos"][0], a["pos"][1] - 0.18, str(a["id"]) + ("" if trig else " (unchanged)"), fontsize=5, ha="center")
        pts += [a["pos"], a["proposed_next"], a["orca_next"]] + [p for p in a["xy_prev"] if p and p[0] is not None]
    pts = np.array(pts, float)
    lo, hi = pts.min(0) - 0.5, pts.max(0) + 0.5
    side = max(hi - lo)
    c = (lo + hi) / 2
    ax.set_title(f"{t['scene_id']} t={t['t_sec']} s (step {t['sim_step']})\nproposed {t['min_dist_proposed_m']:.3f} m -> "
                 f"ORCA {t['min_dist_orca_m']:.3f} m; dashed = proposed, solid = executed", fontsize=6)
    _ax(ax, [c[0] - side / 2, c[0] + side / 2, c[1] - side / 2, c[1] + side / 2])
    save(fig, "item3_soft_orca_trigger.png")


def preview_contrast(cdat, plt, save):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, (m, rows) in zip(axes, cdat["models"].items()):
        for k, a in enumerate(rows):
            col = OKABE_ITO[k % len(OKABE_ITO)]
            xy = a["xy"]
            _path(ax, xy[:cdat["history_steps"]], col, lw=0.6, alpha=0.45, end=False)
            _path(ax, xy[cdat["history_steps"] - 1:], col, start=False)
        _ax(ax, cdat["bbox"])
        ax.set_title(cdat["model_labels"][m], fontsize=6)
    fig.suptitle(cdat["scene_id"], fontsize=7)
    save(fig, "item4_simulator_contrast.png")


def preview_unroll(u, plt, save):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2))
    for ax, d, lab in ((axes[0], u, "chosen (ADE near 0.419)"), (axes[1], u["alternative_median"], "alternative (median ADE)")):
        _path(ax, d["hist_xy"], "#777777", lw=0.8, end=False)
        _path(ax, [d["hist_xy"][-1]] + d["gt_xy"], "#0072B2")
        _path(ax, [d["hist_xy"][-1]] + d["pred_xy"], "#D55E00")
        allp = np.array([p for p in d["hist_xy"] + d["gt_xy"] + d["pred_xy"] if p[0] is not None], float)
        lo, hi = allp.min(0) - 0.8, allp.max(0) + 0.8
        side, c = max(hi - lo), (lo + hi) / 2
        _ax(ax, [c[0] - side / 2, c[0] + side / 2, c[1] - side / 2, c[1] + side / 2])
        ax.set_title(f"{lab}: {d['scene_id']} id {d['id']}\nADE {d['ade_m']:.3f} FDE {d['fde_m']:.3f}; blue GT, orange STREAM †", fontsize=6)
    save(fig, "item5_unroll.png")


# ============================================================================ build


def git_rev():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def cmd_build(args):
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    wins = ethucy_windows()
    data = {"meta": {"script": rel(Path(__file__)), "git_commit_at_build": git_rev(), "seed": args.seed,
                     "units": "metres, 2D world coordinates of each recording's converted track file",
                     "dt_s": D.DT, "rate_hz": 1 / D.DT, "rounding": "coordinates rounded to 3 decimals; missing = null",
                     "command": "PYTHONPATH=src python simplenavsim/scripts/paper_figure_data.py build"}}
    data["training_slices"] = item_slices(log)
    data["scene_graph_snapshot"] = item_snapshot(wins, log)
    data["soft_orca_trigger"] = item_filter(wins, log)
    data["simulator_contrast"] = item_contrast(wins, log)
    data["multistep_unroll"] = item_unroll(wins, log)
    data["log_numbers"] = {"soft_orca_modified_share": item_filter_share(wins, log), "training_windows": item_window_counts()}
    data["meta"]["previews"] = preview_all(data, PREVIEW)
    OUT_JSON.write_text(json.dumps(data, indent=1, allow_nan=False))
    log(f"wrote {OUT_JSON}")
    if args.copy_to:
        Path(args.copy_to).write_text(OUT_JSON.read_text())
        log(f"copied to {args.copy_to}")
    sh = data["log_numbers"]["soft_orca_modified_share"]["summary_pct"]
    tw = data["log_numbers"]["training_windows"]
    print("\n=== LOG NUMBER 1: soft ORCA filter modifies the step (> 1 mm), % of agent-steps, ETH/UCY, rollout seed 0")
    for v, r in sh.items():
        print(f"  {v:14s} 8 s: seeds {r['8s_pct_per_seed']} mean {r['8s_pct_mean']}   |  full 50 steps: seeds "
              f"{r['full_50_pct_per_seed']} mean {r['full_50_pct_mean']}")
        if "full_50_pct_mean_from_filter_diagnostics_csv" in r:
            print(f"  {'':14s} full 50 steps from diagnostics/filter_diagnostics.csv: seeds "
                  f"{r['full_50_pct_per_seed_from_filter_diagnostics_csv']} mean {r['full_50_pct_mean_from_filter_diagnostics_csv']}")
    print(f"=== LOG NUMBER 2: STREAM † training windows {tw['n_train_windows']} {tw['train_windows_per_dataset']} "
          f"(val {tw['n_val_windows']}, nodes {tw['n_train_nodes']})")


# ============================================================================ main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["capture", "build"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--methods", default=",".join(CAPTURE_METHODS), help="capture: STREAM variants to re-run")
    ap.add_argument("--max-groups", type=int, help="capture: smoke test on the first batches only (not saved)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--steps", type=int, default=D.MAX_STEPS, help="capture: closed-loop steps (50 = full; 20 = 8 s)")
    ap.add_argument("--copy-to", help="build: also copy the JSON here")
    ap.add_argument("--seed", type=int, default=0, help="build: seed of the (deterministic) candidate subsampling")
    args = ap.parse_args(argv)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    {"capture": cmd_capture, "build": cmd_build}[args.stage](args)


if __name__ == "__main__":
    main()
