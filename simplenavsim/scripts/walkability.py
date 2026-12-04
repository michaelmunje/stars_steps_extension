"""Walkability study (results/walkability_2026-12-04): approximate static-obstacle maps from where pedestrians
never walk, leakage-safe map sources, off-walkable diagnostics of closed-loop rollouts and figures.

Map rule: ``baselines/walkmap.py`` (0.25 m grid, visited cells dilated by 0.3 m, obstacles only inside the convex
hull of the source samples).

Leakage protocol (map sources):

* ETH/UCY (zero-shot evaluation, ``eval``): one map per evaluation window, from the window's own recording with
  every sample in ``[start - 50, t0 + steps + 50]`` (the evaluated period +- 20 s) removed and every track of the
  window's cohort removed entirely, plus every other recording of the same physical scene in the same world frame
  (univ: students001 / students003 / uni_examples; zara: crowds_zara01 / 02 / 03; eth and hotel have one recording).
* STEPS held-out test windows (``eval``): one atrium map from all STEPS *train* recordings.
* Training datasets (``train``; RFT train and val windows): per recording, ``FOLDS`` = 4 contiguous time folds of
  the recording's usable span (Grand Central: its temporal train span only); the map of fold f = the recording's
  samples outside fold f +- 50 steps (20 s), plus for STEPS every STEPS train recording other than this one.
  So no window ever sees a map built from its own period (as at evaluation).

    python simplenavsim/scripts/walkability.py eval --out experiments/walkability
    python simplenavsim/scripts/walkability.py train --out experiments/walkability
    python simplenavsim/scripts/walkability.py diag --out results/walkability_2026-12-04
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "simplenavsim/scripts"))

from baselines import walkmap as W  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402

MARGIN = 50          # steps (20 s) around an evaluated window / fold
FOLDS = 4
SAME_FRAME = {"eth": ["seq_eth"], "hotel": ["seq_hotel"], "univ": ["students001", "students003", "uni_examples"],
              "zara1": ["crowds_zara01", "crowds_zara02", "crowds_zara03"],
              "zara2": ["crowds_zara01", "crowds_zara02", "crowds_zara03"]}
TRAIN_DATASETS = {"steps": "datasets/steps", "ptdpes": "datasets/PTDPES", "madras": "datasets/madras",
                  "grand_central": "datasets/grand_central"}


def read_tracks(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, columns=["track_id", "step", "x", "y"]).sort_values(["track_id", "step"]).reset_index(drop=True)


def densify_frame(frame: pd.DataFrame, spacing: float = W.DENSIFY) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised ``walkmap.densify`` over all tracks: samples [M, 2], their step and track id."""
    tid, step = frame.track_id.to_numpy(), frame.step.to_numpy()
    xy = frame[["x", "y"]].to_numpy(np.float64)
    ok = np.isfinite(xy).all(1)
    seg = (tid[1:] == tid[:-1]) & (np.diff(step) <= W.MAX_GAP) & ok[1:] & ok[:-1]
    a, b = xy[:-1][seg], xy[1:][seg]
    n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(np.int64))
    rep = np.repeat(np.arange(len(n)), n)
    start = np.repeat(np.cumsum(n) - n, n)
    t = (np.arange(len(rep)) - start) / n[rep]
    pts = a[rep] + t[:, None] * (b - a)[rep]
    s = step[:-1][seg][rep]
    i = tid[:-1][seg][rep]
    return (np.concatenate([pts, xy[ok]]), np.concatenate([s, step[ok]]), np.concatenate([i, tid[ok]]))


def grid_npz(grid: W.Grid) -> dict:
    return {"x0": grid.x0, "y0": grid.y0, "res": grid.res, "obstacle": grid.obstacle, "walkable": grid.walkable, "hull": grid.hull}


def save_bank(out: Path, name: str, grids: list[W.Grid], index: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"bank": W.MapBank(grids).state(), "index": index,
                "rule": {"res": W.RES, "dilate": W.DILATE, "densify": W.DENSIFY, "max_gap": W.MAX_GAP,
                         "margin": MARGIN, "folds": FOLDS}}, out / f"{name}.pt")
    np.savez_compressed(out / f"{name}_grids.npz", **{f"{k}|{i}": v for i, g in enumerate(grids) for k, v in grid_npz(g).items()})


def load_bank(path: Path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return W.MapBank.from_state(payload["bank"], device), payload["index"]


def load_grids(path: Path) -> list[W.Grid]:
    f = np.load(path)
    n = 1 + max(int(k.split("|")[1]) for k in f.files)
    return [W.Grid(float(f[f"x0|{i}"]), float(f[f"y0|{i}"]), float(f[f"res|{i}"]), f[f"obstacle|{i}"], f[f"walkable|{i}"],
                   f[f"hull|{i}"]) for i in range(n)]


# ----------------------------------------------------------------------------- evaluation maps


def _eth_path(name: str) -> Path:
    return D.ROOT / D.SOURCE.get(name, "ucy") / "converted" / f"{name}.traj.parquet"


def _eval_window_map(args):
    w_scene, rec, start, end, cohort, scene = args
    pts_all = []
    for other in SAME_FRAME[scene]:
        pts, step, tid = _DENSE[other]
        keep = np.ones(len(pts), bool)
        if other == rec:
            keep = ~((step >= start - MARGIN) & (step <= end + MARGIN)) & ~np.isin(tid, cohort)
        pts_all.append(pts[keep])
    pts = np.concatenate(pts_all)
    return w_scene, W.build_grid(pts, _FRAME[scene])


_DENSE, _FRAME = {}, {}


def _init_eval():
    for scene, recs in SAME_FRAME.items():
        for r in recs:
            if r not in _DENSE:
                _DENSE[r] = densify_frame(read_tracks(_eth_path(r)))
        _FRAME[scene] = W.grid_frame(np.concatenate([_DENSE[r][0] for r in recs]))


def cmd_eval(args) -> None:
    import paper_bench as PB
    _init_eval()
    wins = PB.window_set("ethucy")
    jobs = [(w.scene_id, w.recording, w.start, w.t0 + w.steps, np.asarray(w.agent_ids), w.dataset) for w in wins]
    with ProcessPoolExecutor(args.workers, initializer=_init_eval) as pool:
        res = dict(pool.map(_eval_window_map, jobs, chunksize=8))
    grids, index = [], {}
    for w in wins:
        index[w.scene_id] = len(grids)
        grids.append(res[w.scene_id])
    # per-scene preview maps (no leave-out, all recordings of the scene; figures only)
    for scene, recs in SAME_FRAME.items():
        index[f"preview:{scene}"] = len(grids)
        grids.append(W.build_grid(np.concatenate([_DENSE[r][0] for r in recs]), _FRAME[scene]))
    # STEPS: one atrium map from the train recordings
    man = pd.read_csv(D.ROOT / "steps/split_manifests/grouped-seed42.csv")
    train = sorted(man[(man.dataset == "steps") & (man.split == "train")].recording)
    pts = np.concatenate([densify_frame(read_tracks(D.ROOT / "steps/converted" / f"{r}.traj.parquet"))[0] for r in train])
    index["steps"] = len(grids)
    grids.append(W.build_grid(pts))
    save_bank(args.out, "eval_bank", grids, index)
    print(f"eval bank: {len(grids)} maps", flush=True)


# ----------------------------------------------------------------------------- training maps


def recordings_for(name: str) -> list[tuple[str, str]]:
    """(recording, split) of the train / val recordings of a training dataset."""
    root = REPO / TRAIN_DATASETS[name]
    if name == "grand_central":
        return [("grand_central", "temporal")]
    man = pd.read_csv(root / "split_manifests/grouped-seed42.csv")
    return [(r, s) for r, s in zip(man.recording, man.split) if s in ("train", "val")]


def usable_span(name: str, frame: pd.DataFrame) -> tuple[int, int]:
    if name == "grand_central":   # temporal split: only the train span is a map source
        idx = pd.read_parquet(REPO / TRAIN_DATASETS[name] / "indices/scenes-seed42-temporal.parquet",
                              columns=["split", "start_step", "future_end_step"])
        t = idx[idx.split == "train"]
        return int(t.start_step.min()), int(t.future_end_step.max())
    return int(frame.step.min()), int(frame.step.max())


def fold_edges(lo: int, hi: int) -> np.ndarray:
    return np.linspace(lo, hi + 1, FOLDS + 1)


def fold_of(edges: np.ndarray, step) -> np.ndarray:
    return np.clip(np.searchsorted(edges, np.asarray(step), side="right") - 1, 0, FOLDS - 1)


def _train_recording(job):
    name, rec, extra_frame = job
    frame = read_tracks(REPO / TRAIN_DATASETS[name] / "converted" / f"{rec}.traj.parquet")
    lo, hi = usable_span(name, frame)
    pts, step, _ = densify_frame(frame)
    inside = (step >= lo) & (step <= hi)
    pts, step = pts[inside], step[inside]
    edges = fold_edges(lo, hi)
    gframe = extra_frame or W.grid_frame(pts)
    grids = []
    for f in range(FOLDS):
        keep = ~((step >= edges[f] - MARGIN) & (step < edges[f + 1] + MARGIN))
        c = W.counts(pts[keep], gframe)
        grids.append((c, keep.sum()))
    return name, rec, gframe, edges, grids, W.counts(pts, gframe) if extra_frame else None


def cmd_train(args) -> None:
    jobs = []
    # STEPS: common atrium frame
    man = pd.read_csv(REPO / "datasets/steps/split_manifests/grouped-seed42.csv")
    steps_all = [densify_frame(read_tracks(REPO / "datasets/steps/converted" / f"{r}.traj.parquet"))[0]
                 for r in man[man.split == "train"].recording]
    steps_frame = W.grid_frame(np.concatenate(steps_all))
    steps_train = set(man[man.split == "train"].recording)
    for name in TRAIN_DATASETS:
        for rec, split in recordings_for(name):
            jobs.append((name, rec, steps_frame if name == "steps" else None))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_train_recording, jobs, chunksize=2))
    # STEPS: total counts / samples of the train recordings
    steps_total = sum(r[5] for r in results if r[0] == "steps" and r[1] in steps_train)
    grids, index = [], {}

    def finish(job):
        name, rec, gframe, edges, folds, own = job
        out = []
        for f, (c, _) in enumerate(folds):
            if name == "steps":
                other = steps_total - (own if rec in steps_train else 0)
                visit = c + other       # this recording outside the fold + every other STEPS train recording
            else:
                visit = c
            hull = _hull_from_counts(visit, gframe)   # hull of the map's own sources
            out.append(W.grid_from_counts(visit, hull, gframe))
        return out

    for job in results:
        name, rec, gframe, edges = job[:4]
        for f, g in enumerate(finish(job)):
            index[f"{name}|{rec}|{f}"] = len(grids)
            grids.append(g)
        index[f"edges|{name}|{rec}"] = [float(e) for e in edges]
    save_bank(args.out, "train_bank", grids, index)
    print(f"train bank: {len(grids)} maps", flush=True)


def _hull_from_counts(visit: np.ndarray, frame) -> np.ndarray:
    x0, y0, nx, ny = frame
    iy, ix = np.nonzero(visit > 0)
    pts = np.stack([x0 + (ix + 0.5) * W.RES, y0 + (iy + 0.5) * W.RES], 1)
    return W.hull_mask(pts, frame)


# ----------------------------------------------------------------------------- window references (training)


class _Refs(torch.utils.data.Dataset):
    def __init__(self, source, indices):
        self.source, self.indices = source, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.source.rows[self.indices[i]]
        scene = self.source[self.indices[i]]
        return row["recording"], int(row["observation_end_step"]), np.asarray(scene.center, np.float64), float(scene.rotation)


def window_refs(source, sample_index: torch.Tensor, name: str, index: dict, workers: int = 0) -> torch.Tensor:
    """``[W, 4]`` map references (map id, cx, cy, rot) of a store's windows (``sample_index`` into ``source``)."""
    loader = torch.utils.data.DataLoader(_Refs(source, sample_index.tolist()), batch_size=256, num_workers=workers,
                                         collate_fn=list)
    out = []
    for chunk in loader:
        for rec, t, c, rot in chunk:
            key = f"edges|{name}|{rec}"
            mid = -1
            if key in index:
                f = int(fold_of(np.asarray(index[key]), t))
                mid = index.get(f"{name}|{rec}|{f}", -1)
            out.append([mid, c[0], c[1], rot])
    return torch.tensor(out, dtype=torch.float64)


# ----------------------------------------------------------------------------- off-walkable diagnostic


H_STEPS = {8.0: 20, 20.0: 50}


def window_grid_ids(set_name: str, wins, index: dict) -> dict:
    return {w.scene_id: index["steps"] if set_name == "steps" else index[w.scene_id] for w in wins}


def offwalk_rows(trajs: dict, wins, grids, gid: dict, method: str, seed: int) -> list[dict]:
    """Per window and horizon: off-walkable agent-steps / agent-steps and agents ever off / agents, over the
    agents scored at that horizon (full history, recorded track through it), steps 1..H; plus agents whose
    observed (t0) position is already off-walkable."""
    import paper_bench as PB
    rows = []
    for w in wins:
        g = grids[gid[w.scene_id]]
        t = trajs[w.scene_id]
        off = g.lookup(np.asarray(t, float))                                     # [N, steps]
        base = {"method": method, "seed": seed, "scene_id": w.scene_id, "dataset": w.dataset, "recording": w.recording,
                "block": f"{w.recording}:{w.start // PB.BLOCK}", "cohort": len(w.agent_ids), "density": PB.density(len(w.agent_ids))}
        start_off = g.lookup(w.obs[:, -1])
        for label, h in H_STEPS.items():
            sc = w.scored(h)
            if not sc.any():
                continue
            o = off[sc, :h]
            rows.append({**base, "horizon_s": label, "agents": int(sc.sum()), "step_agents": int(o.size),
                         "off_steps_n": int(o.sum()), "off_ever_n": int(o.any(1).sum()),
                         "start_off_n": int(start_off[sc].sum())})
    return rows


def cmd_diag(args) -> None:
    import re
    import paper_bench as PB
    _, index = load_bank(args.bank / "eval_bank.pt")
    grids = load_grids(args.bank / "eval_bank_grids.npz")
    wins = PB.window_set(args.set)
    gid = window_grid_ids(args.set, wins, index)
    rows = []
    for m in args.methods.split(","):
        for p in sorted(args.traj.glob(f"{m}_r*.npz")):
            seed = int(re.fullmatch(r".+_r(\d+)", p.stem).group(1))
            if seed >= args.max_seeds:
                continue
            with np.load(p) as f:
                trajs = {k: f[k] for k in f.files}
            rows += offwalk_rows(trajs, wins, grids, gid, m, seed)
        print(m, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "offwalk_per_window.csv.gz", index=False)


def offwalk_stats(per: pd.DataFrame, rows_spec, ref: str | None = None, pairs=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point + 95% block-bootstrap CIs (paper_bench.Boot) of off_steps / off_ever / start_off per row and
    horizon; paired per model seed for ``pairs`` [(a, b)]."""
    import paper_bench as PB
    PB.RATIO.update({"off_steps": ("off_steps_n", "step_agents"), "off_ever": ("off_ever_n", "agents"),
                     "start_off": ("start_off_n", "agents")})
    boot = PB.Boot(per[per.method == "ground_truth"])
    out = []
    for label, methods in rows_spec:
        f = per[per.method.isin(methods)]
        if f.empty:
            continue
        e = PB.expected(f)
        for h in sorted(e.horizon_s.unique()):
            for metric in ("off_steps", "off_ever", "start_off"):
                p, b = PB.ratio_stats(e[e.horizon_s == h], boot, metric)
                lo, hi = PB.ci(b)
                out.append({"row": label, "horizon_s": h, "metric": metric, "value": p, "ci_low": lo, "ci_high": hi})
    pr = []
    for a, b in pairs:
        for k in PB.SEEDS:
            am, bm = [f"{a}_s{k}"], ([f"{b}_s{k}"] if b.startswith("stream_") else [b])
            if not set(am) <= set(per.method) or not set(bm) <= set(per.method):
                continue
            for h in H_STEPS:
                for metric in ("off_steps", "off_ever"):
                    d, lo, hi = PB.paired(per, am, bm, metric, h)
                    pr.append({"a": a, "b": b, "model_seed": k, "horizon_s": h, "metric": metric, "a_minus_b": d,
                               "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out), pd.DataFrame(pr)


def cmd_diagstats(args) -> None:
    import paper_bench as PB
    per = pd.read_csv(args.out / "offwalk_per_window.csv.gz")
    spec = PB.rows_spec(per)
    st, pr = offwalk_stats(per, spec, pairs=[(a, b) for a in ("stream_goal_nofilter", "stream_nogoal_nofilter", "stream_goal_map")
                                               for b in ("ground_truth", "cv", "sfm", "orca", "socialvae", "goal_straight",
                                                         "stream_goal_nofilter", "stream_nogoal_nofilter") if a != b])
    st.to_csv(args.out / "offwalk_stats.csv", index=False)
    pr.to_csv(args.out / "offwalk_paired.csv", index=False)
    show = st[st.metric.isin(["off_steps", "off_ever"])].copy()
    show["v"] = show.apply(lambda r: f"{100 * r.value:.2f} [{100 * r.ci_low:.2f}, {100 * r.ci_high:.2f}]", axis=1)
    print(show.pivot_table(index="row", columns=["metric", "horizon_s"], values="v", aggfunc="first").to_string())


# ----------------------------------------------------------------------------- summary of the map fine-tune


NEW = ("stream_goal_map", "stream_goal_ftctl")
REF = "stream_goal_nofilter"
STREAM_ROWS = ("stream_goal_nofilter", "stream_goal_ftctl", "stream_goal_map")
PAIRS = [("stream_goal_map", "stream_goal_nofilter"), ("stream_goal_map", "stream_goal_ftctl"),
         ("stream_goal_ftctl", "stream_goal_nofilter")]


def matched(per: pd.DataFrame, rollouts: int) -> pd.DataFrame:
    """STREAM rows restricted to the rollout seeds every STREAM row has (``rollouts``); baselines unchanged."""
    return per[~per.method.str.startswith("stream_") | (per.seed < rollouts)]


def claim(g: pd.DataFrame) -> str:
    sig = [(r.ci_low > 0) - (r.ci_high < 0) for r in g.itertuples()]
    if len(sig) < 3:
        return f"n={len(sig)} (no claim)"
    return "claim +" if all(x > 0 for x in sig) else "claim -" if all(x < 0 for x in sig) else "n.s."


def cmd_summary(args) -> None:
    import paper_bench as PB
    PB.RATIO.update({"off_steps": ("off_steps_n", "step_agents"), "off_ever": ("off_ever_n", "agents"),
                     "start_off": ("start_off_n", "agents")})
    out = args.out
    lines = []
    for set_name in ("ethucy", "steps"):
        mdir = out / set_name / "metrics"
        if not (mdir / "per_window.csv.gz").exists():
            continue
        per = matched(pd.read_csv(mdir / "per_window.csv.gz"), args.rollouts)
        ow = matched(pd.concat([pd.read_csv(out / "baseline" / set_name / "offwalk_per_window.csv.gz"),
                                pd.read_csv(out / set_name / "offwalk" / "offwalk_per_window.csv.gz")]), args.rollouts)
        spec = [(m, [m]) for m in ("ground_truth", "cv", "sfm", "orca", "socialvae", "goal_straight") if m in set(per.method)]
        for v in ("stream_nogoal_nofilter",) + STREAM_ROWS:
            ms = sorted(m for m in per.method.unique() if PB.model_of(m)[0] == v)
            if ms:
                spec += [(v, ms)] + [(m, [m]) for m in ms]
        st = PB.stats_table(per, spec)
        st = st[st.slice == "all"]
        so, _ = offwalk_stats(ow, spec)
        table = pd.concat([st, so.assign(slice="all")])
        table.to_csv(out / f"summary_{set_name}.csv", index=False)
        # paired, per model seed
        rows = []
        for a, b in PAIRS:
            for k in PB.SEEDS:
                am, bm = [f"{a}_s{k}"], [f"{b}_s{k}"]
                if not (set(am) | set(bm)) <= set(per.method):
                    continue
                for metric, h, frame in [("ade", 4.8, per), ("ade", 8.0, per), ("ade", 12.0, per), ("fde", 8.0, per),
                                         ("contact20", 8.0, per), ("contact40", 8.0, per), ("goal_reached", -1.0, per),
                                         ("frozen", -1.0, per), ("off_ever", 8.0, ow), ("off_ever", 20.0, ow),
                                         ("off_steps", 8.0, ow), ("off_steps", 20.0, ow)]:
                    d, lo, hi = PB.paired(frame, am, bm, metric, h)
                    rows.append({"set": set_name, "a": a, "b": b, "model_seed": k, "metric": metric, "horizon_s": h,
                                 "a_minus_b": d, "ci_low": lo, "ci_high": hi})
                # per scene (ETH/UCY): ADE 8 s, off_ever 8 s
                if set_name == "ethucy":
                    for scene in sorted(per.dataset.unique()):
                        for metric, frame in (("ade", per), ("off_ever", ow)):
                            f = frame[frame.dataset == scene]
                            d, lo, hi = PB.paired(f, am, bm, metric, 8.0)
                            rows.append({"set": f"ethucy:{scene}", "a": a, "b": b, "model_seed": k, "metric": metric,
                                         "horizon_s": 8.0, "a_minus_b": d, "ci_low": lo, "ci_high": hi})
        pr = pd.DataFrame(rows)
        pr.to_csv(out / f"paired_{set_name}.csv", index=False)
        # kinematics W1 (8 s) on matched rollout seeds
        kin = np.load(mdir / "kinematics.npz")
        gt = {q: kin[f"ground_truth|0|8|{q}"] for q in ("speed", "nn_distance")}
        krows = []
        for key in kin.files:
            m, sd, h, q = key.split("|")
            if h != "8" or q not in gt or m == "ground_truth" or (m.startswith("stream_") and int(sd) >= args.rollouts):
                continue
            krows.append({"method": m, "seed": int(sd), "quantity": q, "values": kin[key]})
        kr = []
        for (m, q), g in pd.DataFrame(krows).groupby(["method", "quantity"]):
            v = np.concatenate(list(g["values"]))
            kr.append({"method": m, "model": PB.model_of(m)[0], "quantity": q, "mean": float(v.mean()), "w1": PB.w1(v, gt[q])})
        kr = pd.DataFrame(kr)
        kr.to_csv(out / f"kinematics_{set_name}.csv", index=False)
        lines += report_lines(set_name, table, pr, kr)
    (out / "results_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def fmt(table, row, metric, h, pct=False):
    r = table[(table.row == row) & (table.metric == metric) & (table.horizon_s == h)]
    if r.empty:
        return "—"
    r = r.iloc[0]
    k = 100 if pct else 1
    d = 1 if pct else 3
    return f"{k * r.value:.{d}f} [{k * r.ci_low:.{d}f}, {k * r.ci_high:.{d}f}]"


def report_lines(set_name, table, pr, kr) -> list[str]:
    label = {"ethucy": "ETH/UCY (549 windows)", "steps": "STEPS held-out (600 windows)"}[set_name]
    rows = [r for r in ("ground_truth", "cv", "sfm", "orca", "socialvae", "goal_straight", "stream_nogoal_nofilter") + STREAM_ROWS
            if r in set(table.row)]
    L = [f"### {label}", "", "| Row | ADE 4.8 s | ADE 8 s | ADE 12 s | contact < 0.2 m @ 8 s (%) | contact < 0.4 m @ 8 s (%) | "
         "goal reached (%) | freezing (%) | off-walkable agents @ 8 s (%) | @ 20 s (%) | off-walkable agent-steps @ 8 s (%) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r} | {fmt(table, r, 'ade', 4.8)} | {fmt(table, r, 'ade', 8.0)} | {fmt(table, r, 'ade', 12.0)} | "
                 f"{fmt(table, r, 'contact20', 8.0, True)} | {fmt(table, r, 'contact40', 8.0, True)} | "
                 f"{fmt(table, r, 'goal_reached', -1.0, True)} | {fmt(table, r, 'frozen', -1.0, True)} | "
                 f"{fmt(table, r, 'off_ever', 8.0, True)} | {fmt(table, r, 'off_ever', 20.0, True)} | {fmt(table, r, 'off_steps', 8.0, True)} |")
    if not kr.empty:
        L += ["", "Kinematics at 8 s (pooled over model seeds; W1 to the recorded distribution):", "",
              "| Row | mean speed (m/s) | W1 speed | mean NN dist (m) | W1 NN |", "|---|---|---|---|---|"]
        for model, g in kr.groupby("model"):
            if g.method.str.contains("_s").any() and model.startswith("stream_"):
                vals = g.groupby("quantity")[["mean", "w1"]].mean()
            else:
                vals = g.set_index("quantity")[["mean", "w1"]]
            L.append(f"| {model} | {vals.loc['speed', 'mean']:.3f} | {vals.loc['speed', 'w1']:.3f} | "
                     f"{vals.loc['nn_distance', 'mean']:.3f} | {vals.loc['nn_distance', 'w1']:.3f} |")
    for (sset, a, b), g in pr.groupby(["set", "a", "b"], sort=False):
        L += ["", f"Paired {a} − {b} ({sset}), per model seed [95% CI]; claim = CI excludes 0 with the same sign in all 3 seeds:", "",
              "| metric | horizon | seed 1 | seed 2 | seed 3 | claim |", "|---|---|---|---|---|---|"]
        for (metric, h), gg in g.groupby(["metric", "horizon_s"], sort=False):
            pct = metric not in ("ade", "fde")
            k, d = (100, 2) if pct else (1, 4)
            cells = []
            for s in (1, 2, 3):
                x = gg[gg.model_seed == s]
                cells.append("—" if x.empty else f"{k * x.a_minus_b.iloc[0]:+.{d}f} [{k * x.ci_low.iloc[0]:+.{d}f}, {k * x.ci_high.iloc[0]:+.{d}f}]")
            L.append(f"| {metric}{' (pp)' if pct else ' (m)'} | {'episode' if h < 0 else f'{h:g} s'} | " + " | ".join(cells) + f" | {claim(gg)} |")
    return L + [""]


# ----------------------------------------------------------------------------- CLI


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["eval", "train", "diag", "diagstats", "summary"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--set", default="ethucy", choices=["ethucy", "steps"])
    p.add_argument("--traj", type=Path)
    p.add_argument("--methods", default="ground_truth,cv,sfm,orca,socialvae,goal_straight,stream_nogoal_nofilter_s1,"
                   "stream_nogoal_nofilter_s2,stream_nogoal_nofilter_s3,stream_goal_nofilter_s1,stream_goal_nofilter_s2,"
                   "stream_goal_nofilter_s3")
    p.add_argument("--max-seeds", type=int, default=5)
    p.add_argument("--rollouts", type=int, default=2, help="summary: rollout seeds per STREAM row (matched)")
    p.add_argument("--bank", type=Path, default=REPO / "experiments/walkability")
    args = p.parse_args(argv)
    {"eval": cmd_eval, "train": cmd_train, "diag": cmd_diag, "diagstats": cmd_diagstats, "summary": cmd_summary}[args.stage](args)


if __name__ == "__main__":
    main()
