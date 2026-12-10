"""STREAM scorecard (results/model_fixes_2026-12-07): the same closed-loop table for any checkpoint.

Held-out ETH/UCY (549 windows) and STEPS test (600 windows), closed loop without the soft ORCA filter, every
training seed x 5 rollout seeds (``paper_bench`` windows, simulator and definitions). A checkpoint is given by its run
stem: ``--run ep_rft_tsg`` = ``experiments/stars_ma/runs/ep_rft_tsg_s{1,2,3}`` (method ``stream_ck_<stem>_s<k>``).

Metrics (scored agents of ``paper_bench`` / ``realism.metrics``; expected over rollouts, ratio of sums):

* ADE at 4.8 / 8 / 12 s, FDE at 8 s;
* overlap (non-group contact < 0.2 m) and close pass (< 0.4 m) at 8 s, % of scored agents;
* mean-speed ratio (simulated / recorded over the same agent-steps, first 8 s), speed W1 and nearest-neighbour
  distance W1 against the replay (histograms, 0.01 / 0.025 m bins);
* goal reached, freezing (``paper_bench.extra_metrics``, whole window);
* spread: mean pairwise distance between the rollouts at 4.8 / 8 s, and its ratio to the mean rollout error
  (``spread_ratio``: E|X - X'| / E|X - Y|; 1 = as spread out as the real outcome is from the samples, < 1
  under-dispersed); energy score E|X - Y| - E|X - X'| / 2 (proper, lower is better);
* walking-group cohesion: observed walking-group pairs (``observed_groups``) that stay < 1.5 m for the first 8 s,
  simulated vs replay.

Statistics: stratified block bootstrap (blocks of 50 steps of a recording, resampled within dataset; 2,000 reps,
the same draws for every row = paired, as ``paper_bench.Boot``). ``compare`` gives a - b per training seed; claim =
95 % CI excludes 0 with the same sign in all 3 seeds.

    python simplenavsim/scripts/scorecard.py sim --runs ep_rft_tsg --set ethucy
    python simplenavsim/scripts/scorecard.py score --set ethucy
    python simplenavsim/scripts/scorecard.py table --runs ep_rft_tsg,mf_ctl --out results/model_fixes_2026-12-07/scorecard
    python simplenavsim/scripts/scorecard.py compare --pairs mf_hinge1:mf_ctl --out ...
"""
from __future__ import annotations

import argparse
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as PB  # noqa: E402
from simplenavsim.realism import metrics as M  # noqa: E402

REPO = PB.REPO
TRAJ = REPO / "experiments/model_fixes/scorecard"          # trajectories (git-ignored)
OUT = REPO / "results/model_fixes_2026-12-07/scorecard"
SETS = ("ethucy", "steps")
SEEDS = (1, 2, 3)
ROLLOUTS = 5
H = {"4.8": 12, "8": 20, "12": 30}
SPEED_BINS, NN_BINS = np.linspace(0, 4, 401), np.linspace(0, M.NN_CLIP + 1e-6, 201)
COHESION = 1.5
LONE = 10.0
REPS = PB.REPS


# Lone-agent test (D2 finding): every walking agent (scored at 8 s, recorded mean speed >= 0.5 m/s over those 8 s)
# simulated alone (the rest of its cohort removed), up to LONE_MAX per set (seeded). Sets "ethucy_lone", "steps_lone".
LONE_MAX, LONE_MIN_SPEED = 600, 0.5
_window_set = PB.window_set


def lone_windows(base: str) -> list:
    from dataclasses import replace
    out = []
    for w in _window_set(base):
        s = w.scored(20)
        for i in np.flatnonzero(s):
            p = np.concatenate([w.obs[i, -1:], w.future[i, :20]])
            if np.linalg.norm(np.diff(p, axis=0), axis=-1).mean() / PB.D.DT < LONE_MIN_SPEED:
                continue
            sl = slice(i, i + 1)
            out.append(replace(w, scene_id=f"{w.scene_id}-a{i}", agent_ids=w.agent_ids[sl], obs=w.obs[sl],
                               obs_valid=w.obs_valid[sl], future=w.future[sl], future_valid=w.future_valid[sl],
                               goal=w.goal[sl], end_step=w.end_step[sl], goal_at_boundary=w.goal_at_boundary[sl]))
    if len(out) > LONE_MAX:
        keep = np.sort(np.random.default_rng(0).choice(len(out), LONE_MAX, replace=False))
        out = [out[i] for i in keep]
    return out


def window_set(name: str, max_windows=None):
    return lone_windows(name.removesuffix("_lone")) if name.endswith("_lone") else _window_set(name, max_windows)


PB.window_set = window_set

# Longer-history features (round 6): every padded batch also carries x["hist"] [B, N, HIST_DIM] computed from up to
# 20 s of each agent's recorded track before t0 (the same rule as the training stores, baselines.history). Only
# checkpoints with decoder_recipe["hist"] read it.
_pad, _recs = PB.S.pad, {}


def _recording(w):
    if w.recording not in _recs:
        _recs[w.recording] = PB.load_steps_recording(w.recording) if w.dataset == "steps" else PB.D.load_recording(w.recording)
    return _recs[w.recording]


def pad_with_history(windows):
    from baselines import history as HI
    x = _pad(windows)
    hist = np.zeros((*x["agents"].shape, HI.HIST_DIM), np.float32)
    for b, w in enumerate(windows):
        rec = _recording(w)
        for i, a in enumerate(w.agent_ids):
            steps, xy = rec.tracks[int(a)]
            hist[b, i] = HI.from_track(steps, xy, w.t0)
    x["hist"] = hist
    return x


PB.S.pad = pad_with_history


def method(run: str, k: int) -> str:
    """``<stem>`` -> stream_ck_<stem>_s<k>; ``sp:<stem>`` -> the same + preferred-speed adapter (stream_cksp_)."""
    m = re.match(r"(fx)?(sp\d*[msc]*)?:", run)   # fx: always-social fix; sp<N>[msc]: adapter (round 8 variants)
    return f"stream_ck{m.group(1) or ''}{m.group(2) or ''}_{run[m.end():]}_s{k}" if m and m.end() > 1 else f"{PB.CK}{run}_s{k}"


# ----------------------------------------------------------------------------- simulate


def cmd_sim(args) -> None:
    for set_name in args.set.split(","):
        methods = [r if r in REFS else method(r, k) for r in args.runs.split(",") for k in ([0] if r in REFS else args.seeds)]
        if set_name == "ethucy" or not (TRAJ / set_name / "trajectories/ground_truth_r0.npz").exists():
            methods = ["ground_truth"] + methods
        PB.cmd_sim(argparse.Namespace(set=set_name, max_windows=None, out=TRAJ / set_name, methods=",".join(methods),
                                      seeds=args.rollouts, device=args.device, diag=False))


# ----------------------------------------------------------------------------- score


def _hist(x, bins):
    return np.histogram(np.clip(x, bins[0], bins[-1] - 1e-9), bins)[0].astype(np.float32)


def _speed(start, path):
    p = np.concatenate([start[:, None], path], 1)
    return np.linalg.norm(np.diff(p, axis=1), axis=-1) / PB.D.DT


def window_row(trajs: np.ndarray, w) -> tuple[dict, np.ndarray, np.ndarray]:
    """Per-window sums for ``trajs [R, N, steps, 2]`` (R rollouts), expected over rollouts; speed / NN histograms."""
    R = len(trajs)
    row = {"fde_8": 0.0}
    for lab, h in H.items():
        s = w.scored(h)
        row[f"n_{lab}"] = float(s.sum())
        if not s.any():
            row[f"ade_{lab}"] = 0.0
            continue
        err = np.linalg.norm(trajs[:, s, :h] - w.future[None, s, :h], axis=-1)            # [R, A, h]
        row[f"ade_{lab}"] = float(err.mean(-1).sum(-1).mean())
        if lab == "8":
            row["fde_8"] = float(err[..., -1].sum(-1).mean())
    extra = [PB.extra_metrics(t, w) for t in trajs]
    for k in ("goal_agents", "goal_reached_n", "freeze_agents", "frozen_n"):
        row[k] = float(np.mean([e[k] for e in extra]))
    s, h = w.scored(20), 20
    hs, hn = np.zeros(len(SPEED_BINS) - 1, np.float32), np.zeros(len(NN_BINS) - 1, np.float32)
    for c in ("c20", "c40", "spd_sim", "spd_gt", "spd_n", "coh_pairs", "coh_sim", "coh_gt",
              "lone_n", "lone_ade", "lone_spd_sim", "lone_spd_gt"):
        row[c] = 0.0
    # lone agents (D2): scored at 8 s with no other cohort member within LONE m at t0 (alone in the model's graph)
    last = np.where(w.obs_valid[:, -1:], w.obs[:, -1], np.nan)
    dd = np.linalg.norm(last[:, None] - last[None], axis=-1)
    dd[np.arange(len(dd)), np.arange(len(dd))] = np.inf
    lone = s & (np.nan_to_num(dd, nan=np.inf).min(1) > LONE)
    if lone.any():
        row["lone_n"] = float(lone.sum())
        row["lone_ade"] = float(np.mean([np.linalg.norm(t[lone, :h] - w.future[lone, :h], axis=-1).mean(-1).sum() for t in trajs]))
        row["lone_spd_sim"] = float(np.mean([_speed(w.obs[lone, -1], t[lone, :h]).sum() for t in trajs]))
        row["lone_spd_gt"] = float(_speed(w.obs[lone, -1], w.future[lone, :h]).sum())
    for lab, hh in (("4.8", 12), ("8", 20)):
        row[f"spread_{lab}"] = row[f"err_{lab}"] = 0.0
    if s.any():
        start, gt = w.obs[s, -1], w.future[s, :h]
        for t in trajs:
            close, nn = M.contacts(t[s, :h], w.obs[s])
            row["c20"] += close["contact20_agents"] / R
            row["c40"] += close["contact40_agents"] / R
            sp = _speed(start, t[s, :h])
            row["spd_sim"] += sp.sum() / R
            hs += _hist(sp.ravel(), SPEED_BINS) / R
            hn += _hist(nn, NN_BINS) / R
        row["spd_gt"] = float(_speed(start, gt).sum())
        row["spd_n"] = float(s.sum() * h)
        grp = M.observed_groups(w.obs[s]) & np.triu(np.ones((s.sum(), s.sum()), bool), 1)
        if grp.any():
            i, j = np.nonzero(grp)
            row["coh_pairs"] = float(len(i))
            row["coh_gt"] = float((np.linalg.norm(gt[i] - gt[j], axis=-1).max(-1) < COHESION).sum())
            row["coh_sim"] = float(np.mean([(np.linalg.norm(t[s][i, :h] - t[s][j, :h], axis=-1).max(-1) < COHESION).sum()
                                            for t in trajs]))
    for lab, hh in (("4.8", 12), ("8", 20)):
        sc = w.scored(hh)
        if not sc.any() or R < 2:
            continue
        x = trajs[:, sc, hh - 1]                                                          # [R, A, 2]
        row[f"err_{lab}"] = float(np.linalg.norm(x - w.future[None, sc, hh - 1], axis=-1).mean(0).sum())
        row[f"spread_{lab}"] = float(np.mean([np.linalg.norm(x[a] - x[b], axis=-1)
                                              for a, b in itertools.combinations(range(R), 2)], 0).sum())
    return row, hs, hn


def gt_hists(w):
    s, h = w.scored(20), 20
    if not s.any():
        return np.zeros(len(SPEED_BINS) - 1, np.float32), np.zeros(len(NN_BINS) - 1, np.float32)
    _, nn = M.contacts(w.future[s, :h], w.obs[s])
    return _hist(_speed(w.obs[s, -1], w.future[s, :h]).ravel(), SPEED_BINS), _hist(nn, NN_BINS)


def score_path(set_name: str, name: str) -> Path:
    return TRAJ / set_name / "scored" / f"{name}.npz"


def cmd_score(args) -> None:
    for set_name in args.set.split(","):
        wins = PB.window_set(set_name)
        tdir = TRAJ / set_name / "trajectories"
        (TRAJ / set_name / "scored").mkdir(parents=True, exist_ok=True)
        gpath = score_path(set_name, "ground_truth")
        if not gpath.exists():
            hs, hn = zip(*(gt_hists(w) for w in wins))
            meta = pd.DataFrame([{"scene_id": w.scene_id, "dataset": w.dataset, "block": f"{w.recording}:{w.start // PB.BLOCK}",
                                  "cohort": len(w.agent_ids), "density": PB.density(len(w.agent_ids))} for w in wins])
            np.savez_compressed(gpath, hs=np.stack(hs), hn=np.stack(hn), meta=meta.to_records(index=False))
        names = sorted({re.fullmatch(r"(.+)_r\d+", p.stem).group(1) for p in tdir.glob("*_r*.npz") if re.fullmatch(r"(.+)_r\d+", p.stem)} - {"ground_truth"})
        if args.only:
            names = [n for n in names if any(re.fullmatch(f"{re.escape(method(r, 0))[:-1]}\\d", n) for r in args.only.split(","))]
        for name in names:
            files = sorted(tdir.glob(f"{name}_r*.npz"))
            out = score_path(set_name, name)
            if out.exists() and not args.force and np.load(out)["rollouts"] == len(files):
                continue
            if len(files) < (1 if name in REFS else args.min_rollouts):
                print(f"skip {name}: {len(files)} rollouts", flush=True)
                continue
            loaded = [np.load(p) for p in files]
            rows, hs, hn = [], [], []
            for w in wins:
                r, a, b = window_row(np.stack([f[w.scene_id] for f in loaded]).astype(np.float64), w)
                rows.append(r)
                hs.append(a)
                hn.append(b)
            frame = pd.DataFrame(rows)
            np.savez_compressed(out, cols=np.array(frame.columns), vals=frame.to_numpy(np.float64), hs=np.stack(hs),
                                hn=np.stack(hn), rollouts=len(files))
            print(set_name, name, len(files), flush=True)


# ----------------------------------------------------------------------------- statistics


class Scored:
    """Per-window sums of one set: ``get(name)`` -> (frame [W, C], speed hist [W, B], NN hist [W, B])."""

    def __init__(self, set_name: str, seed: int = 0):
        self.set = set_name
        g = np.load(score_path(set_name, "ground_truth"), allow_pickle=True)
        self.meta = pd.DataFrame(g["meta"])
        self.gt_hs, self.gt_hn = g["hs"].astype(np.float64), g["hn"].astype(np.float64)
        # block bootstrap counts [REPS, W] (as paper_bench.Boot: blocks sorted, resampled within dataset)
        blocks = self.meta[["dataset", "block"]].drop_duplicates().sort_values(["dataset", "block"])
        rng = np.random.default_rng(seed)
        self.counts = np.zeros((REPS, len(self.meta)))
        for d, n in blocks.groupby("dataset").size().items():
            names = blocks[blocks.dataset == d].block.tolist()
            draws = rng.integers(0, n, (REPS, n))
            c = np.stack([np.bincount(r, minlength=n) for r in draws]).astype(float)       # [REPS, n]
            idx = {b: i for i, b in enumerate(names)}
            for wi, (wd, wb) in enumerate(zip(self.meta.dataset, self.meta.block)):
                if wd == d:
                    self.counts[:, wi] = c[:, idx[wb]]
        self.cache = {}

    def get(self, name: str):
        if name not in self.cache:
            z = np.load(score_path(self.set, name), allow_pickle=True)
            self.cache[name] = (pd.DataFrame(z["vals"], columns=z["cols"]), z["hs"].astype(np.float64), z["hn"].astype(np.float64))
        return self.cache[name]

    def pooled(self, names: list[str]):
        parts = [self.get(n) for n in names]
        return (sum(p[0] for p in parts) / len(parts), sum(p[1] for p in parts) / len(parts),
                sum(p[2] for p in parts) / len(parts))


def _w1(ha, hb, width):
    ca = np.cumsum(ha, -1) / np.maximum(ha.sum(-1, keepdims=True), 1e-12)
    cb = np.cumsum(hb, -1) / np.maximum(hb.sum(-1, keepdims=True), 1e-12)
    return np.abs(ca - cb).sum(-1) * width


def metrics(sc: Scored, frame, hs, hn, mask=None) -> dict[str, tuple[float, np.ndarray]]:
    """Point value and bootstrap replicates of every scorecard metric (``mask``: window subset)."""
    m = np.ones(len(frame), bool) if mask is None else mask
    C = sc.counts * m[None]

    def tot(col):
        v = frame[col].to_numpy() if isinstance(col, str) else col
        return float((v * m).sum()), C @ v

    def ratio(a, b, scale=1.0):
        (pa, ba), (pb, bb) = tot(a), tot(b)
        with np.errstate(invalid="ignore", divide="ignore"):
            return scale * pa / pb if pb else np.nan, scale * ba / bb

    out = {}
    for lab in H:
        out[f"ade_{lab}"] = ratio(f"ade_{lab}", f"n_{lab}")
    out["fde_8"] = ratio("fde_8", "n_8")
    out["overlap_0.2"] = ratio("c20", "n_8", 100)
    out["close_0.4"] = ratio("c40", "n_8", 100)
    out["goal_reached"] = ratio("goal_reached_n", "goal_agents", 100)
    out["frozen"] = ratio("frozen_n", "freeze_agents", 100)
    out["speed_ratio"] = ratio("spd_sim", "spd_gt")
    out["mean_speed"] = ratio("spd_sim", "spd_n")
    for name, h, g, bins in (("speed_w1", hs, sc.gt_hs, SPEED_BINS), ("nn_w1", hn, sc.gt_hn, NN_BINS)):
        width = bins[1] - bins[0]
        hm, gm = h * m[:, None], g * m[:, None]
        out[name] = (float(_w1(hm.sum(0), gm.sum(0), width)), _w1(C @ h, C @ g, width))
    for lab in ("4.8", "8"):
        out[f"spread_{lab}"] = ratio(f"spread_{lab}", f"n_{lab}")
        out[f"spread_ratio_{lab}"] = ratio(f"spread_{lab}", f"err_{lab}")
        es = frame[f"err_{lab}"].to_numpy() - 0.5 * frame[f"spread_{lab}"].to_numpy()
        out[f"energy_{lab}"] = ratio(es, f"n_{lab}")
    out["lone_ade_8"] = ratio("lone_ade", "lone_n")
    out["lone_speed_ratio"] = ratio("lone_spd_sim", "lone_spd_gt")
    out["cohesion"] = ratio("coh_sim", "coh_pairs", 100)
    out["cohesion_gap"] = ratio(frame["coh_sim"].to_numpy() - frame["coh_gt"].to_numpy(), "coh_pairs", 100)
    return out


def ci(b):
    b = np.asarray(b)[np.isfinite(b)]
    return (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))) if len(b) else (np.nan, np.nan)


METRICS = ["ade_4.8", "ade_8", "ade_12", "fde_8", "overlap_0.2", "close_0.4", "speed_ratio", "mean_speed", "speed_w1",
           "nn_w1", "goal_reached", "frozen", "lone_ade_8", "lone_speed_ratio", "spread_4.8", "spread_8", "spread_ratio_8", "energy_8", "cohesion",
           "cohesion_gap"]


REFS = ("cv", "sfm", "orca")   # one deterministic rollout each, linked from results/goal_conditioned_2026-12-03


def available(sc: Scored, run: str) -> list[str]:
    if run in REFS:
        return [run] if score_path(sc.set, run).exists() else []
    return [method(run, k) for k in SEEDS if score_path(sc.set, method(run, k)).exists()]


def cmd_table(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for set_name in args.set.split(","):
        sc = Scored(set_name)
        for run in args.runs.split(","):
            names = available(sc, run)
            if not names:
                continue
            for label, ns in [("pooled", names)] + [(f"s{re.search(r'_s(\d)$', n).group(1)}", [n]) for n in names if re.search(r'_s(\d)$', n)]:
                vals = metrics(sc, *sc.pooled(ns))
                for k in METRICS:
                    p, b = vals[k]
                    lo, hi = ci(b)
                    rows.append({"set": set_name, "run": run, "seed": label, "seeds": len(ns), "metric": k,
                                 "value": p, "ci_low": lo, "ci_high": hi})
        # replay references
        f = sc.get(available(sc, [r for r in args.runs.split(",") if r not in REFS][0])[0])[0]
        ref = {"overlap_0.2": None, "cohesion": 100 * f["coh_gt"].sum() / max(f["coh_pairs"].sum(), 1),
               "speed_ratio": 1.0, "mean_speed": f["spd_gt"].sum() / f["spd_n"].sum(), "speed_w1": 0.0, "nn_w1": 0.0,
               "spread_ratio_8": 1.0, "frozen": 0.0, "goal_reached": 100.0}
        for k, v in ref.items():
            if v is not None:
                rows.append({"set": set_name, "run": "replay", "seed": "-", "seeds": 0, "metric": k, "value": v,
                             "ci_low": np.nan, "ci_high": np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{args.name}.csv", index=False)
    (out / f"{args.name}.md").write_text(markdown(df, args.runs.split(",")))
    print((out / f"{args.name}.md").read_text())


FMT = {"ade_4.8": ("ADE 4.8 s", 3), "ade_8": ("ADE 8 s", 3), "ade_12": ("ADE 12 s", 3), "fde_8": ("FDE 8 s", 3),
       "overlap_0.2": ("overlap <0.2 m %", 1), "close_0.4": ("close <0.4 m %", 1), "speed_ratio": ("speed ratio", 3),
       "mean_speed": ("mean speed", 3), "speed_w1": ("speed W1", 3), "nn_w1": ("NN W1", 3),
       "goal_reached": ("goal %", 1), "frozen": ("frozen %", 1), "spread_4.8": ("spread 4.8 s", 3),
       "spread_8": ("spread 8 s", 3), "spread_ratio_8": ("spread/err 8 s", 3), "energy_8": ("energy 8 s", 3),
       "lone_ade_8": ("lone ADE 8 s", 3), "lone_speed_ratio": ("lone speed ratio", 3),
       "cohesion": ("group cohesion %", 1), "cohesion_gap": ("cohesion - real (pp)", 1)}


def markdown(df: pd.DataFrame, runs: list[str]) -> str:
    lines = []
    for set_name in df.set.unique():
        d = df[(df.set == set_name) & (df.seed.isin(["pooled", "-"]))]
        cols = [m for m in METRICS if m in set(d.metric)]
        lines += [f"### {set_name}", "", "| run | " + " | ".join(FMT[c][0] for c in cols) + " |",
                  "|---|" + "---|" * len(cols)]
        for run in ["replay"] + runs:
            r = d[d.run == run].set_index("metric")
            if r.empty:
                continue
            cells = []
            for c in cols:
                if c not in r.index:
                    cells.append("")
                    continue
                v, lo, hi = r.loc[c, ["value", "ci_low", "ci_high"]]
                p = FMT[c][1]
                cells.append(f"{v:.{p}f}" + ("" if np.isnan(lo) else f" [{lo:.{p}f}, {hi:.{p}f}]"))
            lines.append(f"| {run} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def cmd_compare(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for set_name in args.set.split(","):
        sc = Scored(set_name)
        for pair in args.pairs.split(","):
            a, b = split_pair(pair)
            for k in SEEDS:
                na, nb = method(a, k), method(b, k)
                if not (score_path(set_name, na).exists() and score_path(set_name, nb).exists()):
                    continue
                va, vb = metrics(sc, *sc.get(na)), metrics(sc, *sc.get(nb))
                for mt in METRICS:
                    d = va[mt][1] - vb[mt][1]
                    lo, hi = ci(d)
                    rows.append({"set": set_name, "a": a, "b": b, "seed": k, "metric": mt, "a_value": va[mt][0],
                                 "b_value": vb[mt][0], "a_minus_b": va[mt][0] - vb[mt][0], "ci_low": lo, "ci_high": hi})
    df = pd.DataFrame(rows)
    df.to_csv(args.out / f"{args.name}.csv", index=False)
    (args.out / f"{args.name}.md").write_text(paired_markdown(df))
    print(paired_markdown(df))


def claim(g: pd.DataFrame) -> str:
    if len(g) < 3:
        return "n/a"
    if (g.ci_low > 0).all():
        return "yes (+)"
    if (g.ci_high < 0).all():
        return "yes (-)"
    return "no"


def paired_markdown(df: pd.DataFrame) -> str:
    lines = []
    for (set_name, a, b), g in df.groupby(["set", "a", "b"], sort=False):
        lines += [f"### {set_name}: {a} - {b}", "", "| metric | a | b | seed 1 | seed 2 | seed 3 | claim |",
                  "|---|---|---|---|---|---|---|"]
        for mt in METRICS:
            r = g[g.metric == mt].sort_values("seed")
            if r.empty:
                continue
            p = FMT[mt][1] + (1 if FMT[mt][1] == 3 else 0)
            cells = [f"{x.a_minus_b:+.{p}f} [{x.ci_low:+.{p}f}, {x.ci_high:+.{p}f}]" for x in r.itertuples()]
            cells += [""] * (3 - len(cells))
            lines.append(f"| {FMT[mt][0]} | {r.a_value.mean():.{FMT[mt][1]}f} | {r.b_value.mean():.{FMT[mt][1]}f} | "
                         + " | ".join(cells) + f" | {claim(r)} |")
        lines.append("")
    return "\n".join(lines)


def split_pair(pair: str):
    """``a:b`` where a / b may carry the ``sp:`` prefix (e.g. ``sp:x:x``)."""
    t, out = pair.split(":"), []
    while t:
        x = t.pop(0)
        out.append(f"{x}:{t.pop(0)}" if re.fullmatch(r"(fx)?(sp\d*[msc]*)?", x) and x else x)
    a, b = out
    return a, b


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["sim", "score", "table", "compare"])
    p.add_argument("--set", default="ethucy,steps")
    p.add_argument("--runs", default="ep_rft_tsg")
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=list(SEEDS))
    p.add_argument("--rollouts", type=int, default=ROLLOUTS)
    p.add_argument("--min-rollouts", type=int, default=ROLLOUTS)
    p.add_argument("--only", default="", help="score: only these run stems")
    p.add_argument("--force", action="store_true")
    p.add_argument("--pairs", default="")
    p.add_argument("--name", default="scorecard")
    p.add_argument("--device", default="cuda" if PB.torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    {"sim": cmd_sim, "score": cmd_score, "table": cmd_table, "compare": cmd_compare}[args.stage](args)


if __name__ == "__main__":
    main()
