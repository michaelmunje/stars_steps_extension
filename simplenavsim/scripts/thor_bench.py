"""THÖR-MAGNI closed-loop benchmark (results/thor_magni_2026-12-09): pedestrian responses to a replayed moving robot.

Window sets (``simplenavsim.realism.thor.window_set``): ``moving_all`` (every scenario-3 recording: teleoperated robot
driving among the participants), ``moving_test`` (held-out day 180522), ``stationary_all`` (scenarios 1-2, parked robot),
``hri_all`` (scenarios 4-5, the robot approaches and talks to participants). Every window simulates its cohort for 8 s.

Methods: ``ground_truth``, ``cv``, ``sfm``, ``orca`` (ETH/UCY-calibrated; robot = their non-responding robot of radius
``thor.ROBOT_RADIUS``), ``sfm_blind`` / ``orca_blind`` (robot ignored), ``stream_v2_s<k>`` (STREAM † v2,
ep_rft_tsg_v2_s<k>), ``stream_goal_s<k>`` (STREAM †, ep_rft_tsg_s<k>), suffixes ``_blind`` (robot left out of the graph),
``_mirror`` (robot path point-reflected through the crowd centroid), ``_shift`` (robot path from the same recording
120 s later), ``run_<name>[_ctl]_s<k>`` (fine-tuned runs). Rollout seeds 0..4 for STREAM. Method names are lower-case.

    python simplenavsim/scripts/thor_bench.py sim --set moving_all --methods cv,sfm,orca,ground_truth
    python simplenavsim/scripts/thor_bench.py metrics --set moving_all
    python simplenavsim/scripts/thor_bench.py stats --set moving_all
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "simplenavsim/scripts"))
import paper_bench as PB  # noqa: E402  (calibration, checkpoint paths)

from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import thor as P  # noqa: E402
from simplenavsim.realism import sim as S  # noqa: E402

TRAJ = REPO / "experiments/thor"
RESULTS = REPO / "results/thor_magni_2026-12-09"
RUNS = REPO / "experiments/stars_ma/runs"
BLOCK, REPS = 50, 2000
OVERLAP = 0.7            # pedestrian (0.2 m) + robot (0.5 m) radius: centre distance below this = overlap
NEAR = (2.0, 3.0)        # "near" slices: real minimum centre distance to the robot within the horizon < 2 / 3 m
SEEDS = (1, 2, 3)
BASE = {"stream_v2": "ep_rft_tsg_v2_s{k}", "stream_goal": "ep_rft_tsg_s{k}", "stream_nogoal": "ep_rft_ts_s{k}"}
CTL = r"(_blind|_mirror|_shift)?"


def parse(method: str):
    """(kind, checkpoint run or None, sees robot)"""
    assert method == method.lower(), "method names are lower-case"
    mode = lambda g: {"_mirror": "mirror", "_shift": "shift"}.get(g, not g)
    m = re.fullmatch(r"(stream_v2|stream_goal|stream_nogoal)" + CTL + r"_s(\d)", method)
    if m:
        return "stream", BASE[m.group(1)].format(k=m.group(3)), mode(m.group(2))
    m = re.fullmatch(r"run_(.+?)" + CTL + r"_s(\d)", method)
    if m:
        return "stream", f"{m.group(1)}_s{m.group(3)}", mode(m.group(2))
    m = re.fullmatch(r"(sfm|orca)(_blind)?", method)
    if m:
        return m.group(1), None, not m.group(2)
    return method, None, False


def make_sim(method: str, device: str, robot_set: bool):
    cal = PB.calibration()
    sfm_p, (orca_p, orca_r) = S.calibrated(cal["sfm"], "sfm"), S.calibrated(cal["orca"], "orca")
    kind, run, sees = parse(method)
    if kind == "cv":
        return lambda x, n, seed, path: S.cv(x, n), False
    if kind == "sfm":
        if sees:
            return lambda x, n, seed, path: P.sfm_robot(x, n, path, sfm_p), True
        return lambda x, n, seed, path: S.sfm(x, n, params=sfm_p), False
    if kind == "orca":
        if sees:
            return lambda x, n, seed, path: P.orca_robot(x, n, path, orca_p, orca_r), True
        return lambda x, n, seed, path: S.orca(x, n, params=orca_p, radius=orca_r), False
    if kind == "stream":
        model = S.Stars(RUNS / run / "checkpoints/best.pt", device=device).with_oversample(1)
        if sees:
            return lambda x, n, seed, path: P.stars_replay(model, x, n, seed, path), sees
        return lambda x, n, seed, path: model(x, n, seed=seed), False
    raise KeyError(method)


def simulate(fn, with_robot: bool, wins, seed: int) -> dict:
    out = {}
    order = sorted(wins, key=lambda w: (w.recording, len(w.agent_ids)))
    for i in range(0, len(order), 64):
        g = order[i:i + 64]
        x, path = P.pad(g, with_robot)
        traj = np.asarray(fn(x, P.STEPS, seed, path))
        if with_robot:
            traj = traj[:, 1:]
        for b, w in enumerate(g):
            out[w.scene_id] = np.asarray(traj[b, :len(w.agent_ids), :P.STEPS], np.float32)
    return out


def stochastic(method: str) -> bool:
    return parse(method)[0] == "stream"


def cmd_sim(args) -> None:
    wins = P.window_set(args.set, args.max_windows)
    tdir = TRAJ / args.set / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    robot_set = True
    for method in args.methods.split(","):
        seeds = range(args.seeds) if stochastic(method) else [0]
        fn = None
        for seed in seeds:
            path = tdir / f"{method}_r{seed}.npz"
            if path.exists():
                continue
            if method == "ground_truth":
                trajs = {w.scene_id: w.future.astype(np.float32) for w in wins}
            else:
                fn = fn or make_sim(method, args.device, robot_set)
                start = time.perf_counter()
                trajs = simulate(fn[0], fn[1], wins, seed)
                print(f"{method} r{seed}: {time.perf_counter() - start:.0f} s", flush=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **trajs)
            tmp.rename(path)


def cmd_metrics(args) -> None:
    wins = P.window_set(args.set, args.max_windows)
    SPLIT.update(P.splits()["recordings"])
    tdir, mdir = TRAJ / args.set / "trajectories", RESULTS / args.set
    mdir.mkdir(parents=True, exist_ok=True)
    out = mdir / "per_agent.parquet"
    old = pd.read_parquet(out) if out.exists() and not args.rescore else None
    rows = []
    done = set() if old is None else set(zip(old.method, old.seed))
    for p in sorted(tdir.glob("*_r*.npz")):
        method, seed = re.fullmatch(r"(.+)_r(\d+)", p.stem).groups()
        if (method, int(seed)) in done:
            continue
        with np.load(p) as f:
            trajs = {k: f[k] for k in f.files}
        for w in wins:
            for r in P.agent_rows(trajs[w.scene_id], w):
                rows.append({"method": method, "seed": int(seed), "scene_id": w.scene_id, "recording": w.recording,
                             "kind": w.meta["kind"], "split": SPLIT[w.recording], "cohort": len(w.agent_ids), "block": f"{w.recording}:{w.start // BLOCK}", **r})
        print(method, seed, flush=True)
    frame = pd.DataFrame(rows)
    if old is not None:
        frame = pd.concat([old, frame], ignore_index=True)
    frame.to_parquet(out, index=False)
    counts = frame[frame.method == "ground_truth"].groupby(["horizon", "scenario", "robot_moving", "label"]).size().rename("agents")
    counts.reset_index().to_csv(mdir / "counts.csv", index=False)
    pd.DataFrame([{"set": args.set, "windows": len(wins), "cohort_agents": int(sum(len(w.agent_ids) for w in wins))}]) \
        .to_csv(mdir / "windows.csv", index=False)


# ----------------------------------------------------------------------------- statistics


def model_of(method: str):
    m = re.fullmatch(r"(.+)_s(\d)", method)
    return (m.group(1), int(m.group(2))) if m and stochastic(method) else (method, None)


def derive(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    f["lat_err"] = (f.lat_pred - f.lat_real).abs()
    if "clr_pred" in f:
        f["clr_err"] = (f.clr_pred - f.clr_real).abs()
        f["overlap"] = (f.clr_pred < OVERLAP).astype(float)
        f["overlap_real"] = (f.clr_real < OVERLAP).astype(float)
        f["near2"], f["near3"] = f.clr_real < NEAR[0], f.clr_real < NEAR[1]
    return f


METRICS = ["ade", "fde", "lat_pred", "lat_real", "lat_err", "clr_pred", "clr_real", "clr_err", "overlap", "overlap_real"]
KEY = ["scene_id", "recording", "kind", "split", "scenario", "robot_moving", "cohort", "block", "horizon", "agent", "label"]
SPLIT: dict = {}


def expected(f: pd.DataFrame) -> pd.DataFrame:
    """Per-agent expectation over rollout seeds (and model seeds when several methods are pooled)."""
    cols = [c for c in METRICS if c in f]
    keys = KEY + (["near2", "near3"] if "near2" in f else [])
    return f.groupby(keys, as_index=False, dropna=False)[cols].mean()


class Boot:
    """Block bootstrap: blocks of 50 steps of one recording, resampled within each recording (stratum)."""

    def __init__(self, gt: pd.DataFrame, seed: int = 0):
        self.blocks = gt[["recording", "block"]].drop_duplicates().sort_values(["recording", "block"])
        rng = np.random.default_rng(seed)
        self.draws = {r: rng.integers(0, n, (REPS, n)) for r, n in self.blocks.groupby("recording").size().items()}

    def mean(self, f: pd.DataFrame, col: str):
        """Point mean and bootstrap means [REPS] of per-agent ``col`` over agents in resampled blocks."""
        num, den = 0.0, 0.0
        bnum, bden = np.zeros(REPS), np.zeros(REPS)
        for r, idx in self.draws.items():
            names = self.blocks[self.blocks.recording == r].block.tolist()
            g = f[f.recording == r].groupby("block")[col].agg(["sum", "count"]).reindex(names, fill_value=0).to_numpy()
            num, den = num + g[:, 0].sum(), den + g[:, 1].sum()
            bnum += g[idx, 0].sum(1)
            bden += g[idx, 1].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (num / den if den else np.nan), bnum / bden


def ci(x):
    x = np.asarray(x)[np.isfinite(x)]
    return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))) if len(x) else (np.nan, np.nan)


def slices(f: pd.DataFrame):
    """Slices (yielded even when empty, so paired slices stay aligned). lone = the only pedestrian of its window;
    multi = 2+; moving = the robot moved > 1 m over the window; near2 / near3 = real min centre distance < 2 / 3 m."""
    m = f[f.cohort >= 2]
    yield "all", f
    yield "lone", f[f.cohort == 1]
    yield "multi", m
    yield "multi/moving", m[m.robot_moving]
    yield "multi/still", m[~m.robot_moving]
    yield "multi/near3", m[m.near3]
    yield "multi/near2", m[m.near2]
    yield "multi/moving/near3", m[m.robot_moving & m.near3]
    yield "multi/moving/near2", m[m.robot_moving & m.near2]
    yield "lone/near3", f[(f.cohort == 1) & f.near3]
    for sc in ("sc3a", "sc3b"):
        yield f"multi/{sc}", m[m.scenario == sc]
    yield "multi/test", m[m.split == "test"]
    yield "multi/test/near3", m[(m.split == "test") & m.near3]


def rows_spec(methods):
    spec = []
    for m in ["ground_truth", "cv", "sfm", "orca", "sfm_blind", "orca_blind"]:
        if m in methods:
            spec.append((m, [m]))
    models = sorted({model_of(m)[0] for m in methods if model_of(m)[1] is not None})
    for v in models:
        ms = sorted(m for m in methods if model_of(m)[0] == v)
        spec.append((v, ms))
        spec += [(f"{v}_s{model_of(m)[1]}", [m]) for m in ms]
    return spec


def cmd_stats(args) -> None:
    mdir = RESULTS / args.set
    per = derive(pd.read_parquet(mdir / "per_agent.parquet"))
    boot = Boot(per[per.method == "ground_truth"])
    metrics = [c for c in METRICS if c in per]
    exp = {label: expected(per[per.method.isin(ms)]) for label, ms in rows_spec(sorted(per.method.unique()))}
    out = []
    for label, e in exp.items():
        for h in (12, 20):
            for sl, f in slices(e[e.horizon == h]):
                for col in metrics:
                    p, b = boot.mean(f, col)
                    lo, hi = ci(b)
                    out.append({"row": label, "horizon_s": h * D.DT, "slice": sl, "metric": col, "value": p,
                                "ci_low": lo, "ci_high": hi, "agents": len(f)})
    pd.DataFrame(out).to_csv(mdir / "stats.csv", index=False)
    pairs = [(a, b) for a, b in PAIRS if a in exp and b in exp] + [(a, b) for a, b in args.pairs]
    res = []
    for a, b in pairs:
        for k in SEEDS:
            ka, kb = (f"{a}_s{k}" if f"{a}_s{k}" in exp else a), (f"{b}_s{k}" if f"{b}_s{k}" in exp else b)
            if ka not in exp or kb not in exp or (ka == a and kb == b and k > 1):
                continue
            for h in (12, 20):
                ea, eb = exp[ka][exp[ka].horizon == h], exp[kb][exp[kb].horizon == h]
                for (sl, fa), (_, fb) in zip(slices(ea), slices(eb)):
                    for col in [c for c in ("ade", "fde", "clr_err", "lat_err", "clr_pred", "lat_pred", "overlap") if c in metrics]:
                        pa, ba = boot.mean(fa, col)
                        pb, bb = boot.mean(fb, col)
                        lo, hi = ci(ba - bb)
                        res.append({"a": a, "b": b, "model_seed": k if ka != a or kb != b else None, "horizon_s": h * D.DT,
                                    "slice": sl, "metric": col, "a_minus_b": pa - pb, "ci_low": lo, "ci_high": hi,
                                    "agents": len(fa)})
    pd.DataFrame(res).to_csv(mdir / "paired.csv", index=False)
    st = pd.DataFrame(out)
    print(st[(st.slice == "all") & (st.metric == "ade")].pivot(index="row", columns="horizon_s", values="value").round(3))


PAIRS = [(f"{v}", f"{v}_{c}") for v in ("stream_v2", "stream_goal") for c in ("blind", "mirror", "shift")] + \
        [(f"{v}_{c}", f"{v}_blind") for v in ("stream_v2", "stream_goal") for c in ("mirror", "shift")] + \
        [("sfm", "sfm_blind"), ("orca", "orca_blind"), ("sfm", "cv"), ("orca", "cv"),
         ("stream_v2", "stream_goal"), ("stream_v2", "sfm"), ("stream_v2", "orca"), ("stream_v2", "cv"),
         ("stream_goal", "sfm"), ("stream_goal", "orca"), ("stream_goal", "cv")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["sim", "metrics", "stats"])
    p.add_argument("--set", default="moving_all")
    p.add_argument("--methods", default="")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-windows", type=int)
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--pairs", type=lambda s: [tuple(x.split(":")) for x in s.split(",")], default=[],
                   help="stats: extra a:b pairs (model names without _s<k>)")
    args = p.parse_args(argv)
    {"sim": cmd_sim, "metrics": cmd_metrics, "stats": cmd_stats}[args.stage](args)


if __name__ == "__main__":
    main()
