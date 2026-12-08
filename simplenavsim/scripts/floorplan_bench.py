"""Floor-plan study, checkpoint B (results/floorplan_2026-12-04): STREAM † trained on STEPS only, without (``nomap``) and
with (``map``) the aligned floor plan as an egocentric occupancy patch, both with and without the eval-only test-time
wall constraint (``floorplan.WallConstraint``), in closed loop on the 600 held-out STEPS windows
(``paper_bench.window_set('steps')``) and on a floor-plan obstacle probe.

Methods ``fp_<arm>[_wall]_s<k>``: checkpoint experiments/stars_ma/runs/fp_rft_<arm>_s<k> (no soft ORCA filter),
``_wall`` = the wall constraint on every executed step. 5 rollout seeds per method on STEPS, 2 on the probe.

    python simplenavsim/scripts/floorplan_bench.py sim --methods ground_truth,fp_nomap_s1,fp_map_wall_s1
    python simplenavsim/scripts/floorplan_bench.py metrics      # paper_bench metrics + wall violations + paired CIs
    python simplenavsim/scripts/floorplan_bench.py probe-select
    python simplenavsim/scripts/floorplan_bench.py probe-sim --methods fp_nomap_s1,...
    python simplenavsim/scripts/floorplan_bench.py probe-metrics
    python simplenavsim/scripts/floorplan_bench.py figures

Wall violation (``wall_rows``): an agent-step is inside a wall when its executed position, or the straight
0.4 s segment from the previous position (10 samples), touches a wall cell of the aligned plan
(``floorplan.steps_grid('wall')``, 0.1 m; primary) or a wall or single-thin-line cell (``'wall_thin'``; secondary,
the line at STEPS x ~ 0 included). Rates over the agents scored at each horizon (paper_bench rule), steps 1..H.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as PB  # noqa: E402

from baselines import floorplan as FP  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import sim as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("FP_OUT", REPO / "results/floorplan_2026-12-04"))
RUNS = Path(os.environ.get("FP_RUNS", REPO / "experiments/stars_ma/runs"))
CKPT = os.environ.get("FP_CKPT", "fp_rft_{arm}_s{k}")
ARMS = ("fp_nomap", "fp_map", "fp_nomap_wall", "fp_map_wall")
ARMS += tuple(f"{a}_wp" for a in ARMS) + tuple(f"{a}_wpf" for a in ARMS)   # model_fixes W4: waypoint goals
WALL_H = (4.8, 8.0, 12.0, 20.0)
MAXW = int(os.environ.get("FP_MAX_WINDOWS", 0)) or None   # tests only
PROBE_STEPS, PROBE_ROLLOUTS, PROBE_N, PROBE_SEED = 30, 2, 100, 20261204


def parse(method: str):
    """``fp_<arm>[_wall][_wp]_s<k>``; ``_wp`` = geodesic waypoint goals (floorplan.WaypointGoals, model_fixes W4)."""
    m = re.fullmatch(r"fp_(nomap|map)(_wall)?(_wpf?)?_s(\d)", method)
    if not m:
        raise KeyError(method)
    return m.group(1), bool(m.group(2)), int(m.group(4))


def model_of(method: str):
    m = re.fullmatch(r"(fp_[a-z_]+)_s(\d)", method)
    return (m.group(1), int(m.group(2))) if m else (method, None)


def make_fn(method: str, device: str):
    arm, wall, k = parse(method)
    fn = S.Stars(RUNS / CKPT.format(arm=arm, k=k) / "checkpoints/best.pt", device=device).with_oversample(1)
    if fn.model.decoder_recipe.get("map"):
        from baselines.walkmap import MapBank
        payload = torch.load(FP.PLAN_BANK, map_location="cpu", weights_only=False)
        fn.model.map_bank = MapBank.from_state(payload["bank"], device)
        fn.map_of = lambda w: 0
    if method.endswith(tuple(f"_wp_s{j}" for j in range(10))):
        fn = fn.with_goal_fn(FP.WaypointGoals())
    if method.endswith(tuple(f"_wpf_s{j}" for j in range(10))):   # waypoint direction at the geodesic goal distance
        fn = fn.with_goal_fn(FP.WaypointGoals(far=True))
    if wall:
        fn = fn.with_executor(FP.WallConstraint())
    return fn


def run_batch(fn, x, steps, seed):
    traj = fn(x, steps, seed=seed, dataset="steps")
    diag = None
    if isinstance(getattr(fn, "executor", None), FP.WallConstraint):
        diag = (np.stack(fn.executor.modified, 2), np.stack(fn.executor.slid, 2))     # [B, N, steps]
    return traj, diag


def simulate(fn, wins, seed):
    out, mods = {}, {}
    order = sorted(wins, key=lambda w: (w.recording, len(w.agent_ids)))
    for lo in range(0, len(order), 32):
        g = order[lo:lo + 32]
        x = S.pad(g)
        if getattr(fn, "map_of", None) is not None:
            x["map_id"] = np.array([fn.map_of(w) for w in g])
        traj, diag = run_batch(fn, x, D.MAX_STEPS, seed)
        for b, w in enumerate(g):
            n = len(w.agent_ids)
            out[w.scene_id] = np.asarray(traj[b, :n, :w.steps], np.float32)
            if diag is not None:
                mods[w.scene_id] = np.stack([diag[0][b, :n, :w.steps], diag[1][b, :n, :w.steps]])
    return out, mods


def cmd_sim(args) -> None:
    import time
    wins = PB.window_set("steps", MAXW)
    tdir, ddir = OUT / "steps/trajectories", OUT / "steps/wall_diag"
    tdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    for method in args.methods.split(","):
        seeds = [0] if method == "ground_truth" else range(args.seeds)
        fn = None
        for seed in seeds:
            path = tdir / f"{method}_r{seed}.npz"
            if path.exists():
                continue
            if method == "ground_truth":
                trajs, mods = {w.scene_id: w.future.astype(np.float32) for w in wins}, {}
            else:
                fn = fn or make_fn(method, args.device)
                t0 = time.perf_counter()
                trajs, mods = simulate(fn, wins, seed)
                print(f"{method} r{seed}: {time.perf_counter() - t0:.0f} s", flush=True)
            if mods:
                np.savez_compressed(ddir / f"{method}_r{seed}.npz", **mods)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **trajs)
            tmp.rename(path)


# ----------------------------------------------------------------------------- wall metrics


def inside_steps(g, start: np.ndarray, traj: np.ndarray) -> np.ndarray:
    """[n, T] agent-step touches an obstacle cell (position or the segment from the previous position)."""
    p = np.concatenate([start[:, None], traj], 1)
    s = np.linspace(0, 1, 11)[1:]
    pts = p[:, :-1, None] + s[None, None, :, None] * (p[:, 1:] - p[:, :-1])[:, :, None]
    return g.lookup(pts).any(-1)


def wall_rows(trajs, mods, wins, method, seed, grids) -> list[dict]:
    rows = []
    for w in wins:
        t = trajs[w.scene_id]
        base = {"method": method, "seed": seed, "scene_id": w.scene_id, "dataset": w.dataset, "recording": w.recording,
                "block": f"{w.recording}:{w.start // PB.BLOCK}", "cohort": len(w.agent_ids), "density": PB.density(len(w.agent_ids))}
        start = w.obs[:, -1]
        ins = {k: inside_steps(g, start, t) for k, g in grids.items()}
        start_in = {k: g.lookup(start) for k, g in grids.items()}
        m = mods.get(w.scene_id)
        for label, h in D.HORIZONS.items():
            if label not in WALL_H:
                continue
            sc = w.scored(h)
            if not sc.any():
                continue
            r = {**base, "horizon_s": label}
            for k in grids:
                o = ins[k][sc, :h]
                fin = np.isfinite(t[sc, :h]).all(-1)
                o = o & fin
                r.update({f"{k}_steps_n": int(o.sum()), f"{k}_step_agents": int(fin.sum()),
                          f"{k}_ever_n": int(o.any(1).sum()), f"{k}_agents": int(sc.sum()),
                          f"{k}_startin_n": int(start_in[k][sc].sum())})
            if m is not None:
                r.update({"mod_n": int(m[0][sc, :h].sum()), "slid_n": int(m[1][sc, :h].sum()), "mod_step_agents": int(sc.sum() * h)})
            rows.append(r)
    return rows


RATIO_EXTRA = {"wall_ever": ("wall_ever_n", "wall_agents"), "wall_steps": ("wall_steps_n", "wall_step_agents"),
               "wallthin_ever": ("wall_thin_ever_n", "wall_thin_agents"),
               "wallthin_steps": ("wall_thin_steps_n", "wall_thin_step_agents"),
               "modified": ("mod_n", "mod_step_agents"), "sliding": ("slid_n", "mod_step_agents")}
PB.RATIO.update(RATIO_EXTRA)
PAIRS = (("fp_map", "fp_nomap"), ("fp_nomap_wall", "fp_nomap"), ("fp_map_wall", "fp_map"), ("fp_map_wall", "fp_nomap_wall"))
PAIRS += tuple((f"{a}_wp", a) for a in ARMS[:4]) + tuple((f"{a}_wpf", a) for a in ARMS[:4]) + (("fp_map_wp", "fp_nomap_wp"), ("fp_map_wall_wp", "fp_nomap_wall_wp"))


def claim(signs):
    return ("yes (+)" if all(s == 1 for s in signs) else "yes (-)" if all(s == -1 for s in signs)
            else "incomplete" if None in signs or len(signs) < 3 else "no")


def paired_table(per, wall) -> pd.DataFrame:
    out = []
    have = {model_of(m)[0] for m in per.method.unique()}
    specs = [(per, "ade", h) for h in (4.8, 8.0, 12.0)] + [(per, c, h) for c in ("contact20", "contact40") for h in (8.0, 20.0)] + \
            [(per, "goal_reached", -1.0), (per, "frozen", -1.0)] + \
            [(wall, c, h) for c in ("wall_ever", "wall_steps", "wallthin_ever", "wallthin_steps") for h in WALL_H]
    for a, b in PAIRS:
        if a not in have or b not in have:
            continue
        for frame, metric, h in specs:
            rec, signs = {"a": a, "b": b, "metric": metric, "horizon_s": h}, []
            for k in PB.SEEDS:
                am, bm = f"{a}_s{k}", f"{b}_s{k}"
                if am not in set(frame.method) or bm not in set(frame.method):
                    signs.append(None)
                    continue
                d, lo, hi = PB.paired(frame, [am], [bm], metric, h)
                rec.update({f"s{k}": d, f"s{k}_lo": lo, f"s{k}_hi": hi})
                signs.append(None if not np.isfinite(lo) else 1 if lo > 0 else -1 if hi < 0 else 0)
            rec["claim"] = claim(signs)
            out.append(rec)
    return pd.DataFrame(out)


def level_table(per, wall) -> pd.DataFrame:
    rows = []
    methods = sorted(set(per.method))
    spec = [("ground_truth", ["ground_truth"])]
    for arm in ARMS:
        ms = [m for m in methods if model_of(m)[0] == arm]
        if ms:
            spec += [(arm, ms)] + [(m, [m]) for m in ms]
    for frame, metrics, hs in ((per, ("ade",), (4.8, 8.0, 12.0)), (per, ("contact20", "contact40"), (8.0, 20.0)),
                               (per, ("goal_reached", "frozen"), (-1.0,)),
                               (wall, ("wall_ever", "wall_steps", "wallthin_ever", "wallthin_steps", "modified", "sliding"), WALL_H)):
        boot = PB.Boot(frame[frame.method == "ground_truth"])
        for label, ms in spec:
            f = frame[frame.method.isin(ms)]
            if f.empty:
                continue
            e = PB.expected(f)
            for h in hs:
                eh = e[e.horizon_s == h]
                for metric in metrics:
                    num, den = PB.RATIO[metric]
                    if num not in eh or eh[den].sum() == 0:
                        continue
                    p, bs = PB.ratio_stats(eh, boot, metric)
                    lo, hi = PB.ci(bs)
                    rows.append({"row": label, "metric": metric, "horizon_s": h, "value": p, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def cmd_metrics(args) -> None:
    sdir = OUT / "steps"
    ns = argparse.Namespace(set="steps", max_windows=MAXW, out=sdir, reuse=None)
    PB.cmd_metrics(ns)
    wins = PB.window_set("steps", MAXW)
    grids = {"wall": FP.steps_grid("wall"), "wall_thin": FP.steps_grid("wall_thin")}
    rows = []
    for p in sorted((sdir / "trajectories").glob("*_r*.npz")):
        name, seed = re.fullmatch(r"(.+)_r(\d+)", p.stem).groups()
        with np.load(p) as f:
            trajs = {k: f[k] for k in f.files}
        dpath = sdir / "wall_diag" / p.name
        mods = dict(np.load(dpath)) if dpath.exists() else {}
        rows += wall_rows(trajs, mods, wins, name, int(seed), grids)
    wall = pd.DataFrame(rows)
    mdir = sdir / "metrics"
    wall.to_csv(mdir / "wall_per_window.csv.gz", index=False)
    per = pd.read_csv(mdir / "per_window.csv.gz")
    lv = level_table(per, wall)
    lv.to_csv(mdir / "levels.csv", index=False)
    pt = paired_table(per, wall)
    pt.to_csv(mdir / "paired.csv", index=False)
    kin = PB.kin_table(mdir, 8.0)
    kin.to_csv(mdir / "kinematics_8s.csv", index=False)
    kin20 = PB.kin_table(mdir, 20.0)
    kin20.to_csv(mdir / "kinematics_20s.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(lv[lv.row.isin(("ground_truth",) + ARMS)].pivot_table(index=["metric", "horizon_s"], columns="row", values="value").round(4))
        print(pt.round(4).to_string())


# ----------------------------------------------------------------------------- obstacle probe


def coverage_mask(g, margin: float = 1.0) -> np.ndarray:
    """Cells within ``margin`` of the visited region of the STEPS train recordings (>= 20 samples per 0.25 m)."""
    from scipy.ndimage import binary_dilation
    import floorplan_align as A
    pts, _ = A.samples(A.recordings("train"))
    ny, nx = g.obstacle.shape
    ix = np.floor((pts[:, 0] - g.x0) / g.res).astype(int)
    iy = np.floor((pts[:, 1] - g.y0) / g.res).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cnt = np.bincount(iy[ok] * nx + ix[ok], minlength=nx * ny).reshape(ny, nx)
    vis = cnt >= 5
    r = int(round(margin / g.res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return binary_dilation(vis, structure=(xx ** 2 + yy ** 2) <= r * r)


def cmd_probe_select(args) -> None:
    """Re-targeted walkability_probe rule on the plan (``steps_grid('model')``: wall or non-floor): a moving test
    pedestrian gets a goal 2.5-6 m ahead (within 90 deg of its heading) in free floor with >= 0.5 m clearance, such
    that the straight segment crosses >= 0.2 m of plan obstacle (any wall: plan walls are 0.15-0.4 m thick) whose
    crossed cells lie inside the camera coverage (+ 1 m), and a free detour of <= 2x the straight line exists.
    At most one case per window, round-robin over the crossed obstacle (2 m tile of the crossing centroid) and
    recording, up to PROBE_N cases."""
    import walkability_probe as WP
    WP.MIN_CROSS, WP.MIN_DEPTH = 0.2, 0.0
    g = FP.steps_grid("model")
    cov = coverage_mask(g)
    wins = PB.window_set("steps", MAXW)
    rng = np.random.default_rng(PROBE_SEED)
    cands = WP.candidates("steps", wins, {"steps": 0}, [g], rng)
    keep = []
    for c in cands:
        p, q = np.array([c["start_x"], c["start_y"]]), np.array([c["goal_x"], c["goal_y"]])
        t = np.linspace(0, 1, 200)
        pts = p + t[:, None] * (q - p)
        occ = g.lookup(pts)
        crossed = pts[occ]
        iy = np.floor((crossed[:, 1] - g.y0) / g.res).astype(int)
        ix = np.floor((crossed[:, 0] - g.x0) / g.res).astype(int)
        if not len(crossed) or not cov[iy, ix].all():
            continue
        cen = np.floor(crossed.mean(0) / 2.0).astype(int) * 2
        c["obstacle"] = f"tile{cen[0]}_{cen[1]}"
        keep.append(c)
    pick = WP.spread(keep, PROBE_N, rng)
    cases = pd.DataFrame(pick)
    cases.insert(0, "case", [f"steps-{k:03d}" for k in range(len(cases))])
    cases["map_id"] = 0
    pdir = OUT / "probe"
    pdir.mkdir(parents=True, exist_ok=True)
    cases.to_csv(pdir / "cases.csv", index=False)
    summary = {"windows": len(wins), "candidates_any_obstacle": len(cands), "candidates_in_coverage": len(keep),
               "selected": len(cases), "obstacles": cases.obstacle.value_counts().to_dict(),
               "rule": {"seed": PROBE_SEED, "min_cross": WP.MIN_CROSS, "min_depth": WP.MIN_DEPTH, "dist": WP.DIST,
                        "goal_clear": WP.GOAL_CLEAR, "max_detour": WP.MAX_DETOUR, "min_speed": WP.MIN_SPEED}}
    (pdir / "selection.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def cmd_probe_sim(args) -> None:
    import walkability_probe as WP
    pdir = OUT / "probe"
    cases = pd.read_csv(pdir / "cases.csv")
    wins = WP.case_windows(cases)
    tdir = pdir / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    for method in args.methods.split(","):
        fn = None
        for seed in range(PROBE_ROLLOUTS):
            path = tdir / f"{method}_r{seed}.npz"
            if path.exists():
                continue
            fn = fn or make_fn(method, args.device)
            res = {}
            for lo in range(0, len(cases), 32):
                part = cases.iloc[lo:lo + 32]
                x = WP.case_inputs(part, wins)
                if getattr(fn, "map_of", None) is None:
                    x.pop("map_id", None)
                traj, diag = run_batch(fn, x, PROBE_STEPS, seed)
                for b, (_, c) in enumerate(part.iterrows()):
                    n = len(wins[c["scene_id"]].agent_ids)
                    res[c["case"]] = np.asarray(traj[b, :n], np.float32)
                    if diag is not None:
                        res[c["case"] + "|slid"] = diag[1][b, :n]
                        res[c["case"] + "|mod"] = diag[0][b, :n]
            np.savez_compressed(path, **res)
            print(f"{method} r{seed}: done", flush=True)


PROBE_METRICS = ("enters_wall", "enters_obstacle", "reached", "detour", "min_clearance", "time_sliding", "time_modified")


def cmd_probe_metrics(args) -> None:
    import walkability_probe as WP
    pdir = OUT / "probe"
    cases = pd.read_csv(pdir / "cases.csv")
    gw, gm = FP.steps_grid("wall"), FP.steps_grid("model")
    info_w = WP.MapInfo(gw)
    rows = []
    for p in sorted((pdir / "trajectories").glob("*_r*.npz")):
        method, r = re.fullmatch(r"(.+)_r(\d+)", p.stem).groups()
        row, k = model_of(method)
        f = np.load(p)
        for _, c in cases.iterrows():
            i = int(c["agent"])
            t = f[c["case"]][i]
            start, goal = np.array([c["start_x"], c["start_y"]]), np.array([c["goal_x"], c["goal_y"]])
            m = WP.case_metrics(info_w, start, goal, t)
            dense = WP.densify_path(np.concatenate([start[None], t]))
            slid = f[c["case"] + "|slid"][i].sum() * WP.DT if c["case"] + "|slid" in f.files else 0.0
            mod = f[c["case"] + "|mod"][i].sum() * WP.DT if c["case"] + "|mod" in f.files else 0.0
            rows.append({"case": c["case"], "row": row, "seed": k, "rollout": int(r), "enters_wall": m["enters"],
                         "enters_obstacle": float(gm.lookup(dense).any()), "reached": m["reached"], "detour": m["detour"],
                         "min_clearance": m["min_clearance"], "time_sliding": float(slid), "time_modified": float(mod)})
    per = pd.DataFrame(rows)
    per.to_csv(pdir / "per_case.csv", index=False)
    rng = np.random.default_rng(0)
    mean = per.groupby(["row", "seed", "case"])[list(PROBE_METRICS)].mean().reset_index()
    lv = []
    for row, g in mean.groupby("row"):
        sc = g.groupby("case")[list(PROBE_METRICS)].mean()
        for metric in PROBE_METRICS:
            mu, lo, hi = WP.boot_ci(sc[metric].to_numpy(), rng)
            lv.append({"row": row, "metric": metric, "mean": mu, "lo": lo, "hi": hi, "n": int(sc[metric].notna().sum()),
                       **{f"s{k}": float(g[g.seed == k][metric].mean()) for k in PB.SEEDS if (g.seed == k).any()}})
    pd.DataFrame(lv).to_csv(pdir / "levels.csv", index=False)
    pairs = []
    for a, b in PAIRS:
        for metric in PROBE_METRICS:
            rec, signs = {"a": a, "b": b, "metric": metric}, []
            for k in PB.SEEDS:
                A = mean[(mean.row == a) & (mean.seed == k)].set_index("case")[metric]
                B = mean[(mean.row == b) & (mean.seed == k)].set_index("case")[metric]
                if not len(A) or not len(B):
                    signs.append(None)
                    continue
                d = (A - B).dropna()
                mu, lo, hi = WP.boot_ci(d.to_numpy(), rng)
                rec.update({f"s{k}": mu, f"s{k}_lo": lo, f"s{k}_hi": hi, f"s{k}_n": len(d)})
                signs.append(None if not np.isfinite(lo) else 1 if lo > 0 else -1 if hi < 0 else 0)
            rec["claim"] = claim(signs)
            pairs.append(rec)
    pd.DataFrame(pairs).to_csv(pdir / "paired.csv", index=False)
    with pd.option_context("display.width", 250):
        print(pd.DataFrame(lv).round(3).to_string())
        print(pd.DataFrame(pairs).round(3).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sim", "metrics", "probe-select", "probe-sim", "probe-metrics", "figures"])
    ap.add_argument("--methods", default="")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.stage == "figures":
        import floorplan_results_figs as F
        F.main()
        return
    {"sim": cmd_sim, "metrics": cmd_metrics, "probe-select": cmd_probe_select, "probe-sim": cmd_probe_sim,
     "probe-metrics": cmd_probe_metrics}[args.stage](args)


if __name__ == "__main__":
    main()
