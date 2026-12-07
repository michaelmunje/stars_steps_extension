"""Long atrium episodes (D5, docs/results/long_episodes_2026-12-07): STREAM-dagger (all data), the floor-plan
STREAM (STEPS only) and its no-map control vs. SFM / ORCA over 4.8-minute episodes with entry / exit spawning,
compared with the held-out STEPS recordings through per-minute crowd statistics.

  python simplenavsim/scripts/long_episodes.py sim --mode recorded --models sfm,orca,stream_s1 --seeds 0,1,2
  python simplenavsim/scripts/long_episodes.py stats
  python simplenavsim/scripts/long_episodes.py report
  python simplenavsim/scripts/long_episodes.py figures
  python simplenavsim/scripts/long_episodes.py robot          # v4 planner smoke runs in atrium scenes

Episodes: every non-overlapping 288 s window of the 20 STEPS test recordings (35 windows). ``recorded`` replays
each window's entries (recorded spawn, first 3.2 s, goal = track end); ``synthetic`` draws Poisson arrivals of
re-timed training tracks at the window's own arrival rate (spawn seed = rollout seed). The robot is absent.
Outputs (git-ignored, large): runs/long_episodes/out/{scenes_*.npz, <mode>__<model>__s<seed>.npz, stats/*}.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from simplenavsim.core.rollout import rollout                        # noqa: E402
from simplenavsim.core.scenarios import collate                      # noqa: E402
from simplenavsim.environments.lightweight.env import LightweightEnv  # noqa: E402
from simplenavsim.longsim import atrium as A                         # noqa: E402
from simplenavsim.longsim import crowds as C                         # noqa: E402
from simplenavsim.longsim import stats as S                          # noqa: E402

OUT = Path(os.environ.get("LONG_EP_OUT", ROOT / "runs/long_episodes/out"))
RESULTS = ROOT / "docs/results/long_episodes_2026-12-07"
DURATION, DT, SUB = float(os.environ.get("LONG_EP_DURATION", 288.0)), 0.1, 4   # env overrides: smoke tests only
STOCHASTIC = ("stream_s", "stream_map_s", "stream_nomap_s", "stream_nogoal_s")
MODELS = ["replay", "sfm", "orca"] + [f"{b}{k}" for b in ("stream_s", "stream_map_s", "stream_nomap_s") for k in (1, 2, 3)]


def deterministic(model: str) -> bool:
    return not model.startswith(STOCHASTIC)


def windows():
    return A.recording_windows("test", DURATION)


def scenes(mode: str, seed: int):
    out = []
    for i, (rec, t0) in enumerate(windows()):
        rng = np.random.default_rng([seed, i])
        if mode == "recorded":
            out.append(A.atrium_scenario(rng, name=f"atrium-rec-{rec}-{t0:.1f}", seed=i, dt=DT, duration=DURATION,
                                         split="test", mode="recorded", recording=rec, t0=t0))
        else:
            refs, valids = A.recorded_pedestrians(rec, "test", t0, DURATION, DT)
            present = sum(bool(v[0]) for v in valids)
            rate = (len(refs) - present) / DURATION
            out.append(A.atrium_scenario(rng, name=f"atrium-syn{seed}-{rec}-{t0:.1f}", seed=i, dt=DT,
                                         duration=DURATION, split="test", mode="synthetic", rate=max(rate, 1e-3)))
    return out


def scene_file(mode: str, seed: int) -> Path:
    return OUT / (f"scenes_recorded.npz" if mode == "recorded" else f"scenes_synthetic_s{seed}.npz")


def save_scenes(mode: str, seed: int, sc) -> None:
    path = scene_file(mode, seed)
    if path.exists():
        return
    P = max(len(s.ped_radius) for s in sc)
    B, T = len(sc), int(round(DURATION / DT)) // SUB + 1
    ref = np.zeros((B, P, T, 2), np.float32)
    valid = np.zeros((B, P, T), bool)
    goal, start = np.zeros((B, P, 2), np.float32), np.zeros((B, P, 2), np.float32)
    for b, s in enumerate(sc):
        p = len(s.ped_radius)
        ref[b, :p] = s.ped_ref[:, ::SUB]
        valid[b, :p] = s.ped_valid[:, ::SUB]
        for i in range(p):
            idx = np.flatnonzero(s.ped_valid[i])
            start[b, i], goal[b, i] = s.ped_ref[i, idx[0]], s.ped_ref[i, idx[-1]]
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, ref=ref, valid=valid, goal=goal, start=start, names=np.array([s.name for s in sc]),
                        recording=np.array([s.meta.get("recording", "") for s in sc]),
                        rate=np.array([s.meta.get("rate", np.nan) for s in sc]),
                        npeds=np.array([len(s.ped_radius) for s in sc]),
                        robot_start=np.stack([s.robot_start for s in sc]), robot_goal=np.stack([s.robot_goal for s in sc]))
    os.replace(tmp, path)


def run_file(mode: str, model: str, seed: int) -> Path:
    return OUT / f"{mode}__{model}__s{seed}.npz"


def cmd_sim(args):
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    for seed in [int(s) for s in args.seeds.split(",")]:
        todo = [m for m in args.models.split(",")
                if not run_file(args.mode, m, seed).exists()
                and not (args.mode == "recorded" and deterministic(m) and seed != 0)]
        if not todo:
            continue
        t = time.time()
        sc = scenes(args.mode, seed)
        save_scenes(args.mode, seed, sc)
        batch = collate(sc, device)
        print(f"[{args.mode} s{seed}] scenes {len(sc)} P={batch.ped_ref.shape[1]} K={batch.steps} "
              f"S={batch.segments.shape[1]} ({time.time() - t:.0f} s)", flush=True)
        for model in todo:
            t = time.time()
            aware = os.environ.get("LONG_EP_ROBOT_AWARE", "1") != "0"     # robot absent here: no effect either way
            env = LightweightEnv(C.make_crowd(model, device, seed=seed, robot_aware=aware))
            torch.manual_seed(seed)
            run = rollout(env, batch, None, None, robot_present=False)
            pos = run.ped_pos[:, :, ::SUB].float().cpu().numpy()
            active = run.ped_active[:, :, ::SUB].cpu().numpy()
            path = run_file(args.mode, model, seed)
            tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, pos=np.where(active[..., None], pos, 0).astype(np.float32), active=active)
            os.replace(tmp, path)
            print(f"  {model} s{seed}: {time.time() - t:.0f} s", flush=True)
            del env, run
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- statistics

SCALARS = ("density", "density_cov", "overlap_050", "overlap_030", "wall", "offfloor", "stationary",
           "standing_group", "stalled")


def _stats_job(job):
    mode, model, seed, path = job
    import pandas as pd
    real = np.load(scene_file("recorded", 0))
    sc = np.load(scene_file(mode, seed)) if mode != "recorded" else real
    if model == "real":
        pos, active = real["ref"], np.stack([S.fill_presence(v) for v in real["valid"]])
    else:
        z = np.load(path)
        pos, active = z["pos"], z["active"]
    grids = (A.obstacle_grid("wall"), A.obstacle_grid("model"))
    real_active = np.stack([S.fill_presence(v) for v in real["valid"]])
    rows, eps = [], []
    cache = _real_cache()
    for b in range(pos.shape[0]):
        n = int(sc["npeds"][b])
        paired = mode == "recorded" and model != "real"
        st = S.episode_stats(pos[b, :n], active[b, :n], sc["goal"][b, :n], sc["start"][b, :n], grids=grids,
                             real_pos=real["ref"][b, :n] if paired else None,
                             real_active=real_active[b, :n] if paired else None)
        rs = cache[b]
        start_row = len(rows)
        for m, r in zip(st["minutes"], rs["minutes"]):
            row = {"mode": mode, "model": model, "seed": seed, "window": b, "recording": str(real["recording"][b]),
                   "minute": m["minute"], **{k: m[k] for k in SCALARS},
                   "real_density": r["density"], "real_stationary": r["stationary"],
                   "speed_mean": float(np.mean(m["speed"])) if len(m["speed"]) else np.nan,
                   "w1_speed": S.w1(m["speed"], r["speed"]), "w1_nn": S.w1(m["nn"], r["nn"]),
                   "js_occupancy": S.js_distance(m["occupancy"], r["occupancy"]) if m["occupancy"].sum() and r["occupancy"].sum() else np.nan}
            rows.append(row)
        ep = {"mode": mode, "model": model, "seed": seed, "window": b, "recording": str(real["recording"][b]),
              "agents": st["agents"], "dwell_mean": float(np.mean(st["dwell"])) if len(st["dwell"]) else np.nan,
              "dwell_median": float(np.median(st["dwell"])) if len(st["dwell"]) else np.nan,
              "dwell_long": float(np.mean(st["dwell"] >= 30.0)) if len(st["dwell"]) else np.nan,
              "w1_dwell": S.w1(st["dwell"], rs["dwell"]),
              "stall_mean": float(np.mean(st["stall"])) if len(st["stall"]) else 0.0,
              "walkers": st["walkers"], "frozen": st["frozen"],
              # change in density from the first to the last minute, minus the recording's change
              "density_drift": rows[-1]["density"] - rows[start_row]["density"] - (rs["minutes"][-1]["density"] - rs["minutes"][0]["density"])}
        if "exit_walkers" in st:
            ep.update({k: st[k] for k in ("exit_walkers", "exit_timeout", "exit_arrived", "standing_agents",
                                          "standing_kept_num", "standing_kept_den")})
            ep["lifetime_ratio_median"] = float(np.median(st["lifetime_ratio"])) if len(st["lifetime_ratio"]) else np.nan
            for s in (30, 60, 120):
                v = st[f"standing_drift_{s}"]
                ep[f"standing_drift_{s}_sum"], ep[f"standing_drift_{s}_n"] = float(v.sum()), len(v)
        eps.append(ep)
    return pd.DataFrame(rows), pd.DataFrame(eps)


_REAL = None


def _real_cache():
    global _REAL
    if _REAL is None:
        real = np.load(scene_file("recorded", 0))
        grids = (A.obstacle_grid("wall"), A.obstacle_grid("model"))
        _REAL = []
        for b in range(real["ref"].shape[0]):
            n = int(real["npeds"][b])
            va = S.fill_presence(real["valid"][b, :n])
            _REAL.append(S.episode_stats(real["ref"][b, :n], va, real["goal"][b, :n], real["start"][b, :n], grids=grids))
    return _REAL


def cmd_stats(args):
    import multiprocessing as mp
    import pandas as pd
    jobs = [("recorded", "real", 0, None)]
    for path in sorted(OUT.glob("*__*__s*.npz")):
        mode, model, seed = path.stem.split("__")
        jobs.append((mode, model, int(seed[1:]), path))
    (OUT / "stats").mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        res = pool.map(_stats_job, jobs, chunksize=1)
    pd.concat([r[0] for r in res]).to_csv(OUT / "stats/minutes.csv.gz", index=False)
    pd.concat([r[1] for r in res]).to_csv(OUT / "stats/episodes.csv.gz", index=False)
    print("stats:", len(jobs), "runs")


# ----------------------------------------------------------------------------- report

def cluster_boot(df, value, groups="recording", n=2000, seed=0, stat=np.mean):
    """Mean of per-window ``value`` (first averaged over seeds) with a 95 % bootstrap CI over recordings."""
    rng = np.random.default_rng(seed)
    per = df.groupby(["recording", "window"])[value].mean().dropna().reset_index()
    recs = per[groups].unique()
    by = {r: per.loc[per[groups] == r, value].to_numpy() for r in recs}
    est = stat(per[value].to_numpy())
    boots = []
    for _ in range(n):
        pick = rng.choice(recs, len(recs))
        boots.append(stat(np.concatenate([by[r] for r in pick])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, lo, hi


def paired_boot(a, b, value, n=2000, seed=0):
    """Mean difference a - b of per-window values (each averaged over its seeds), 95 % CI over recordings."""
    pa = a.groupby(["recording", "window"])[value].mean()
    pb = b.groupby(["recording", "window"])[value].mean()
    d = (pa - pb).dropna().reset_index()
    d.columns = ["recording", "window", "d"]
    return cluster_boot(d, "d", n=n, seed=seed)


def cmd_report(args):
    import pandas as pd
    mins = pd.read_csv(OUT / "stats/minutes.csv.gz")
    eps = pd.read_csv(OUT / "stats/episodes.csv.gz")
    RESULTS.mkdir(parents=True, exist_ok=True)
    tables = RESULTS / "tables"
    tables.mkdir(exist_ok=True)
    # per-minute levels, models pooled over seeds, CI over recordings
    rows = []
    group = lambda m: m.rsplit("_s", 1)[0] if m.startswith(STOCHASTIC) else m
    mins["family"] = mins.model.map(group)
    eps["family"] = eps.model.map(group)
    metrics = list(SCALARS) + ["speed_mean", "w1_speed", "w1_nn", "js_occupancy"]
    for (mode, fam), g in mins.groupby(["mode", "family"]):
        for minute, gm in g.groupby("minute"):
            for v in metrics:
                est, lo, hi = cluster_boot(gm, v)
                rows.append({"mode": mode, "model": fam, "minute": minute, "metric": v, "value": est, "lo": lo, "hi": hi})
        for v in metrics:   # whole episode: mean over minutes per window
            w = g.groupby(["recording", "window", "seed"])[v].mean().reset_index()
            est, lo, hi = cluster_boot(w, v)
            rows.append({"mode": mode, "model": fam, "minute": "all", "metric": v, "value": est, "lo": lo, "hi": hi})
    levels = pd.DataFrame(rows)
    levels.to_csv(tables / "minute_levels.csv", index=False)
    # per training seed (claim rule: same sign in all 3 seeds)
    rows = []
    for (mode, model), g in mins.groupby(["mode", "model"]):
        for v in metrics:
            w = g.groupby(["recording", "window"])[v].mean().reset_index()
            est, lo, hi = cluster_boot(w, v)
            rows.append({"mode": mode, "model": model, "metric": v, "value": est, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(tables / "per_seed_levels.csv", index=False)
    # episode-level
    rows = []
    epm = ["dwell_mean", "dwell_median", "dwell_long", "w1_dwell", "density_drift", "agents", "stall_mean"]
    for (mode, fam), g in eps.groupby(["mode", "family"]):
        for v in epm:
            est, lo, hi = cluster_boot(g, v)
            rows.append({"mode": mode, "model": fam, "metric": v, "value": est, "lo": lo, "hi": hi})
        est, lo, hi = _ratio_boot(g, "frozen", "walkers")
        rows.append({"mode": mode, "model": fam, "metric": "frozen_share", "value": est, "lo": lo, "hi": hi})
        if "exit_walkers" in g and g.exit_walkers.notna().any() and fam != "real":
            for num, den, name in (("exit_timeout", "exit_walkers", "exit_timeout_share"),
                                   ("exit_arrived", "exit_walkers", "exit_arrived_share"),
                                   ("standing_kept_num", "standing_kept_den", "standing_kept"),
                                   ("standing_drift_30_sum", "standing_drift_30_n", "standing_drift_30"),
                                   ("standing_drift_60_sum", "standing_drift_60_n", "standing_drift_60"),
                                   ("standing_drift_120_sum", "standing_drift_120_n", "standing_drift_120")):
                if num not in g:
                    continue
                gg = g.dropna(subset=[num, den])
                est, lo, hi = _ratio_boot(gg, num, den)
                rows.append({"mode": mode, "model": fam, "metric": name, "value": est, "lo": lo, "hi": hi})
            est, lo, hi = cluster_boot(g, "lifetime_ratio_median")
            rows.append({"mode": mode, "model": fam, "metric": "lifetime_ratio_median", "value": est, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(tables / "episode_levels.csv", index=False)
    # paired differences: each STREAM family vs SFM / ORCA, map vs nomap; per training seed and pooled
    rows = []
    for mode in mins["mode"].unique():
        mm = mins[mins["mode"] == mode]
        mw = mm.groupby(["model", "recording", "window", "seed"])[metrics].mean().reset_index()
        for a_fam in ("stream", "stream_map", "stream_nomap"):
            for b_name in ("sfm", "orca"):
                for k in (1, 2, 3):
                    a = mw[mw.model == f"{a_fam}_s{k}"]
                    b = mw[mw.model == b_name]
                    if a.empty or b.empty:
                        continue
                    for v in metrics:
                        est, lo, hi = paired_boot(a, b, v)
                        rows.append({"mode": mode, "a": f"{a_fam}_s{k}", "b": b_name, "metric": v, "diff": est, "lo": lo, "hi": hi})
        for k in (1, 2, 3):
            for a_name, b_name in ((f"stream_map_s{k}", f"stream_nomap_s{k}"), (f"stream_map_s{k}", f"stream_s{k}")):
                a, b = mw[mw.model == a_name], mw[mw.model == b_name]
                if a.empty or b.empty:
                    continue
                for v in metrics:
                    est, lo, hi = paired_boot(a, b, v)
                    rows.append({"mode": mode, "a": a_name, "b": b_name, "metric": v, "diff": est, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(tables / "paired.csv", index=False)
    print("report written to", tables)


def _ratio_boot(g, num, den, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    per = g.groupby("recording")[[num, den]].sum()
    est = per[num].sum() / max(per[den].sum(), 1e-12)
    recs = per.index.to_numpy()
    boots = []
    for _ in range(n):
        pick = per.loc[rng.choice(recs, len(recs))]
        boots.append(pick[num].sum() / max(pick[den].sum(), 1e-12))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, lo, hi


# ----------------------------------------------------------------------------- robot smoke runs

ROBOT_STATS = ("density", "speed_mean", "w1_speed", "w1_nn", "stationary", "standing_group", "stalled",
               "overlap_050", "wall")


def robot_scenes(per_window: int, duration: float = 60.0):
    sc = []
    for i, (rec, t0) in enumerate(windows()):
        for j in range(per_window):
            rng = np.random.default_rng([100 + j, i])
            sc.append(A.atrium_scenario(rng, name=f"atrium-robot-{rec}-{t0:.1f}-{j}", seed=i, dt=DT, duration=duration,
                                        split="test", mode="recorded", recording=rec, t0=t0 + duration * j))
    return sc


def collision_attribution(run, model) -> list[dict]:
    """For each pedestrian collision: the nearest active pedestrian at the end step, its age (s since entry) and
    whether it was still on its recorded warm-up (age < 3.2 s and not handed over early)."""
    out = []
    early = getattr(model, "early", None)
    for b in torch.nonzero(run.ped_collision).flatten().tolist():
        e = int(run.end_step[b])
        d = torch.linalg.norm(run.ped_pos[b, :, e] - run.robot_pose[b, e, :2], dim=-1)
        d = torch.where(run.ped_active[b, :, e], d, torch.full_like(d, 1e9))
        p = int(d.argmin())
        entered = int(torch.nonzero(run.ped_active[b, p])[0])
        age = (e - entered) * run.dt
        handed = bool(early[b, p]) if early is not None else False
        out.append({"episode": b, "ped": p, "age_s": age, "distance": float(d[p]),
                    "warmup": bool(age < C.WARMUP_STEPS * run.dt and not handed), "early_handover": handed,
                    "robot_v": float(run.robot_v[b, e])})
    return out


def cmd_robot(args):
    """The v4 planner (CMA-ES STREAM seed-0 weights) driving across the atrium among each crowd, 60 s episodes on
    recorded windows, with the robot-aware entry off and on: robot outcomes, which collisions involve a pedestrian
    still on its recorded warm-up, and crowd statistics (vs. the recording) to show the entry rule leaves the crowd
    unchanged. Not a policy evaluation."""
    import pandas as pd
    from simplenavsim.policy_matrix import common as PM
    from simplenavsim.core.metrics import all_metrics
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    config = PM.base_config()
    sc = robot_scenes(args.per_window)
    batch = collate(sc, device)
    real_ref = batch.ped_ref[:, :, ::SUB].cpu().numpy()
    real_act = np.stack([S.fill_presence(v) for v in batch.ped_valid[:, :, ::SUB].cpu().numpy()])
    goal_start = []
    for s in sc:
        idx = [np.flatnonzero(v) for v in s.ped_valid]
        goal_start.append((np.array([s.ped_ref[i, ix[-1]] for i, ix in enumerate(idx)]).reshape(-1, 2),
                           np.array([s.ped_ref[i, ix[0]] for i, ix in enumerate(idx)]).reshape(-1, 2)))
    grids = (A.obstacle_grid("wall"), A.obstacle_grid("model"))
    real_stats = [S.episode_stats(real_ref[b, :len(s.ped_radius)], real_act[b, :len(s.ped_radius)], *goal_start[b],
                                  grids=grids)["minutes"][0] for b, s in enumerate(sc)]
    rows, crowd, colls = [], [], []
    flags = {"on": [True], "off": [False], "both": [False, True]}[args.robot_aware]
    for model_name in args.models.split(","):
        for flag in flags:
            model = C.make_crowd(model_name, device, seed=0, robot_aware=flag)
            env = LightweightEnv(model, *_robot_sim(config))
            policy = PM.controller_for(env, config, device)
            _, values = PM.build_policy(args.policy, policy, [], device)
            t = time.time()
            run = rollout(env, batch, policy, policy.parameter_tensor([values] * batch.size, batch.size, device))
            m = all_metrics(run, None, batch, env.robot.radius, env.robot.max_speed, env.sim.goal_tolerance)
            att = collision_attribution(run, model)
            row = {"model": model_name, "robot_aware": flag, "episodes": batch.size, "seconds": time.time() - t}
            for k in ("success", "collision", "timeout", "path_efficiency"):
                row[k] = float(m[k].float().mean())
            row["ped_collision"] = float(run.ped_collision.float().mean())
            row["wall_collision"] = float(run.obstacle_collision.float().mean())
            row["warmup_collisions"] = sum(a["warmup"] for a in att)
            row["delayed_entries"] = int(getattr(model, "delayed", torch.zeros(1)).sum())
            row["early_handovers"] = int(getattr(model, "early", torch.zeros(1)).sum())
            rows.append(row)
            colls += [{"model": model_name, "robot_aware": flag, **a} for a in att]
            print(row, flush=True)
            pos = run.ped_pos[:, :, ::SUB].cpu().numpy()
            act = run.ped_active[:, :, ::SUB].cpu().numpy()
            for b, s in enumerate(sc):
                n = len(s.ped_radius)
                mm = S.episode_stats(pos[b, :n], act[b, :n], *goal_start[b], grids=grids)["minutes"][0]
                r = real_stats[b]
                crowd.append({"model": model_name, "robot_aware": flag, "episode": b, "recording": s.meta["recording"],
                              **{k: mm[k] for k in ROBOT_STATS if k in mm and not k.startswith("w1") and k != "speed_mean"},
                              "speed_mean": float(np.mean(mm["speed"])) if len(mm["speed"]) else np.nan,
                              "w1_speed": S.w1(mm["speed"], r["speed"]), "w1_nn": S.w1(mm["nn"], r["nn"])})
    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tables / "robot_smoke.csv", index=False)
    pd.DataFrame(colls).to_csv(tables / "robot_collisions.csv", index=False)
    cdf = pd.DataFrame(crowd)
    cdf.to_csv(tables / "robot_crowd_per_episode.csv", index=False)
    out = []
    for model_name, g in cdf.groupby("model"):
        for v in ROBOT_STATS:
            for flag, gf in g.groupby("robot_aware"):
                est, lo, hi = cluster_boot(gf.rename(columns={"episode": "window"}), v)
                out.append({"model": model_name, "metric": v, "what": f"robot_aware={flag}", "value": est, "lo": lo, "hi": hi})
            if g.robot_aware.nunique() == 2:
                a = g[g.robot_aware].rename(columns={"episode": "window"})
                b = g[~g.robot_aware].rename(columns={"episode": "window"})
                est, lo, hi = paired_boot(a, b, v)
                out.append({"model": model_name, "metric": v, "what": "on - off", "value": est, "lo": lo, "hi": hi})
    real = pd.DataFrame([{"recording": s.meta["recording"], "window": b, "density": r["density"],
                          "speed_mean": float(np.mean(r["speed"])) if len(r["speed"]) else np.nan,
                          **{k: r[k] for k in ("stationary", "standing_group", "stalled", "overlap_050", "wall")}}
                         for b, (s, r) in enumerate(zip(sc, real_stats))])
    for v in real.columns[2:]:
        est, lo, hi = cluster_boot(real, v)
        out.append({"model": "recording", "metric": v, "what": "recording", "value": est, "lo": lo, "hi": hi})
    pd.DataFrame(out).to_csv(tables / "robot_crowd_stats.csv", index=False)


def _robot_sim(config):
    from simplenavsim.core.config import _dataclass
    from simplenavsim.environments.lightweight.env import RobotConfig, SimConfig
    sim = config["simulator"]
    return _dataclass(RobotConfig, sim.get("robot")), _dataclass(SimConfig, sim.get("sim"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--mode", choices=("recorded", "synthetic"), default="recorded")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--device", default="auto")
    p.set_defaults(fn=cmd_sim)
    p = sub.add_parser("stats")
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("report")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("figures")
    p.set_defaults(fn=lambda a: __import__("long_episodes_figs").main())
    p = sub.add_parser("robot")
    p.add_argument("--models", default="replay,sfm,orca,stream_s1,stream_map_s1")
    p.add_argument("--policy", default="cmaes_stream_s0")
    p.add_argument("--per-window", type=int, default=2)
    p.add_argument("--robot-aware", choices=("on", "off", "both"), default="both")
    p.add_argument("--device", default="auto")
    p.set_defaults(fn=cmd_robot)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
