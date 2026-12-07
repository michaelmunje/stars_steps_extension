"""Diagnoses of STREAM † weaknesses (results/model_fixes_2026-12-07), from saved closed-loop trajectories
(``scorecard.py`` layout) and saved open-loop predictions (``experiments/forecast_bench/preds``). CPU only.

* ``overlaps`` (W1): every non-group pair of scored agents that comes < 0.2 m within the first 8 s, classified by the
  observed encounter geometry at t0 (head-on / crossing / same direction / one standing), lateral offset, local
  density, whether the real pair also passed close, and whether both stood still at the overlap.
* ``speed`` (W2): simulated / recorded speed per horizon step, by observed-speed bucket and dataset; open-loop
  prediction speed and sample spread per forecast step (latent use) before / after RFT.
* ``freezing`` (W3): frozen agents (``paper_bench`` rule) by cohort density, nearest neighbour during the freeze,
  distance to the goal, and when the freeze starts.
* ``spread`` (W5): spread across rollouts vs error per horizon step, before / after RFT.

    python simplenavsim/scripts/mf_diagnose.py overlaps --runs ep_rft_tsg --out results/model_fixes_2026-12-07/diag
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as PB  # noqa: E402
import scorecard as SC  # noqa: E402
from simplenavsim.realism import metrics as M  # noqa: E402

DT = PB.D.DT
H8 = 20


def load_runs(set_name: str, run: str):
    """{model seed: [rollout dicts]} of a run's trajectory files (``ground_truth`` -> {0: [replay]})."""
    tdir = SC.TRAJ / set_name / "trajectories"
    if run == "ground_truth":
        return {0: [np.load(tdir / "ground_truth_r0.npz")]}
    return {k: [np.load(p) for p in sorted(tdir.glob(f"{SC.method(run, k)}_r*.npz"))] for k in SC.SEEDS}


def obs_state(w):
    pos = w.obs[:, -1]
    vel = (w.obs[:, -1] - w.obs[:, -2]) / DT
    return pos, vel


# ----------------------------------------------------------------------------- W1


def encounter(pos, vel, i, j):
    """Observed geometry of pair (i, j) at t0."""
    si, sj = np.linalg.norm(vel[i]), np.linalg.norm(vel[j])
    if min(si, sj) < 0.2:
        kind = "one or both standing"
    else:
        c = float(vel[i] @ vel[j] / (si * sj))
        kind = "head-on" if c < -0.7 else "crossing" if c < 0.7 else "same direction"
    rel_p, rel_v = pos[j] - pos[i], vel[j] - vel[i]
    sv = np.linalg.norm(rel_v)
    # lateral offset of the relative motion at closest approach (constant-velocity extrapolation)
    lateral = abs(rel_p[0] * rel_v[1] - rel_p[1] * rel_v[0]) / sv if sv > 1e-6 else np.linalg.norm(rel_p)
    tca = -float(rel_p @ rel_v) / (sv * sv) if sv > 1e-6 else np.inf
    return kind, float(lateral), float(tca), float(np.linalg.norm(rel_p))


def cmd_overlaps(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for set_name in args.set.split(","):
        wins = PB.window_set(set_name)
        for run in ["ground_truth"] + args.runs.split(","):
            for k, files in load_runs(set_name, run).items():
                for r, f in enumerate(files):
                    for w in wins:
                        s = w.scored(H8)
                        if s.sum() < 2:
                            continue
                        idx = np.flatnonzero(s)
                        t = f[w.scene_id][idx, :H8].astype(float)
                        gt = w.future[idx, :H8]
                        pos, vel = obs_state(w)
                        pos, vel = pos[idx], vel[idx]
                        grp = M.observed_groups(w.obs[idx])
                        d = np.linalg.norm(t[:, None] - t[None], axis=-1)                 # [A, A, T]
                        dg = np.linalg.norm(gt[:, None] - gt[None], axis=-1)
                        near2 = (np.linalg.norm(pos[:, None] - pos[None], axis=-1) < 2.0).sum(1) - 1
                        A = len(idx)
                        for i, j in zip(*np.triu_indices(A, 1)):
                            if grp[i, j] or d[i, j].min() >= 0.2:
                                continue
                            step = int(np.argmax(d[i, j] < 0.2))
                            kind, lat, tca, dist0 = encounter(pos, vel, i, j)
                            p = np.concatenate([w.obs[idx][[i, j], -1][:, None], t[[i, j]]], 1)
                            sp = np.linalg.norm(np.diff(p, axis=1), axis=-1) / DT          # [2, T]
                            rows.append({"set": set_name, "run": run, "seed": k, "rollout": r, "scene_id": w.scene_id,
                                         "cohort": len(w.agent_ids), "density": PB.density(len(w.agent_ids)),
                                         "kind": kind, "lateral": lat, "tca": tca, "dist0": dist0,
                                         "near2_max": int(max(near2[i], near2[j])), "first_step": step,
                                         "real_min": float(dg[i, j].min()), "near_group": dist0 < 1.0,
                                         "both_slow": bool((sp[:, step] < 0.2).all()),
                                         "duration": int((d[i, j] < 0.2).sum())})
    ev = pd.DataFrame(rows)
    ev.to_csv(out / "w1_overlap_events.csv.gz", index=False)
    # agent-level overlap rates are in the scorecard; here: shares of overlap events by category
    tabs = []
    for (set_name, run), g in ev.groupby(["set", "run"]):
        n = len(g)
        def share(mask):
            return 100 * float(mask.mean())
        rec = {"set": set_name, "run": run, "events_per_rollout": n / max(1, g.groupby(["seed", "rollout"]).ngroups)}
        for kname in ("head-on", "crossing", "same direction", "one or both standing"):
            rec[f"% {kname}"] = share(g.kind == kname)
        rec["% start < 1 m apart (near group)"] = share(g.near_group)
        rec["% real pair also < 0.4 m"] = share(g.real_min < 0.4)
        rec["% real pair < 0.6 m"] = share(g.real_min < 0.6)
        rec["% both standing at overlap"] = share(g.both_slow)
        rec["% head-on, lateral < 0.5 m (symmetric)"] = share((g.kind == "head-on") & (g.lateral < 0.5))
        rec["% local density >= 4 within 2 m"] = share(g.near2_max >= 4)
        rec["% first overlap in first 2 s"] = share(g.first_step < 5)
        rec["median duration (steps)"] = float(g.duration.median())
        for dn in PB.DENSITY:
            rec[f"% {dn}"] = share(g.density == dn)
        tabs.append(rec)
    tab = pd.DataFrame(tabs)
    tab.to_csv(out / "w1_overlap_classes.csv", index=False)
    print(tab.T.to_string())


# ----------------------------------------------------------------------------- W2 / W5


def per_step(set_name, run, wins):
    """Per step 1..50: summed simulated speed, recorded speed, count (agents valid at t and t-1); spread / error."""
    T = PB.D.MAX_STEPS
    out = {}
    for k, files in load_runs(set_name, run).items():
        acc = np.zeros((6, T))
        for w in wins:
            trajs = np.stack([f[w.scene_id] for f in files]).astype(float)               # [R, N, s, 2]
            n = w.steps
            ok = w.obs_valid.all(1)
            fut = np.concatenate([w.obs[:, -1:], w.future], 1)                            # [N, s + 1, 2]
            fv = np.concatenate([np.ones((len(ok), 1), bool), w.future_valid], 1)
            vstep = fv[:, 1:] & fv[:, :-1] & ok[:, None]                                  # [N, s]
            gsp = np.nan_to_num(np.linalg.norm(np.diff(fut, axis=1), axis=-1) / DT)
            path = np.concatenate([np.repeat(w.obs[None, :, -1:], len(trajs), 0), trajs], 2)
            ssp = (np.linalg.norm(np.diff(path, axis=2), axis=-1) / DT).mean(0)
            acc[0, :n] += (ssp * vstep).sum(0)
            acc[1, :n] += (gsp * vstep).sum(0)
            acc[2, :n] += vstep.sum(0)
            if len(trajs) > 1:
                err = np.nan_to_num(np.linalg.norm(trajs - w.future[None], axis=-1)).mean(0)  # [N, s]
                spr = np.mean([np.linalg.norm(trajs[a] - trajs[b], axis=-1) for a, b in itertools.combinations(range(len(trajs)), 2)], 0)
                fvok = w.future_valid & ok[:, None]
                acc[3, :n] += (np.nan_to_num(spr) * fvok).sum(0)
                acc[4, :n] += (err * fvok).sum(0)
                acc[5, :n] += fvok.sum(0)
        out[k] = acc
    return out


def cmd_speed(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for set_name in args.set.split(","):
        wins = PB.window_set(set_name)
        for run in args.runs.split(","):
            for k, acc in per_step(set_name, run, wins).items():
                for t in range(acc.shape[1]):
                    if acc[2, t] > 0:
                        rows.append({"set": set_name, "run": run, "seed": k, "step": t + 1, "time_s": (t + 1) * DT,
                                     "sim_speed": acc[0, t] / acc[2, t], "real_speed": acc[1, t] / acc[2, t],
                                     "speed_ratio": acc[0, t] / max(acc[1, t], 1e-9), "n": acc[2, t],
                                     "spread": acc[3, t] / max(acc[5, t], 1), "error": acc[4, t] / max(acc[5, t], 1)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "w2_w5_per_step.csv", index=False)
    piv = df.groupby(["set", "run", "time_s"])[["speed_ratio", "spread", "error"]].mean().reset_index()
    sel = piv[piv.time_s.round(1).isin([0.4, 1.2, 2.0, 4.8, 8.0, 12.0, 20.0])]
    print(sel.to_string(index=False))
    # by observed speed bucket (first 8 s, scored agents)
    rows = []
    for set_name in args.set.split(","):
        wins = PB.window_set(set_name)
        for run in args.runs.split(","):
            for k, files in load_runs(set_name, run).items():
                acc = {}
                for w in wins:
                    s = w.scored(H8)
                    if not s.any():
                        continue
                    v0 = np.linalg.norm(w.obs[s, -1] - w.obs[s, -2], axis=-1) / DT
                    trajs = np.stack([f[w.scene_id][s, :H8] for f in files]).astype(float)
                    path = np.concatenate([np.repeat(w.obs[None, s, -1:], len(trajs), 0), trajs], 2)
                    ssp = (np.linalg.norm(np.diff(path, axis=2), axis=-1) / DT).mean(0).mean(1)
                    gsp = (np.linalg.norm(np.diff(np.concatenate([w.obs[s, -1:], w.future[s, :H8]], 1), axis=1), axis=-1) / DT).mean(1)
                    b = np.digitize(v0, [0.2, 0.6, 1.0, 1.4])
                    for bi in range(5):
                        m = b == bi
                        a = acc.setdefault(bi, np.zeros(3))
                        a += [ssp[m].sum(), gsp[m].sum(), m.sum()]
                labels = ["<0.2", "0.2-0.6", "0.6-1.0", "1.0-1.4", ">=1.4"]
                for bi, a in acc.items():
                    rows.append({"set": set_name, "run": run, "seed": k, "obs_speed": labels[bi], "agents": a[2],
                                 "sim_speed": a[0] / max(a[2], 1), "real_speed": a[1] / max(a[2], 1),
                                 "ratio": a[0] / max(a[1], 1e-9)})
    b = pd.DataFrame(rows)
    b.to_csv(out / "w2_speed_by_observed_speed.csv", index=False)
    print(b.groupby(["set", "run", "obs_speed"])[["agents", "sim_speed", "real_speed", "ratio"]].mean().round(3).to_string())


def cmd_openloop(args) -> None:
    """Open-loop predictions (ETH/UCY LOSO test files, 20 samples): mean predicted speed per step vs truth and the
    sample spread per step (latent use), STREAM † (ep_zs_rft_tsg) vs its pre-RFT stage A (ep_zs_tsg)."""
    from forecast_bench.metrics import scored
    from forecast_bench.windows import FOLDS, load
    bench = PB.REPO / "experiments/forecast_bench"
    rows = []
    for stem in args.stems.split(","):
        for k in SC.SEEDS:
            acc = np.zeros((5, 12))
            for fold in FOLDS:
                w = load(bench / "windows" / f"ethucy_{fold}.npz")
                sc = scored(w)
                p = np.load(bench / "preds" / f"ethucy_{fold}" / f"{stem}_s{k}.npz")["pred"].astype(float)   # [E, K, 12, 2]
                last = sc["last"][:, None, None]
                path = np.concatenate([np.repeat(last, p.shape[1], 1), p], 2)
                ps = np.linalg.norm(np.diff(path, axis=2), axis=-1) / DT                                  # [E, K, 12]
                gpath = np.concatenate([sc["last"][:, None], sc["gt"]], 1)
                gs = np.linalg.norm(np.diff(gpath, axis=1), axis=-1) / DT
                K = p.shape[1]
                spread = np.mean([np.linalg.norm(p[:, a] - p[:, b], axis=-1) for a, b in itertools.combinations(range(K), 2)], 0)
                err = np.linalg.norm(p - sc["gt"][:, None], axis=-1).mean(1)
                acc += np.stack([ps.mean(1).sum(0), gs.sum(0), spread.sum(0), err.sum(0), np.full(12, len(p))])
            for t in range(12):
                rows.append({"stem": stem, "seed": k, "step": t + 1, "pred_speed": acc[0, t] / acc[4, t],
                             "real_speed": acc[1, t] / acc[4, t], "speed_ratio": acc[0, t] / acc[1, t],
                             "spread": acc[2, t] / acc[4, t], "error": acc[3, t] / acc[4, t],
                             "spread_ratio": acc[2, t] / acc[3, t]})
    df = pd.DataFrame(rows)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "w2_w5_openloop_per_step.csv", index=False)
    print(df.groupby(["stem", "step"])[["pred_speed", "real_speed", "speed_ratio", "spread", "error", "spread_ratio"]].mean().round(3).to_string())


# ----------------------------------------------------------------------------- W3


def cmd_freezing(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for set_name in args.set.split(","):
        wins = PB.window_set(set_name)
        for run in args.runs.split(","):
            for k, files in load_runs(set_name, run).items():
                for r, f in enumerate(files):
                    for w in wins:
                        t = f[w.scene_id].astype(float)
                        full = w.obs_valid.all(1)
                        start = w.obs[:, -1]
                        path = np.concatenate([start[:, None], t], 1)
                        speed = np.linalg.norm(np.diff(path, axis=1), axis=-1) / DT
                        gpath = np.concatenate([start[:, None], w.future], 1)
                        gspeed = np.nan_to_num(np.linalg.norm(np.diff(gpath, axis=1), axis=-1) / DT)
                        dgoal = np.nan_to_num(np.linalg.norm(t - w.goal[:, None], axis=-1), nan=np.inf)
                        cond = (speed < PB.FREEZE_SPEED) & (dgoal > PB.FREEZE_GOAL_DIST) & (gspeed > PB.MOVING_SPEED)
                        ok = full & (w.future_valid.sum(1) >= PB.FREEZE_STEPS)
                        dd = np.linalg.norm(t[:, None] - t[None], axis=-1)
                        dd[np.arange(len(t)), np.arange(len(t))] = np.inf
                        nn = dd.min(1)                                                            # [N, T]
                        v0 = np.linalg.norm(w.obs[:, -1] - w.obs[:, -2], axis=-1) / DT
                        for i in np.flatnonzero(ok):
                            run_len, best, bstart, cur0 = 0, 0, -1, 0
                            for s_ in range(cond.shape[1]):
                                if cond[i, s_]:
                                    if run_len == 0:
                                        cur0 = s_
                                    run_len += 1
                                    if run_len > best:
                                        best, bstart = run_len, cur0
                                else:
                                    run_len = 0
                            if best < PB.FREEZE_STEPS:
                                continue
                            seg = slice(bstart, bstart + best)
                            rows.append({"set": set_name, "run": run, "seed": k, "rollout": r, "scene_id": w.scene_id,
                                         "agent": int(i), "cohort": len(w.agent_ids), "density": PB.density(len(w.agent_ids)),
                                         "start_step": bstart, "length": best, "obs_speed": float(v0[i]),
                                         "goal_dist0": float(np.linalg.norm(w.goal[i] - start[i])),
                                         "goal_dist_freeze": float(dgoal[i, bstart]),
                                         "nn_min_during": float(nn[i, seg].min()), "nn_mean_during": float(nn[i, seg].mean()),
                                         "neighbours_1m": int((dd[i, :, bstart] < 1.0).sum()),
                                         "real_speed_during": float(gspeed[i, seg].mean())})
    ev = pd.DataFrame(rows)
    ev.to_csv(SC.TRAJ.parent / "diag/w3_freeze_events.csv.gz", index=False)   # large: git-ignored
    tabs = []
    for (set_name, run), g in ev.groupby(["set", "run"]):
        share = lambda m: 100 * float(m.mean())
        rec = {"set": set_name, "run": run, "events": len(g)}
        rec["% observed standing (< 0.2 m/s at t0)"] = share(g.obs_speed < 0.2)
        rec["% starts at step 1-2"] = share(g.start_step < 2)
        rec["% neighbour < 1 m during freeze (standoff)"] = share(g.nn_min_during < 1.0)
        rec["% neighbour < 0.6 m"] = share(g.nn_min_during < 0.6)
        rec["% no neighbour within 2 m"] = share(g.nn_min_during >= 2.0)
        rec["% goal within 3 m at freeze"] = share(g.goal_dist_freeze < 3.0)
        rec["% goal > 10 m away at t0"] = share(g.goal_dist0 > 10.0)
        for dn in PB.DENSITY:
            rec[f"% {dn}"] = share(g.density == dn)
        rec["median length (steps)"] = float(g.length.median())
        tabs.append(rec)
    tab = pd.DataFrame(tabs)
    tab.to_csv(out / "w3_freeze_classes.csv", index=False)
    print(tab.T.to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["overlaps", "speed", "openloop", "freezing"])
    p.add_argument("--set", default="ethucy,steps")
    p.add_argument("--runs", default="ep_rft_tsg")
    p.add_argument("--stems", default="ep_zs_rft_tsg,ep_zs_tsg")
    p.add_argument("--out", type=Path, default=SC.OUT.parent / "diag")
    args = p.parse_args(argv)
    {"overlaps": cmd_overlaps, "speed": cmd_speed, "openloop": cmd_openloop, "freezing": cmd_freezing}[args.stage](args)


if __name__ == "__main__":
    main()
