"""Tables for docs/results/policy_matrix_2026-11-30 from the evaluation pickles.

SEAN 2.0 metrics come from the implementation of the concurrent policy-transfer study
(``stars-forecasting/docs/results/policy_transfer_2026-11-30/sean_eval.py``, function ``sean_metrics``),
loaded from that file's source (that function and the module's literal constants; its SHA-256 is recorded in
``provenance.json``).

Confidence intervals: 95% percentile bootstrap (2,000 resamples) over scenes and policy seeds jointly
(resample seeds with replacement, then scenes with replacement; single-policy rows resample scenes only).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from simplenavsim.policy_matrix import common as C
from simplenavsim.policy_matrix.reward import EPISODE_WEIGHTS, LOCAL_RADIUS

SEAN_SOURCE = Path("/scratch/09865/mmunje/stars-forecasting/docs/results/policy_transfer_2026-11-30/sean_eval.py")
KIND_NAMES = {"crossing": "Crossing", "head_on": "Head-on", "overtaking": "Overtaking", "following": "Following",
              "group_toward": "Oncoming group", "narrow_passage": "Narrow passage", "stationary_group": "Standing group",
              "dense_flow": "Two-way corridor", "recorded": "Recorded STEPS crowd"}
# (key, label, scale, digits, subset): subset "all" | "success" (time to goal) | "completed" (SEAN path metrics)
METRICS = [
    ("objective", "Objective J", 1, 3, "all"),
    ("success", "Success %", 100, 1, "all"),
    ("SPL", "SPL", 1, 3, "all"),
    ("time_to_goal", "Time to goal (s, successes)", 1, 1, "success"),
    ("collision", "Collision % (any)", 100, 1, "all"),
    ("completed", "SEAN Completed (final pose ≤ 1.2 m) %", 100, 1, "all"),
    ("path_length", "SEAN path length (m, 1 Hz)", 1, 2, "completed"),
    ("min_dist_to_goal", "SEAN min distance to goal (m)", 1, 2, "all"),
    ("final_dist_to_goal", "SEAN final distance to goal (m)", 1, 2, "all"),
    ("time_not_moving", "SEAN time not moving (s)", 1, 2, "all"),
    ("path_irregularity", "SEAN path irregularity (rad)", 1, 2, "completed"),
    ("sean_path_efficiency", "SEAN path efficiency (driven / (straight − 1 m))", 1, 3, "completed"),
    ("rop_personal", "Robot-on-person personal-zone entries", 1, 2, "all"),
    ("por_personal", "Person-on-robot personal-zone entries", 1, 2, "all"),
    ("rop_intimate", "Robot-on-person intimate-zone entries", 1, 2, "all"),
    ("por_intimate", "Person-on-robot intimate-zone entries", 1, 2, "all"),
    ("rop_collision", "Robot-on-person collision %", 100, 1, "all"),
    ("por_collision", "Person-on-robot collision %", 100, 1, "all"),
    ("obstacle_collision", "Static-obstacle collision %", 100, 1, "all"),
    ("intimate_violation_rate", "Intimate-zone rate (< 0.45 m, reward term)", 1, 3, "all"),
    ("personal_violation_rate", "Personal-zone rate (< 1.2 m, reward term)", 1, 3, "all"),
    ("disruption_local", "Counterfactual disruption D (m, reward term)", 1, 3, "all"),
    ("human_path_deviation", "Human-path deviation, with robot (m)", 1, 3, "all"),
    ("human_path_deviation_delta", "Human-path deviation, with − without robot (m)", 1, 3, "all"),
]
HEADLINE = ("objective", "success", "SPL", "collision", "disruption_local")
# two-block view: mixed-crowd average over each block's crowds (C.BLOCKS)
BLOCK_METRICS = [("success", "Success %", 100, 1, "all"), ("collision", "Collision %", 100, 1, "all"),
                 ("time_to_goal", "Time to goal (s, successes)", 1, 2, "success"),
                 ("sean_path_efficiency", "SEAN path efficiency (driven / (straight − 1 m), completed; lower is better)", 1, 3, "completed"),
                 ("time_not_moving", "SEAN time not moving (s)", 1, 2, "all"),
                 ("rop_intimate", "Robot-on-person intimate-zone entries", 1, 3, "all")]


def boot_pair(a, b, reps: int = 2000, seed: int = 0):
    """Mean difference a - b ([S, N] each, paired by seed index and scene) with a percentile bootstrap CI."""
    return boot(a - b, reps, seed)


def block_report(data, out_dir, seeds, gr):
    """blocks.md: per row and block, the mean over the block's crowds of each scene's value (a mixed crowd), with
    95% bootstrap CIs over scenes x seeds, and the paired difference to the old v4 on the same scenes."""
    lines = ["# Policy matrix: goal-free vs goal-driven crowds", "",
             "Mixed-crowd average: for every test scene and policy seed, the mean of the metric over the block's crowds",
             "(NaN-aware: time to goal over successes, path efficiency over completed episodes), then mean [95% CI]",
             "over the 270 scenes × 3 seeds (percentile bootstrap, seeds and scenes resampled). Δ v4: paired difference",
             "to the old v4 on the same scenes (seed i of the row vs v4), mean [95% CI].", ""]
    for block, crowds in C.BLOCKS.items():
        lines += [f"## {block.capitalize()}: " + ", ".join(C.SIM_NAMES[c] for c in crowds), ""]
        for key, label, scale, digits, subset in BLOCK_METRICS:
            lines += [f"### {label}", "", "| Trained in | Mixed-crowd average | Δ v4 |", "| --- | --- | --- |"]
            def arr(labels):
                if not all((c, l) in data for c in crowds for l in labels):
                    return None
                with np.errstate(all="ignore"):
                    return np.nanmean(np.stack([np.stack([masked(data[(c, l)], key, subset) for l in labels])
                                                for c in crowds]), 0)                          # [S, N]
            ref = arr(["v4"])
            for g, (desc, labels) in gr.items():
                a = arr(labels)
                cell = fmt(boot(a), scale, digits) if a is not None else "—"
                delta = "—" if a is None or ref is None or g == "v4" else \
                    fmt(boot_pair(a, np.repeat(ref, len(a), 0)), scale, digits)
                lines.append(f"| {desc} | {cell} | {delta} |")
            lines.append("")
    (out_dir / "blocks.md").write_text("\n".join(lines) + "\n")


def load_sean_metrics():
    source = SEAN_SOURCE.read_text()
    tree = ast.parse(source)
    def literal(node):
        try:
            ast.literal_eval(node.value)
            return True
        except Exception:
            return False
    # the function and every module-level constant (literal) assignment it may use
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "sean_metrics")
            or (isinstance(n, ast.Assign) and literal(n))]
    ns = {"np": np, "math": math}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SEAN_SOURCE), "exec"), ns)
    return ns["sean_metrics"], hashlib.sha256(source.encode()).hexdigest()


def sean_for(res, scene, fn):
    t = res["traj"]
    run = SimpleNamespace(dt=res["dt"], robot_pose=torch.from_numpy(t["robot_pose"]), robot_v=torch.from_numpy(t["robot_v"]),
                          end_step=torch.from_numpy(t["end_step"]), ped_pos=torch.from_numpy(t["ped_pos"].astype(np.float32)),
                          ped_active=torch.from_numpy(t["ped_active"]), ped_collision=torch.from_numpy(t["ped_collision"]),
                          obstacle_collision=torch.from_numpy(t["obstacle_collision"]))
    batch = SimpleNamespace(robot_goal=torch.from_numpy(scene["robot_goal"]), robot_start=torch.from_numpy(scene["robot_start"]),
                            ped_mask=torch.from_numpy(scene["ped_mask"]), ped_radius=torch.from_numpy(scene["ped_radius"]))
    out = fn(run, batch, res["robot_radius"])
    out["sean_path_efficiency"] = out["path_efficiency"]   # driven / (straight line - 1.0 m success radius)
    return out


def human_path_deviation(res, scene):
    """Per scene: over pedestrians that came within 3 m of the robot, the mean distance between a pedestrian's
    simulated position and its reference (recorded / scripted) position at the same time, with the robot and
    (``_delta``) minus the same quantity without the robot."""
    ref, rvalid = scene["ped_ref"].astype(np.float32), scene["ped_valid"]
    out = {}
    pos, act = res["traj"]["ped_pos"].astype(np.float32), res["traj"]["ped_active"]
    robot = res["traj"]["robot_pose"][:, None, :, :2]
    near = (np.linalg.norm(pos - robot, axis=-1) < LOCAL_RADIUS) & act
    ever = near.any(-1) & scene["ped_mask"]                                           # [B, P]
    vals = {}
    for tag, p, a in (("with", pos, act), ("without", scene["cf_ped_pos"].astype(np.float32), scene["cf_ped_active"])):
        m = a & rvalid
        d = np.linalg.norm(p - ref, axis=-1) * m
        per = d.sum(-1) / np.maximum(m.sum(-1), 1)
        vals[tag] = np.where(ever.any(-1), (per * ever).sum(-1) / np.maximum(ever.sum(-1), 1), 0.0)
    out["human_path_deviation"] = vals["with"]
    out["human_path_deviation_delta"] = vals["with"] - vals["without"]
    return out


def boot(values: np.ndarray, reps: int = 2000, seed: int = 0):
    """values [S, N] (NaN = not applicable) -> mean, lo, hi."""
    v = np.asarray(values, float)
    if not np.isfinite(v).any():
        return float("nan"), float("nan"), float("nan")
    mean = float(np.nanmean(v))
    rng = np.random.default_rng(seed)
    S, N = v.shape
    stats = np.empty(reps)
    for i in range(reps):
        s = rng.integers(0, S, S) if S > 1 else np.zeros(1, int)
        n = rng.integers(0, N, N)
        stats[i] = np.nanmean(v[np.ix_(s, n)])
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return mean, float(lo), float(hi)


def groups(seeds=C.SEEDS):
    """row label -> (description, [policy labels])."""
    out = {"default": ("Default weights (no training)", ["default"]),
           "random": ("Random weights (CMA-ES starting points, seeds 0-2)", [f"random_s{s}" for s in seeds]),
           "v4": ("Old v4 (CMA-ES in the old STEPS-only STARS crowd, old objective)", ["v4"])}
    for learner in ("ppo", "cmaes"):
        for sim in C.TRAIN_SIMS:
            out[f"{learner}_{sim}"] = (f"{'PPO subgoals' if learner == 'ppo' else 'CMA-ES weights'}, trained in "
                                       f"{C.SIM_NAMES[sim]}", [f"{learner}_{sim}_s{s}" for s in seeds])
    return out


def per_scene(res, scene, sean_fn):
    m = dict(res["metrics"])
    m.update(sean_for(res, scene, sean_fn))
    m.update(human_path_deviation(res, scene))
    m["time_to_goal"] = np.where(m["success"] > 0, m["time_to_goal"], np.nan)
    return m


def masked(m, key, subset):
    v = np.asarray(m[key], float).copy()
    if subset == "completed":
        v[np.asarray(m["completed"]) < 1] = np.nan
    if subset == "success":
        v[np.asarray(m["success"]) < 1] = np.nan
    return v


def fmt(cell, scale, digits):
    if cell is None:
        return "—"
    m, lo, hi = (x * scale for x in cell[:3])
    if not np.isfinite(m):
        return "n/a"
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def report(out_dir: Path, seeds=C.SEEDS):
    out_dir.mkdir(parents=True, exist_ok=True)
    sean_fn, sean_sha = load_sean_metrics()
    ev = C.OUT / "eval"
    data, prov = {}, {}
    for sim in C.EVAL_SIMS:
        d = ev / sim
        if not (d / "_scenes.pkl").exists():
            continue
        scene = pickle.loads((d / "_scenes.pkl").read_bytes())
        for f in sorted(d.glob("*.pkl")):
            if f.name.startswith("_"):
                continue
            res = pickle.loads(f.read_bytes())
            data[(sim, res["policy"])] = per_scene(res, scene, sean_fn)
            prov[f"{sim}/{res['policy']}"] = {"file": str(f), "spec": list(res["spec"]), "git": res["git"],
                                             "seconds": round(res["seconds"], 1)}
        kinds = scene["kinds"]
    sims = [s for s in C.EVAL_SIMS if any(k[0] == s for k in data)]
    summary, complete = {}, {}
    for g, (desc, labels) in groups(seeds).items():
        for sim in sims:
            have = [l for l in labels if (sim, l) in data]
            complete[(g, sim)] = len(have) == len(labels)
            if not complete[(g, sim)]:
                continue
            for key, _, _, _, subset in METRICS:
                arr = np.stack([masked(data[(sim, l)], key, subset) for l in have])          # [S, N]
                summary.setdefault(g, {}).setdefault(sim, {})[key] = {"all": boot(arr)}
                for kind in dict.fromkeys(kinds):
                    idx = [i for i, k in enumerate(kinds) if k == kind]
                    summary[g][sim][key][kind] = boot(arr[:, idx])
                summary[g][sim][key]["per_seed"] = {l: float(np.nanmean(a)) for l, a in zip(have, arr)}
    (out_dir / "summary.json").write_text(json.dumps(
        {g: {s: {k: v for k, v in m.items()} for s, m in row.items()} for g, row in summary.items()}, indent=1) + "\n")
    # tables
    main_sims = [s for s in C.TRAIN_SIMS if s in sims]
    extra_sims = [s for s in sims if s not in C.TRAIN_SIMS]
    lines = ["# Policy matrix: tables", "",
             "Generated by `python simplenavsim/scripts/policy_matrix.py report`. Cells: mean [95% CI] over the 270 test",
             "scenes × 3 policy seeds (one seed for default and v4). Rows: where the policy was trained; columns: where it",
             "is evaluated. — = not (yet) complete for every seed. Supplementary columns evaluate in model seeds 2 and 3 of",
             "STREAM† and of STREAM goal-free (training always used model seed 1).", ""]
    gr = groups(seeds)
    for key, label, scale, digits, _ in METRICS:
        lines += [f"## {label}", ""]
        cols = main_sims + extra_sims
        lines.append("| Trained in ↓ / evaluated in → | " + " | ".join(C.SIM_NAMES[s] for s in cols) + " |")
        lines.append("|" + " --- |" * (len(cols) + 1))
        for g, (desc, _) in gr.items():
            cells = [fmt(summary.get(g, {}).get(s, {}).get(key, {}).get("all"), scale, digits) for s in cols]
            lines.append(f"| {desc} | " + " | ".join(cells) + " |")
        lines.append("")
    (out_dir / "tables.md").write_text("\n".join(lines) + "\n")
    lines = ["# Policy matrix: per encounter type", "",
             "Mean [95% CI] over the 30 test scenes of each kind × 3 policy seeds.", ""]
    for key, label, scale, digits, _ in METRICS:
        if key not in HEADLINE + ("time_to_goal", "rop_collision", "por_collision", "rop_intimate", "por_intimate"):
            continue
        for sim in sims:
            lines += [f"## {label}: evaluated in {C.SIM_NAMES[sim]}", ""]
            ks = list(dict.fromkeys(kinds))
            lines.append("| Trained in | " + " | ".join(KIND_NAMES[k] for k in ks) + " |")
            lines.append("|" + " --- |" * (len(ks) + 1))
            for g, (desc, _) in gr.items():
                row = summary.get(g, {}).get(sim, {}).get(key)
                lines.append(f"| {desc} | " + " | ".join(fmt(row.get(k) if row else None, scale, digits) for k in ks) + " |")
            lines.append("")
    (out_dir / "per_encounter.md").write_text("\n".join(lines) + "\n")
    block_report(data, out_dir, seeds, gr)
    train = {}
    for d in sorted((C.OUT / "train").glob("*")):
        info = {"done": (d / "DONE").exists()}
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            info.update(best_generation=s["best"]["generation"], best_val_objective=s["best"]["val_objective"],
                        generations=s["generations"])
        if (d / "progress.jsonl").exists():
            rows = [json.loads(l) for l in (d / "progress.jsonl").read_text().splitlines() if l.strip()]
            vals = [r for r in rows if "val_objective" in r]
            if vals:
                best = max(vals, key=lambda r: r["val_objective"])
                info.update(best_iteration=best["iteration"], best_val_objective=best["val_objective"],
                            iterations=max(r["iteration"] for r in rows))
        train[d.name] = info
    (out_dir / "provenance.json").write_text(json.dumps(
        {"sean_metrics_source": str(SEAN_SOURCE), "sean_metrics_sha256": sean_sha, "episode_weights": EPISODE_WEIGHTS,
         "complete_cells": {f"{g}|{s}": v for (g, s), v in complete.items()}, "training": train, "evaluations": prov},
        indent=1) + "\n")
    print(f"wrote {out_dir}/tables.md, per_encounter.md, blocks.md, summary.json, provenance.json")
