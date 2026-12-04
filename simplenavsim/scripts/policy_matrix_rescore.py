#!/usr/bin/env python3
"""Policy matrix: post-hoc re-scoring of the saved evaluation trajectories with CrowdNav's default radii.

    PYTHONPATH=src python simplenavsim/scripts/policy_matrix_rescore.py [out.md]

CrowdNav (vita-epfl/CrowdNav, crowd_nav/configs/env.config): robot and human radius 0.3 m, so a collision is a
centre distance < 0.6 m; discomfort_dist 0.2 m, so discomfort is a centre distance < 0.8 m. The matrix was run with
robot 0.3 m + pedestrian 0.25 m (collision at < 0.55 m, which ends the episode). From the per-step robot and
pedestrian positions in ``checkpoints/policy_matrix/eval/<crowd>/<policy>.pkl`` this script recomputes, per episode:

* ``collision_06``: original collision (pedestrian at 0.55 m or static obstacle) OR an active pedestrian's centre
  within 0.6 m of the robot's at any step 1..end_step (the steps the simulator checks);
* ``success_06``: original success AND NOT ``collision_06``;
* ``discomfort_08`` (share of the robot's steps 0..end_step with any active pedestrian centre within 0.8 m) and
  ``discomfort_08_any`` (at least one such step);
* time to goal and SEAN path efficiency on the original subsets and on the 0.6 m subsets (successes@0.6;
  completed episodes without a 0.6 m collision).

Caveat: an episode whose robot came within 0.55-0.6 m of a pedestrian was not terminated, so its trajectory after
that step is one CrowdNav would never have produced. Re-scoring counts it as a collision (and not a success), which
is correct for the binary outcome; the step-share metrics of those episodes include post-contact steps. The
script counts these episodes. Pedestrian positions are stored as float16; the script checks that the stored
positions reproduce every original 0.55 m collision flag.

Cells: mean [95% CI] over 270 scenes x 3 policy seeds (percentile bootstrap, ``report.boot``); Δ: paired difference
to CMA-ES trained in STREAM† (``report.boot_pair``; single-policy rows pair against each of its 3 seeds).
"""
from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

from simplenavsim.policy_matrix import common as C
from simplenavsim.policy_matrix import report as R

CROWDS = ("replay", "socialvae", "stream_nogoal", "social_force", "orca", "stream")
VIEWS = {"six-crowd average": CROWDS, **{k: v for k, v in C.BLOCKS.items()}}
ROWS = {f"cmaes_{s}": (f"CMA-ES, trained in {C.SIM_NAMES[s]}", [f"cmaes_{s}_s{k}" for k in C.SEEDS])
        for s in ("replay", "social_force", "orca", "socialvae", "stream", "stream_nogoal")}
ROWS["v4"] = ("Old v4", ["v4"])
ROWS["default"] = ("Default weights", ["default"])
REF = "cmaes_stream"
COLL, DISC = 0.6, 0.8
MARK = ("<!-- conclusions -->", "<!-- /conclusions -->")
# key, label, scale, digits
METRICS = [("success", "Success % (original, 0.55 m)", 100, 1), ("success_06", "Success % @0.6 m", 100, 1),
           ("collision", "Collision % (original, 0.55 m)", 100, 1), ("collision_06", "Collision % @0.6 m", 100, 1),
           ("discomfort_08", "Discomfort @0.8 m (share of robot steps)", 100, 1),
           ("discomfort_08_any", "Discomfort @0.8 m (% episodes with any step)", 100, 1),
           ("ttg", "Time to goal (s, original successes)", 1, 2), ("ttg_06", "Time to goal (s, successes @0.6)", 1, 2),
           ("peff", "SEAN path efficiency (completed; lower is better)", 1, 3),
           ("peff_06", "SEAN path efficiency (completed, no 0.6 m collision)", 1, 3)]


def rescore(res, scene, sean_fn):
    t = res["traj"]
    B, K = t["robot_v"].shape
    rob = t["robot_pose"][:, None, :, :2].astype(np.float32)
    dist = np.linalg.norm(t["ped_pos"].astype(np.float32) - rob, axis=-1)            # [B, P, K]
    dist = np.where(t["ped_active"] & scene["ped_mask"][..., None], dist, np.inf)
    near = dist.min(1)                                                               # [B, K] nearest centre
    step = np.arange(K)
    live = step[None] <= t["end_step"][:, None]
    checked = live & (step[None] >= 1)
    gap055 = (dist - scene["ped_radius"][..., None] - res["robot_radius"]).min(1)
    g055 = np.where(checked, gap055, np.inf).min(1)
    hit055 = g055 < 0
    m = res["metrics"]
    orig_coll = m["collision"] > 0
    hit06 = ((near < COLL) & checked).any(1)
    coll06 = orig_coll | hit06
    succ = m["success"] > 0
    succ06 = succ & ~coll06
    disc = (near < DISC) & live
    sean = R.sean_for(res, scene, sean_fn)
    completed = np.asarray(sean["completed"]) > 0
    peff = np.asarray(sean["sean_path_efficiency"], float)
    ttg = np.asarray(m["time_to_goal"], float)
    out = {"success": succ.astype(float), "success_06": succ06.astype(float), "collision": orig_coll.astype(float),
           "collision_06": coll06.astype(float), "discomfort_08": disc.sum(1) / live.sum(1),
           "discomfort_08_any": disc.any(1).astype(float),
           "ttg": np.where(succ, ttg, np.nan), "ttg_06": np.where(succ06, ttg, np.nan),
           "peff": np.where(completed, peff, np.nan), "peff_06": np.where(completed & ~coll06, peff, np.nan)}
    check = {"ped_coll_flag": int(np.asarray(t["ped_collision"]).sum()), "ped_coll_recomputed": int(hit055.sum()),
             "mismatch": int((hit055 != np.asarray(t["ped_collision"])).sum()),
             "mismatch_gap_mm": float(np.abs(g055[hit055 != np.asarray(t["ped_collision"])]).max(initial=0) * 1000),
             "new_coll": int((coll06 & ~orig_coll).sum()), "new_coll_success": int((coll06 & ~orig_coll & succ).sum()),
             "step0_06": int(((near[:, 0] < COLL)).sum())}
    return out, check


def load():
    sean_fn, _ = R.load_sean_metrics()
    data, checks = {}, {}
    labels = [l for _, ls in ROWS.values() for l in ls]
    for sim in CROWDS:
        d = C.OUT / "eval" / sim
        scene = pickle.loads((d / "_scenes.pkl").read_bytes())
        for l in labels:
            res = pickle.loads((d / f"{l}.pkl").read_bytes())
            data[(sim, l)], checks[(sim, l)] = rescore(res, scene, sean_fn)
    return data, checks


def arr(data, crowds, labels, key):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([np.stack([data[(c, l)][key] for l in labels]) for c in crowds]), 0)   # [S, N]


def main(out: Path):
    data, checks = load()
    L = ["# Policy matrix re-scored with CrowdNav radii (collision < 0.6 m, discomfort < 0.8 m)", "",
         "Generated by `PYTHONPATH=src python simplenavsim/scripts/policy_matrix_rescore.py` from the saved",
         "evaluation trajectories (`checkpoints/policy_matrix/eval/`, no re-simulation). CrowdNav default",
         "(`crowd_nav/configs/env.config`): robot 0.3 m + human 0.3 m → collision at centre distance < 0.6 m;",
         "discomfort_dist 0.2 m → centre distance < 0.8 m. The matrix ran with robot 0.3 m + pedestrian 0.25 m (collision",
         "at < 0.55 m, episode ends there).", "",
         "* collision@0.6 = original collision (0.55 m or static obstacle) or a pedestrian centre < 0.6 m at any checked",
         "  step 1..end_step; success@0.6 = original success and no collision@0.6.",
         "* discomfort@0.8 = share of the robot's steps 0..end_step with any active pedestrian centre < 0.8 m",
         "  (and % of episodes with at least one such step).",
         "* time to goal / SEAN path efficiency: on the original subsets and on the 0.6 m subsets.",
         "* Cells: mean [95% CI] over 270 scenes × 3 policy seeds (percentile bootstrap, scenes and seeds resampled;",
         "  single-policy rows v4/default: 1 seed); per scene and seed the mean over the view's crowds.",
         "  Δ STREAM† = row − CMA-ES trained in STREAM†, paired on scene and seed (v4/default paired against each",
         "  of its 3 seeds).", ""]
    # data checks
    tot = {k: sum(c[k] for c in checks.values()) for k in next(iter(checks.values()))}
    tot["mismatch_gap_mm"] = max(c["mismatch_gap_mm"] for c in checks.values())
    n_ep = len(checks) * 270
    L += ["## Data check and the near-miss caveat", "",
          f"* Trajectories contain robot pose and every pedestrian position at every step (dt = 0.1 s, 301 steps), so no",
          f"  re-simulation was needed. Recomputing the 0.55 m test from the stored (float16) positions reproduces the",
          f"  simulator's pedestrian-collision flag in {n_ep - tot['mismatch']} / {n_ep} episodes "
          f"({tot['mismatch']} mismatches; {tot['ped_coll_flag']} flagged, {tot['ped_coll_recomputed']} recomputed).",
          f"  Every mismatch has a recomputed surface gap within {tot['mismatch_gap_mm']:.1f} mm of 0 (float16 rounding of the",
          f"  stored positions), so the 0.6 m test is affected only for near-misses within a few mm of 0.6 m.",
          f"  Original collisions are carried over from the simulator's flags, not recomputed.",
          f"* Episodes that become collisions only at 0.6 m (a 0.55–0.6 m near-miss the original run did not terminate):",
          f"  {tot['new_coll']} / {n_ep} ({100 * tot['new_coll'] / n_ep:.2f}%) over the 8 rows × 6 crowds × seeds; "
          f"{tot['new_coll_success']} of them were original successes.",
          f"  For these, steps after the near-miss are not what CrowdNav would have simulated; their outcome is",
          f"  re-scored correctly (collision, not success), but their discomfort share and any downstream crowd",
          f"  behaviour include post-contact steps. All other episodes are rescored exactly.",
          f"* Episodes with a pedestrian already < 0.6 m at step 0 (unchecked by the simulator, ignored here): "
          f"{tot['step0_06']}.", "",
          "New 0.6 m collisions per row and crowd (episodes over 270 scenes × seeds; of which original successes):", "",
          "| Row | " + " | ".join(C.SIM_NAMES[c] for c in CROWDS) + " | total |", "|" + " --- |" * (len(CROWDS) + 2)]
    for g, (desc, labels) in ROWS.items():
        cells = [f"{sum(checks[(c, l)]['new_coll'] for l in labels)} ({sum(checks[(c, l)]['new_coll_success'] for l in labels)})"
                 for c in CROWDS]
        n = sum(checks[(c, l)]['new_coll'] for c in CROWDS for l in labels)
        L.append(f"| {desc} | " + " | ".join(cells) + f" | {n} / {270 * len(labels) * len(CROWDS)} |")
    L.append("")
    # per crowd collision 0.55 vs 0.6
    L += ["## Collision % per evaluation crowd, 0.55 m → 0.6 m (mean over seeds)", "",
          "| Row | " + " | ".join(C.SIM_NAMES[c] for c in CROWDS) + " |", "|" + " --- |" * (len(CROWDS) + 1)]
    for g, (desc, labels) in ROWS.items():
        cells = [f"{100 * np.mean([data[(c, l)]['collision'] for l in labels]):.1f} → "
                 f"{100 * np.mean([data[(c, l)]['collision_06'] for l in labels]):.1f}" for c in CROWDS]
        L.append(f"| {desc} | " + " | ".join(cells) + " |")
    L.append("")
    # main tables
    for key, label, scale, digits in METRICS:
        L += [f"## {label}", "", "| Trained in | " + " | ".join(f"{v} | Δ STREAM†" for v in VIEWS) + " |",
              "|" + " --- |" * (2 * len(VIEWS) + 1)]
        for g, (desc, labels) in ROWS.items():
            cells = []
            for crowds in VIEWS.values():
                a, ref = arr(data, crowds, labels, key), arr(data, crowds, ROWS[REF][1], key)
                cells.append(R.fmt(R.boot(a), scale, digits))
                cells.append("—" if g == REF else R.fmt(R.boot_pair(np.broadcast_to(a, ref.shape), ref), scale, digits))
            L.append(f"| {desc} | " + " | ".join(cells) + " |")
        L.append("")
    # point summary for the conclusions
    L += ["## Point estimates (six-crowd average) and success change 0.55 → 0.6 m", "",
          "| Row | Success | Success@0.6 | Δ success (pt) | Collision | Collision@0.6 | Δ collision (pt) | Discomfort@0.8 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g, (desc, labels) in ROWS.items():
        v = {k: 100 * np.nanmean(arr(data, CROWDS, labels, k)) for k in ("success", "success_06", "collision",
                                                                         "collision_06", "discomfort_08")}
        L.append(f"| {desc} | {v['success']:.1f} | {v['success_06']:.1f} | {v['success_06'] - v['success']:+.1f} | "
                 f"{v['collision']:.1f} | {v['collision_06']:.1f} | {v['collision_06'] - v['collision']:+.1f} | "
                 f"{v['discomfort_08']:.1f} |")
    L.append("")
    # hand-written conclusions between the markers are kept when the file is regenerated
    keep = ""
    if out.exists():
        old = out.read_text()
        if MARK[0] in old and MARK[1] in old:
            keep = old[old.index(MARK[0]):old.index(MARK[1]) + len(MARK[1])]
    keep = keep or f"{MARK[0]}\n## Conclusions\n\n(to be written)\n{MARK[1]}"
    i = L.index("## Data check and the near-miss caveat")
    L[i:i] = [keep, ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else
         Path(__file__).resolve().parents[2] / "docs/results/policy_matrix_2026-11-30/crowdnav_radii.md")
