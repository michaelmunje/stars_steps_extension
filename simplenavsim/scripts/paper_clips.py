"""Preference-study clips (schema v1.0) from the paper closed-loop runs (``paper_bench.py``).

Matched clips: for every scenario, every model starts from the identical initial state (observed history of the
cohort) and identical goals; all are rendered with the same view, style and frame rate (``realism.render``), with
opaque clip ids and no labels. Models: ``ground_truth`` (replay of the recording), ``sfm`` / ``orca`` (oracle goal),
``socialvae`` (rolled out, predict 12 / execute 4), ``stream_goal`` (STREAM-goal, model seed 1). Rollout seed 0 of
every model. Shown agents: the cohort members with a full 3.2 s history whose recorded track covers the clip
(as in the benchmark's render stage), so no agent appears or vanishes mid-clip.

Attention checks: extra scenarios (not in the main set) pairing the replay with a deliberately degraded clip
(constant velocity with no interaction, chosen where two shown agents overlap, < 0.2 m), marked
``"attention_check": true`` on the scenario and the clip.

    python simplenavsim/scripts/paper_clips.py --out /scratch/09865/mmunje/stars-simulator-preference-study/study_v1
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as P  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import render as R  # noqa: E402

RUN = P.REPO / "results/paper_runs_2026-11-27"
CLIP_S = 10.0
H = int(round(CLIP_S / D.DT))      # 25 steps
MODELS = {"ground_truth": "ground_truth_r0", "sfm": "sfm_r0", "orca": "orca_r0", "socialvae": "socialvae_r0",
          "stars_stream_goal": "stream_goal_s1_r0"}
PER_SET = {"ethucy": 18, "steps": 8}
ATTENTION = 3
MAX_SHOWN = 30
MIN_SHOWN = 3          # ETH/UCY is sparse: >= 4 pedestrians covering 10 s leaves only 18 eligible windows
MIN_SHOWN_FRAC = 0.5


def shown(w):
    return w.scored(H) if w.steps >= H else np.zeros(len(w.agent_ids), bool)


def eligible(w):
    s = shown(w)
    return w.steps >= H and MIN_SHOWN <= s.sum() <= MAX_SHOWN and s.mean() >= MIN_SHOWN_FRAC


def pick(wins, count, rng, exclude=()):
    """Seeded draws spread over datasets / recordings."""
    pool = [w for w in wins if eligible(w) and w.scene_id not in exclude]
    groups = {}
    for w in pool:
        groups.setdefault(w.dataset if w.dataset != "steps" else w.recording, []).append(w)
    keys = sorted(groups)
    chosen, i = [], 0
    order = {k: list(rng.permutation(len(groups[k]))) for k in keys}
    while len(chosen) < count and any(order.values()):
        k = keys[i % len(keys)]
        if order[k]:
            w = groups[k][order[k].pop(0)]
            if all(abs(w.start - c.start) >= 50 or w.recording != c.recording for c in chosen):   # >= 20 s apart
                chosen.append(w)
        i += 1
    return chosen


def scenario_id(w):
    rec = {"univ": w.recording.replace("students", "s") + "-", "steps": w.recording.replace("atrium_", "")[:13] + "-"}
    return f"{w.dataset}-{rec.get(w.dataset, '')}{w.t0:04d}"


def panel(w, traj):
    s = shown(w)
    return np.concatenate([w.obs[s], traj[s, :H]], 1)


def min_pair_distance(p):
    if len(p) < 2:
        return np.inf
    d = np.linalg.norm(p[:, None, D.OBS:] - p[None, :, D.OBS:], axis=-1)
    d[np.arange(len(p)), np.arange(len(p))] = np.inf
    return float(d.min())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="smoke test: scenarios per set")
    args = ap.parse_args()
    (args.out / "clips").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cfg = R.render_config()
    cfg_dur = {**cfg}
    scenarios, metrics, index = [], [], []
    for set_name, count in PER_SET.items():
        wins = P.window_set(set_name)
        tdir = RUN / set_name / "trajectories"
        trajs = {m: np.load(tdir / f"{f}.npz") for m, f in MODELS.items()}
        cv = np.load(tdir / "cv_r0.npz")
        chosen = pick(wins, args.limit or count, rng)
        att = []
        if set_name == "ethucy":   # attention checks: CV overlaps (< 0.2 m) among shown agents
            pool = [w for w in wins if eligible(w) and w.scene_id not in {c.scene_id for c in chosen}
                    and min_pair_distance(panel(w, cv[w.scene_id])) < 0.2 and min_pair_distance(panel(w, w.future)) > 0.3]
            att = [pool[i] for i in sorted(rng.choice(len(pool), min(ATTENTION, len(pool)), replace=False))]
        for w, is_att in [(w, False) for w in chosen] + [(w, True) for w in att]:
            s = shown(w)
            models = {"ground_truth": trajs["ground_truth"], "attention_cv": cv} if is_att else trajs
            paths = {m: panel(w, t[w.scene_id]) for m, t in models.items()}
            view = R.bounds(np.concatenate(list(paths.values()), 0))
            sid = scenario_id(w) + ("-ac" if is_att else "")
            ih = R.init_hash(w.agent_ids[s], w.obs[s], w.goal[s])
            clips = []
            for m, p in paths.items():
                cid = "c_" + hashlib.sha256(f"study_v1/{sid}/{m}/0".encode()).hexdigest()[:8]
                mp4, gif = args.out / "clips" / f"{cid}.mp4", args.out / "clips" / f"{cid}.gif"
                if not mp4.exists():
                    R.animate([p], view, CLIP_S, mp4, gif)
                clip = {"clip_id": cid, "model": m, "seed": 0, "mp4": f"clips/{cid}.mp4", "gif": f"clips/{cid}.gif",
                        "duration_s": CLIP_S, "fps": cfg["fps"], "init_hash": ih, "render_config_hash": cfg["render_config_hash"]}
                if m == "attention_cv":
                    clip.update(attention_check=True, degradation="constant velocity, no interaction (agents overlap)")
                clips.append(clip)
                gt = paths["ground_truth"][:, D.OBS:]
                err = np.linalg.norm(p[:, D.OBS:] - gt, axis=-1)
                metrics.append({"scenario_id": sid, "model": m, "ade": float(err.mean()), "fde": float(err[:, -1].mean()),
                                "min_pair_distance": min_pair_distance(p), "attention_check": is_att})
            scen = {"scenario_id": sid, "dataset": w.dataset, "recording": w.recording, "start_frame": int(w.t0),
                    "start_time_s": round(w.t0 * D.DT, 3), "num_pedestrians": int(s.sum()), "horizon_s": CLIP_S,
                    "sim_dt": D.DT, "goal_rule": "last recorded position of each track (oracle; given to SFM, ORCA and STREAM-goal)",
                    "bounds_m": view, "init_hash": ih, "counterfactual": None, "clips": clips,
                    "source_set": set_name, "attention_check": is_att}
            scenarios.append(scen)
            index.append({"scenario_id": sid, "scene_id": w.scene_id, "set": set_name, "cohort": len(w.agent_ids),
                          "shown": int(s.sum()), "attention_check": is_att})
            print(sid, len(clips), flush=True)
    manifest = {"schema_version": "1.0", "benchmark_run_id": "paper_runs_2026-11-27/study_v1",
                "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "study_type": "factual",
                "render": cfg_dur, "scenarios": scenarios,
                "notes": {"models": {"ground_truth": "Replay (real recording)", "sfm": "SFM, oracle goal (calibrated)",
                                     "orca": "ORCA, oracle goal (calibrated)", "socialvae": "SocialVAE rolled out (@4)",
                                     "stars_stream_goal": "STREAM goal-conditioned (model seed 1)",
                                     "attention_cv": "attention check: degraded constant-velocity clip"},
                          "attention_check_scenarios": [s["scenario_id"] for s in scenarios if s["attention_check"]]}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    pd.DataFrame(metrics).to_csv(args.out / "clip_metrics.csv", index=False)
    pd.DataFrame(index).to_csv(args.out / "scenario_index.csv", index=False)
    print(f"{len(scenarios)} scenarios, {sum(len(s['clips']) for s in scenarios)} clips")


if __name__ == "__main__":
    main()
