"""Atrium robot policies (D5b): CMA-ES on atrium scenes, warm-started from the policy-matrix CMA-ES weights,
for four training crowds, then a cross-crowd evaluation on held-out recorded atrium windows.

* Training crowds (``CROWDS``): STREAM-dagger v2 (``ep_rft_tsg_v2_s1``, overlap hinge; crowd model seed 1),
  ORCA, SFM, Replay. Warm start: matrix ``cmaes_<sim>_s<seed>`` (sim = stream / orca / social_force / replay;
  there is no matrix policy trained in STREAM v2, so its warm start is the STREAM-dagger v1 matrix policy).
* Scenes (``longsim.atrium``, robot-aware entry on): train = synthetic spawning from STEPS training tracks;
  validation = recorded windows of the STEPS val recordings; test = recorded windows of the test recordings.
  60-s episodes, robot start/goal 8-14 m apart in the camera coverage.
* Budget (reduced from the matrix's population 32 x 200 generations x 72 scenes): population 24, 60
  generations, 16 training scenes per generation (redrawn every 5), validation on 24 scenes every 10
  generations; the best validated candidate (the warm start included) is kept. Matrix objective J.
* Evaluation: every policy (atrium-trained, its matrix warm start, the v4 defaults) on the same ``--test``
  recorded test windows in every crowd. The Replay crowd on recorded windows is the recorded humans
  ("Replay-recorded"). Per-episode metrics; paired bootstrap CIs over recordings.

  python simplenavsim/scripts/atrium_policies.py train --crowd stream_v2 --seed 0
  python simplenavsim/scripts/atrium_policies.py eval  --crowd orca --policies seed0
  python simplenavsim/scripts/atrium_policies.py report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from simplenavsim.cli import cmaes_config                                # noqa: E402
from simplenavsim.core.rollout import rollout                            # noqa: E402
from simplenavsim.core.scenarios import collate, scenario_set            # noqa: E402
from simplenavsim.optimization.cmaes import CMAESTrainer                 # noqa: E402
from simplenavsim.optimization.evaluator import _repeat_rollout          # noqa: E402
from simplenavsim.policies.base import load_policy_file                  # noqa: E402
from simplenavsim.policy_matrix import common as PM                      # noqa: E402

import atrium_cmaes as AC                                                # noqa: E402

OUT = Path(os.environ.get("ATRIUM_POLICIES_OUT", ROOT / "runs/long_episodes/atrium_policies"))
RESULTS = ROOT / "docs/results/long_episodes_2026-12-07"
CROWDS = {"stream_v2": "stream_v2_s1", "orca": "orca", "sfm": "sfm", "replay": "replay"}   # label -> make_crowd
# evaluation-only crowds (not training crowds, not in held-out averages): D7's realism-first STREAM (rf), without
# and with its test-time preferred-speed adapter (patience 0 = immediate, 5 = after 5 slow re-forecasts)
EXTRA = {"rf": "stream_rf_s1", "rf_sp": "streamsp_stream_rf_s1", "rf_sp5": "streamsp5_stream_rf_s1",
         "rf_sp10": "streamsp10_stream_rf_s1",    # rf_sp10 = D7's recommended simulator (rf + delayed adapter, N = 10)
         "rfmix_sp10": "streamsp10_stream_rfmix_s1",  # D9 robot-aware STREAM-rf + THOR mix fine-tune, + sp10
         "rfmixro30_sp10": "streamsp10_stream_rfmixro30_s1"}  # D9 recommended: + robot overlap hinge 30 (weights-v6)
EXTRA_TRAIN = {"rf_sp10": (0, 1, 2)}   # extra training row(s): crowd -> seeds (warm start: the matrix STREAM policy)
ALL = {**CROWDS, **EXTRA}
MATRIX = {"stream_v2": "stream", "orca": "orca", "sfm": "social_force", "replay": "replay",
          "rf_sp10": "stream", "rfmix_sp10": "stream"}  # label -> matrix sim (warm start)
SEEDS = (0, 1, 2)
METRICS = ("objective", "success", "collision", "timeout", "normalized_time", "time_to_goal", "path_efficiency",
           "SPL", "intimate_violation_rate", "personal_violation_rate", "disruption_local")


def run_dir(crowd: str, seed: int) -> Path:
    return OUT / f"cmaes_atrium_{crowd}_s{seed}"


def cmd_train(args):
    device = AC.device_of(args.device)
    config, env, controller, evaluator = AC.setup(ALL[args.crowd], device, args.max_envs)
    cfg = cmaes_config(config, seed=args.seed, num_generations=args.generations, population_size=args.population,
                       train_per_kind=args.train_scenes, val_per_kind=args.val_scenes, kinds=["atrium"],
                       duration=args.duration, validate_every=args.validate_every, train_refresh_every=args.refresh)
    warm = PM.ROOT / "checkpoints/policy_matrix/train" / f"cmaes_{MATRIX[args.crowd]}_s{args.seed}" / "best_policy.yaml"
    cfg.initial = {**cfg.initial, **{k: v for k, v in load_policy_file(warm)[1].items() if k in cfg.optimize}}
    out = run_dir(args.crowd, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "setup.json").write_text(json.dumps({"crowd": ALL[args.crowd], "warm_start": str(warm), **vars(cfg)},
                                               indent=1, default=str))
    print(f"train {args.crowd} s{args.seed} warm start {warm.parent.name} -> {out}", flush=True)
    summary = CMAESTrainer(cfg, evaluator, out).run(resume=True)
    print(json.dumps({"best_val_objective": summary["best"]["val_objective"], "generation": summary["best"]["generation"]}))
    (out / "DONE").write_text("ok\n")


def policy_set(controller, which: str, device) -> dict[str, dict]:
    """``seed0`` | ``all``: atrium-trained policies (finished runs), their matrix warm starts, v4 defaults."""
    seeds = (0,) if which == "seed0" else SEEDS
    out = {"v4_default": controller.default_parameters()}
    for crowd in CROWDS:
        for s in seeds:
            out[f"matrix_{crowd}_s{s}"] = PM.build_policy(f"cmaes_{MATRIX[crowd]}_s{s}", controller, [], device)[1]
            best = run_dir(crowd, s) / "best_policy.yaml"
            if (run_dir(crowd, s) / "DONE").exists():
                out[f"atrium_{crowd}_s{s}"] = {**controller.default_parameters(), **load_policy_file(best)[1]}
                # the final CMA-ES mean (no validation selection): what atrium training itself produced
                last = [json.loads(x) for x in (run_dir(crowd, s) / "generations.jsonl").read_text().splitlines()]
                last = [r for r in last if r["kind"] == "train"][-1]
                out[f"atriumfinal_{crowd}_s{s}"] = {**controller.default_parameters(), **last["mean_parameters"]}
    for crowd, seeds_x in EXTRA_TRAIN.items():
        for s in seeds_x:
            if (run_dir(crowd, s) / "DONE").exists():
                best = run_dir(crowd, s) / "best_policy.yaml"
                out[f"atrium_{crowd}_s{s}"] = {**controller.default_parameters(), **load_policy_file(best)[1]}
                last = [json.loads(x) for x in (run_dir(crowd, s) / "generations.jsonl").read_text().splitlines()]
                last = [r for r in last if r["kind"] == "train"][-1]
                out[f"atriumfinal_{crowd}_s{s}"] = {**controller.default_parameters(), **last["mean_parameters"]}
    return out


def cmd_eval(args):
    import pandas as pd
    from simplenavsim.policy_matrix.common import metrics_for
    device = AC.device_of(args.device)
    config, env, controller, evaluator = AC.setup(ALL[args.crowd], device, args.max_envs)
    path = OUT / "eval" / f"{args.crowd}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(path).policy.unique()) if path.exists() else set()
    policies = {k: v for k, v in policy_set(controller, args.policies, device).items() if k not in done}
    if not policies:
        print("nothing to evaluate"); return
    scenes = scenario_set("test", ["atrium"], args.test, duration=args.duration)
    base = collate(scenes, device)
    cf = rollout(env, base, robot_present=False)
    S = len(scenes)
    names = list(policies)
    per_chunk = max(1, args.max_envs // S)
    rows = []
    for lo in range(0, len(names), per_chunk):
        chunk = names[lo:lo + per_chunk]
        t = time.time()
        batch = base.repeat(len(chunk))
        params = controller.parameter_tensor([policies[n] for n in chunk for _ in range(S)], batch.size, device)
        run = rollout(env, batch, controller, params)
        m = metrics_for(run, _repeat_rollout(cf, len(chunk)), batch, env)
        for c, name in enumerate(chunk):
            for i, sc in enumerate(scenes):
                r = c * S + i
                rows.append({"crowd": args.crowd, "policy": name, "scene": i, "recording": sc.meta["recording"],
                             **{k: float(m[k][r]) for k in METRICS if k in m}})
        print(f"{args.crowd}: {len(chunk)} policies x {S} scenes in {time.time() - t:.0f} s", flush=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new])
    new.to_csv(path, index=False)


# ----------------------------------------------------------------------------- report

def boot(values: dict, n=2000, seed=0):
    """Mean over scenes with a 95 % bootstrap CI over recordings. ``values``: recording -> array."""
    rng = np.random.default_rng(seed)
    values = {r: v for r, v in values.items() if len(v)}
    if not values:
        return float("nan"), float("nan"), float("nan")
    recs = list(values)
    est = float(np.mean(np.concatenate([values[r] for r in recs])))
    bs = [np.mean(np.concatenate([values[r] for r in rng.choice(recs, len(recs))])) for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


def family(policy: str):
    """("atrium" | "matrix" | "v4", training crowd, seed)."""
    if policy == "v4_default":
        return "v4", None, None
    kind, rest = policy.split("_", 1)
    crowd, _, s = rest.rpartition("_s")
    return kind, crowd, int(s)


def cmd_report(args):
    import pandas as pd
    ev = pd.concat([pd.read_csv(p) for p in sorted((OUT / "eval").glob("*.csv.gz"))])
    extra = ev[ev.crowd.isin(EXTRA)]
    ev = ev[ev.crowd.isin(CROWDS)]
    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    ev.to_csv(tables / "atrium_policies_per_episode.csv.gz", index=False)
    keys = ["objective", "success", "collision", "normalized_time", "path_efficiency", "intimate_violation_rate"]
    rows = []
    # 1) every policy in every crowd
    for (crowd, policy), g in ev.groupby(["crowd", "policy"]):
        for k in keys:
            est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in g.groupby("recording")})
            rows.append({"policy": policy, "eval_crowd": crowd, "metric": k, "value": est, "lo": lo, "hi": hi})
    for (crowd, policy), g in extra.groupby(["crowd", "policy"]):
        for k in keys:
            est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in g.groupby("recording")})
            rows.append({"policy": policy, "eval_crowd": crowd, "metric": k, "value": est, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(tables / "atrium_policies_levels.csv", index=False)
    if not extra.empty:   # extra crowds: per training-crowd family, seeds pooled
        extra = extra.copy()
        extra["kind"], extra["train_crowd"], extra["seed"] = zip(*extra.policy.map(family))
        xr = []
        for (crowd, kind, tc), g in extra.groupby(["crowd", "kind", "train_crowd"], dropna=False):
            per = g.groupby(["recording", "scene"])[keys].mean().reset_index()
            for k in keys:
                est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in per.groupby("recording")})
                xr.append({"eval_crowd": crowd, "kind": kind, "train_crowd": tc, "metric": k, "value": est,
                           "lo": lo, "hi": hi})
        for crowd in extra.crowd.unique():   # STREAM v2-trained minus each other training crowd, per seed + pooled
            e = extra[extra.crowd == crowd]
            for kind in ("atrium", "atriumfinal", "matrix"):
                for other in [c for c in CROWDS if c != "stream_v2"]:
                    for s_ in list(SEEDS) + ["pooled"]:
                        ss = SEEDS if s_ == "pooled" else (s_,)
                        a = e[e.policy.isin([f"{kind}_stream_v2_s{x}" for x in ss])].groupby(["recording", "scene"])[keys].mean()
                        b = e[e.policy.isin([f"{kind}_{other}_s{x}" for x in ss])].groupby(["recording", "scene"])[keys].mean()
                        d = (a - b).dropna().reset_index()
                        if d.empty:
                            continue
                        for k in keys:
                            est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in d.groupby("recording")})
                            xr.append({"eval_crowd": crowd, "kind": "paired", "train_crowd": f"{kind}_stream_v2 - {kind}_{other}",
                                       "seed": str(s_), "metric": k, "value": est, "lo": lo, "hi": hi})
        pd.DataFrame(xr).to_csv(tables / "atrium_policies_extra_crowds.csv", index=False)
    # 2) held-out-crowd averages per training crowd (atrium and matrix families), pooled over seeds:
    #    per scene, average over the eval crowds != training crowd (and the seed's policies), then bootstrap
    rows = []
    ev["kind"], ev["train_crowd"], ev["seed"] = zip(*ev.policy.map(family))
    crowds = list(CROWDS)
    for kind in ("atrium", "atriumfinal", "matrix"):
        for tc in crowds + list(EXTRA_TRAIN):
            g = ev[(ev.kind == kind) & (ev.train_crowd == tc) & (ev.crowd != tc)]
            if g.empty:
                continue
            per = g.groupby(["recording", "scene"])[keys].mean().reset_index()
            for k in keys:
                est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in per.groupby("recording")})
                rows.append({"kind": kind, "train_crowd": tc, "eval": "held_out_avg", "metric": k, "value": est,
                             "lo": lo, "hi": hi, "seeds": sorted(g.seed.unique().tolist())})
            g2 = ev[(ev.kind == kind) & (ev.train_crowd == tc) & (ev.crowd == "replay")]
            per2 = g2.groupby(["recording", "scene"])[keys].mean().reset_index()
            for k in keys:
                est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in per2.groupby("recording")})
                rows.append({"kind": kind, "train_crowd": tc, "eval": "replay_recorded", "metric": k, "value": est,
                             "lo": lo, "hi": hi, "seeds": sorted(g2.seed.unique().tolist())})
    v4 = ev[ev.kind == "v4"]
    for ec in ["held_out_all"] + crowds:
        g = v4 if ec == "held_out_all" else v4[v4.crowd == ec]
        per = g.groupby(["recording", "scene"])[keys].mean().reset_index()
        for k in keys:
            est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in per.groupby("recording")})
            rows.append({"kind": "v4", "train_crowd": "-", "eval": ec, "metric": k, "value": est, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(tables / "atrium_policies_heldout.csv", index=False)
    # 3) paired differences (same scenes, same eval crowds), per seed and pooled:
    #    a) atrium-trained - its matrix warm start, on the held-out crowds;
    #    b) atrium STREAM v2 - atrium X on the crowds held out for both (crowds not in {stream_v2, X}) + Replay-recorded
    rows = []

    def paired(a, b, label, seeds, evset):
        ga, gb = ev[ev.policy.isin(a) & ev.crowd.isin(evset)], ev[ev.policy.isin(b) & ev.crowd.isin(evset)]
        pa = ga.groupby(["recording", "scene"])[keys].mean()
        pb = gb.groupby(["recording", "scene"])[keys].mean()
        d = (pa - pb).dropna().reset_index()
        if d.empty:
            return
        for k in keys:
            est, lo, hi = boot({r: gg[k].to_numpy() for r, gg in d.groupby("recording")})
            rows.append({"comparison": label, "seeds": seeds, "eval_crowds": ",".join(evset), "metric": k,
                         "diff": est, "lo": lo, "hi": hi})

    have = lambda p: p in set(ev.policy)
    for tc in crowds:
        held = [c for c in crowds if c != tc]
        for s in SEEDS:
            if have(f"atrium_{tc}_s{s}"):
                paired([f"atrium_{tc}_s{s}"], [f"matrix_{tc}_s{s}"], f"atrium_{tc} - matrix_{tc}", str(s), held)
        ss = [s for s in SEEDS if have(f"atrium_{tc}_s{s}")]
        if len(ss) > 1:
            paired([f"atrium_{tc}_s{s}" for s in ss], [f"matrix_{tc}_s{s}" for s in ss], f"atrium_{tc} - matrix_{tc}",
                   "pooled", held)
        for s in SEEDS:
            if have(f"atriumfinal_{tc}_s{s}"):
                paired([f"atriumfinal_{tc}_s{s}"], [f"matrix_{tc}_s{s}"], f"atriumfinal_{tc} - matrix_{tc}", str(s), held)
                paired([f"atriumfinal_{tc}_s{s}"], [f"matrix_{tc}_s{s}"], f"atriumfinal_{tc} - matrix_{tc}", str(s), [tc])
        ss = [s for s in SEEDS if have(f"atriumfinal_{tc}_s{s}")]
        if len(ss) > 1:
            paired([f"atriumfinal_{tc}_s{s}" for s in ss], [f"matrix_{tc}_s{s}" for s in ss],
                   f"atriumfinal_{tc} - matrix_{tc}", "pooled", held)
    for kind in ("atrium", "atriumfinal", "matrix"):
        for other in crowds[1:]:
            evset = [c for c in crowds if c not in ("stream_v2", other)]
            ss = [s for s in SEEDS if have(f"{kind}_stream_v2_s{s}") and have(f"{kind}_{other}_s{s}")]
            for s in ss:
                paired([f"{kind}_stream_v2_s{s}"], [f"{kind}_{other}_s{s}"], f"{kind}_stream_v2 - {kind}_{other}",
                       str(s), evset)
            if len(ss) > 1:
                paired([f"{kind}_stream_v2_s{s}" for s in ss], [f"{kind}_{other}_s{s}" for s in ss],
                       f"{kind}_stream_v2 - {kind}_{other}", "pooled", evset)
    for other in []:
        evset = [c for c in crowds if c not in ("stream_v2", other)]
        for s in SEEDS:
            if have(f"atrium_stream_v2_s{s}") and have(f"atrium_{other}_s{s}"):
                paired([f"atrium_stream_v2_s{s}"], [f"atrium_{other}_s{s}"], f"atrium_stream_v2 - atrium_{other}",
                       str(s), evset)
                paired([f"atrium_stream_v2_s{s}"], [f"atrium_{other}_s{s}"], f"atrium_stream_v2 - atrium_{other}",
                       str(s), ["replay"] if other != "replay" else ["replay"])
        ss = [s for s in SEEDS if have(f"atrium_stream_v2_s{s}") and have(f"atrium_{other}_s{s}")]
        if len(ss) > 1:
            paired([f"atrium_stream_v2_s{s}" for s in ss], [f"atrium_{other}_s{s}" for s in ss],
                   f"atrium_stream_v2 - atrium_{other}", "pooled", evset)
    for kind in ("atrium", "atriumfinal"):   # the rf + sp10-trained row (seed 0): vs its warm start and vs STREAM v2
        if have(f"{kind}_rf_sp10_s0"):
            paired([f"{kind}_rf_sp10_s0"], ["matrix_stream_v2_s0"], f"{kind}_rf_sp10 - matrix_stream (warm start)", "0", crowds)
            paired([f"{kind}_rf_sp10_s0"], [f"{kind}_stream_v2_s0"], f"{kind}_rf_sp10 - {kind}_stream_v2", "0", crowds)
    pd.DataFrame(rows).to_csv(tables / "atrium_policies_paired.csv", index=False)
    # 4) training curves / timing
    gens = []
    for d in sorted(OUT.glob("cmaes_atrium_*")):
        f = d / "generations.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            gens.append({"run": d.name, "generation": r["generation"], "kind": r["kind"],
                         "candidate": r.get("candidate"), "seconds": r.get("seconds"),
                         "objective_best": r.get("objective_best"), "objective_mean": r.get("objective_mean"),
                         "val_objective": r.get("val_objective")})
    pd.DataFrame(gens).to_csv(tables / "atrium_policies_training.csv", index=False)
    print("report:", tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("eval", cmd_eval), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--crowd", choices=list(ALL), default="stream_v2")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--max-envs", type=int, default=4096)
        p.add_argument("--duration", type=float, default=60.0)
        p.add_argument("--generations", type=int, default=60)
        p.add_argument("--population", type=int, default=24)
        p.add_argument("--train-scenes", type=int, default=16)
        p.add_argument("--val-scenes", type=int, default=24)
        p.add_argument("--validate-every", type=int, default=10)
        p.add_argument("--refresh", type=int, default=5)
        p.add_argument("--test", type=int, default=60)
        p.add_argument("--policies", choices=("seed0", "all"), default="all")
        p.set_defaults(fn=fn)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
