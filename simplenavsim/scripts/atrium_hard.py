"""D5c: atrium policies on a harder mix, aimed at a decisive comparison of training crowds.

* Scenes (``longsim.atrium``, robot-aware entry on):
  - ``atrium_hard``: dense windows (top quarter of mean people present; synthetic: an arrival rate from the top
    quarter of the training recordings) with the robot's straight route through a standing group or the busiest
    junction (``atrium.hard_route``), 90-s episodes;
  - training mix: 8 standard (``atrium``) + 8 hard synthetic scenes per generation (both 90 s), redrawn every 5;
  - validation: 36 standard + 36 hard recorded windows of the STEPS val recordings (72), every 10 generations;
  - tests: the standard test (60 recorded windows, 60 s; same scenes as ``atrium_policies.py``) and the hard test
    (``--hard-test`` = 72 dense test windows, 90 s).
* Training rows (warm start: the matrix weights of the same seed, as ``atrium_policies.py``; same budget:
  population 24 x 60 generations): Replay, STREAM-dagger v2, rf + sp10 (D7), rfmix + sp10 (D9 robot-aware
  STREAM-rf fine-tuned on THOR-MAGNI with the robot, + D7's delayed speed adapter), seeds 0-2.
* Evaluation: every policy of ``atrium_policies.py`` (matrix warm starts, standard atrium rows incl. rf + sp10
  seeds 0-2, v4) plus the hard-mix rows (``atriumhard`` validated, ``atriumhardfinal`` final mean), in every crowd
  of ``EVAL_CROWDS``, on both tests, with D7's ``decoder.always_social`` fix on (``STREAM_ALWAYS_SOCIAL=1``).

  python simplenavsim/scripts/atrium_hard.py train --crowd rf_sp10 --seed 0
  python simplenavsim/scripts/atrium_hard.py eval --crowd orca --testset hard
  python simplenavsim/scripts/atrium_hard.py report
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
import atrium_policies as AP                                             # noqa: E402

OUT = Path(os.environ.get("ATRIUM_HARD_OUT", ROOT / "runs/long_episodes/atrium_hard"))
RESULTS = AP.RESULTS
TRAIN_CROWDS = ("replay", "stream_v2", "rf_sp10", "rfmix_sp10")
EVAL_CROWDS = ("stream_v2", "orca", "sfm", "replay", "rf", "rf_sp10", "rfmix_sp10", "rfmixro30_sp10")
HELD = ("stream_v2", "orca", "sfm", "replay", "rf_sp10", "rfmix_sp10")   # crowds of the held-out averages
SEEDS = (0, 1, 2)
WARM = {"replay": "matrix_replay", "stream_v2": "matrix_stream_v2", "rf_sp10": "matrix_stream_v2",
        "rfmix_sp10": "matrix_stream_v2"}   # warm-start policy label (matrix STREAM v1 weights for all STREAM rows)
KEYS = ["objective", "success", "collision", "normalized_time", "path_efficiency", "intimate_violation_rate"]


def run_dir(crowd, seed):
    return OUT / f"cmaes_atriumhard_{crowd}_s{seed}"


def cmd_train(args):
    device = AC.device_of(args.device)
    config, env, controller, evaluator = AC.setup(AP.ALL[args.crowd], device, args.max_envs)
    cfg = cmaes_config(config, seed=args.seed, num_generations=args.generations, population_size=args.population,
                       train_per_kind=args.train_per_kind, val_per_kind=args.val_per_kind,
                       kinds=["atrium", "atrium_hard"], duration=args.duration,
                       validate_every=args.validate_every, train_refresh_every=args.refresh)
    warm = PM.ROOT / "checkpoints/policy_matrix/train" / f"cmaes_{AP.MATRIX[args.crowd]}_s{args.seed}" / "best_policy.yaml"
    cfg.initial = {**cfg.initial, **{k: v for k, v in load_policy_file(warm)[1].items() if k in cfg.optimize}}
    out = run_dir(args.crowd, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "setup.json").write_text(json.dumps({"crowd": AP.ALL[args.crowd], "warm_start": str(warm), **vars(cfg)},
                                               indent=1, default=str))
    print(f"train hard mix {args.crowd} s{args.seed} warm start {warm.parent.name} -> {out}", flush=True)
    summary = CMAESTrainer(cfg, evaluator, out).run(resume=True)
    print(json.dumps({"best_val_objective": summary["best"]["val_objective"], "generation": summary["best"]["generation"]}))
    (out / "DONE").write_text("ok\n")


def policies(controller, device):
    out = AP.policy_set(controller, "all", device)
    for crowd in TRAIN_CROWDS:
        for s in SEEDS:
            d = run_dir(crowd, s)
            if (d / "DONE").exists():
                out[f"atriumhard_{crowd}_s{s}"] = {**controller.default_parameters(),
                                                  **load_policy_file(d / "best_policy.yaml")[1]}
                gens = [json.loads(x) for x in (d / "generations.jsonl").read_text().splitlines()]
                last = [r for r in gens if r["kind"] == "train"][-1]
                out[f"atriumhardfinal_{crowd}_s{s}"] = {**controller.default_parameters(), **last["mean_parameters"]}
    return out


def eval_path(crowd, testset):
    # fresh files for both tests (D7's always_social decoder fix is on for these evaluations, STREAM_ALWAYS_SOCIAL=1)
    return OUT / ("eval_std" if testset == "standard" else "eval_hard") / f"{crowd}.csv.gz"


def cmd_eval(args):
    import pandas as pd
    from simplenavsim.policy_matrix.common import metrics_for
    device = AC.device_of(args.device)
    config, env, controller, evaluator = AC.setup(AP.ALL[args.crowd], device, args.max_envs)
    path = eval_path(args.crowd, args.testset)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(path).policy.unique()) if path.exists() else set()
    pol = {k: v for k, v in policies(controller, device).items() if k not in done}
    if not pol:
        print("nothing to evaluate"); return
    if args.testset == "standard":
        scenes = scenario_set("test", ["atrium"], AP_TEST, duration=60.0)
    else:
        scenes = scenario_set("test", ["atrium_hard"], args.hard_test, duration=90.0)
    base = collate(scenes, device)
    cf = rollout(env, base, robot_present=False)
    S, names = len(scenes), list(pol)
    per_chunk = max(1, args.max_envs // S)
    rows = []
    for lo in range(0, len(names), per_chunk):
        chunk = names[lo:lo + per_chunk]
        t = time.time()
        batch = base.repeat(len(chunk))
        params = controller.parameter_tensor([pol[n] for n in chunk for _ in range(S)], batch.size, device)
        run = rollout(env, batch, controller, params)
        m = metrics_for(run, _repeat_rollout(cf, len(chunk)), batch, env)
        for c, name in enumerate(chunk):
            for i, sc in enumerate(scenes):
                r = c * S + i
                rows.append({"crowd": args.crowd, "policy": name, "scene": i, "recording": sc.meta["recording"],
                             "route": sc.meta.get("route", "random"),
                             **{k: float(m[k][r]) for k in AP.METRICS if k in m}})
        print(f"{args.crowd}/{args.testset}: {len(chunk)} policies x {S} scenes in {time.time() - t:.0f} s", flush=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new])
    new.to_csv(path, index=False)


AP_TEST = 60


# ----------------------------------------------------------------------------- report

def load(testset):
    import pandas as pd
    ev = pd.concat([pd.read_csv(eval_path(c, testset)) for c in EVAL_CROWDS if eval_path(c, testset).exists()])
    ev = ev[ev.crowd.isin(EVAL_CROWDS)].copy()
    ev["kind"], ev["train_crowd"], ev["seed"] = zip(*ev.policy.map(AP.family))
    return ev


def cmd_report(args):
    import pandas as pd
    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    lev, held, pairs = [], [], []
    for testset in ("standard", "hard"):
        ev = load(testset)
        have = set(ev.policy)
        # levels: every policy family (seeds pooled) in every crowd
        ev["fam"] = ev.policy.str.replace(r"_s\d$", "", regex=True)
        for (fam, crowd), g in ev.groupby(["fam", "crowd"]):
            per = g.groupby(["recording", "scene"])[KEYS].mean().reset_index()
            for k in KEYS:
                est, lo, hi = AP.boot({r: gg[k].to_numpy() for r, gg in per.groupby("recording")})
                lev.append({"testset": testset, "policy": fam, "eval_crowd": crowd, "metric": k, "value": est,
                            "lo": lo, "hi": hi, "n_policies": g.policy.nunique()})
        # held-out averages (training crowd excluded) and Replay-recorded, per family, seeds pooled
        for (kind, tc), g in ev[ev.kind != "v4"].groupby(["kind", "train_crowd"]):
            for evname, evset in (("held_out_avg", [c for c in HELD if c != tc]), ("replay_recorded", ["replay"])):
                gg = g[g.crowd.isin(evset)]
                per = gg.groupby(["recording", "scene"])[KEYS].mean().reset_index()
                for k in KEYS:
                    est, lo, hi = AP.boot({r: x[k].to_numpy() for r, x in per.groupby("recording")})
                    held.append({"testset": testset, "kind": kind, "train_crowd": tc, "eval": evname, "metric": k,
                                 "value": est, "lo": lo, "hi": hi, "seeds": g.seed.nunique()})
        v4 = ev[ev.kind == "v4"]
        per = v4[v4.crowd.isin(HELD)].groupby(["recording", "scene"])[KEYS].mean().reset_index()
        for k in KEYS:
            est, lo, hi = AP.boot({r: x[k].to_numpy() for r, x in per.groupby("recording")})
            held.append({"testset": testset, "kind": "v4", "train_crowd": "-", "eval": "held_out_avg", "metric": k,
                         "value": est, "lo": lo, "hi": hi, "seeds": 0})

        def paired(a_fmt, b_fmt, label, evset):
            seeds = [s for s in SEEDS if a_fmt.format(s=s) in have and b_fmt.format(s=s) in have]
            for s_ in seeds + (["pooled"] if len(seeds) > 1 else []):
                ss = seeds if s_ == "pooled" else [s_]
                ga = ev[ev.policy.isin([a_fmt.format(s=x) for x in ss]) & ev.crowd.isin(evset)]
                gb = ev[ev.policy.isin([b_fmt.format(s=x) for x in ss]) & ev.crowd.isin(evset)]
                d = (ga.groupby(["recording", "scene"])[KEYS].mean() - gb.groupby(["recording", "scene"])[KEYS].mean()).dropna().reset_index()
                if d.empty:
                    continue
                for k in KEYS:
                    est, lo, hi = AP.boot({r: x[k].to_numpy() for r, x in d.groupby("recording")})
                    pairs.append({"testset": testset, "comparison": label, "seed": str(s_), "eval_crowds": ",".join(evset),
                                  "metric": k, "diff": est, "lo": lo, "hi": hi})

        for tc in TRAIN_CROWDS:
            held_x = [c for c in HELD if c != tc]
            w = WARM[tc]
            paired(f"atriumhard_{tc}_s{{s}}", f"{w}_s{{s}}", f"atriumhard_{tc} - warm start", held_x)
            paired(f"atriumhardfinal_{tc}_s{{s}}", f"{w}_s{{s}}", f"atriumhardfinal_{tc} - warm start", held_x)
            paired(f"atriumhard_{tc}_s{{s}}", f"atrium_{tc}_s{{s}}", f"atriumhard_{tc} - atrium_{tc}", held_x)
        paired("atrium_rf_sp10_s{s}", "matrix_stream_v2_s{s}", "atrium_rf_sp10 - warm start",
               [c for c in HELD if c != "rf_sp10"])
        for kind in ("atriumhard", "atriumhardfinal", "atrium", "matrix"):
            for i, a in enumerate(TRAIN_CROWDS + ("orca", "sfm")):
                for b in (TRAIN_CROWDS + ("orca", "sfm"))[i + 1:]:
                    evset = [c for c in HELD if c not in (a, b)]
                    paired(f"{kind}_{a}_s{{s}}", f"{kind}_{b}_s{{s}}", f"{kind}_{a} - {kind}_{b}", evset)
                    paired(f"{kind}_{a}_s{{s}}", f"{kind}_{b}_s{{s}}", f"{kind}_{a} - {kind}_{b}", ["replay"])
    P = pd.DataFrame(pairs)
    if not P.empty:   # claim rule: same sign in all 3 seeds (and how many seed CIs exclude 0)
        per_seed = P[P.seed != "pooled"]
        g = per_seed.groupby(["testset", "comparison", "eval_crowds", "metric"])
        claim = g.apply(lambda x: pd.Series({
            "n_seeds": len(x), "same_sign": len(x) == 3 and (np.sign(x["diff"]).nunique() == 1) and (x["diff"] != 0).all(),
            "n_ci_excl_0": int(((x.lo > 0) | (x.hi < 0)).sum())})).reset_index()
        P = P.merge(claim, on=["testset", "comparison", "eval_crowds", "metric"], how="left")
    pd.DataFrame(lev).to_csv(tables / "atrium_hard_levels.csv", index=False)
    pd.DataFrame(held).to_csv(tables / "atrium_hard_heldout.csv", index=False)
    P.to_csv(tables / "atrium_hard_paired.csv", index=False)
    gens = []
    for d in sorted(list(OUT.glob("cmaes_atriumhard_*")) + list(AP.OUT.glob("cmaes_atrium_rf_sp10_s*"))):
        f = d / "generations.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                gens.append({"run": d.name, "generation": r["generation"], "kind": r["kind"], "candidate": r.get("candidate"),
                             "seconds": r.get("seconds"), "objective_best": r.get("objective_best"),
                             "objective_mean": r.get("objective_mean"), "val_objective": r.get("val_objective")})
    pd.DataFrame(gens).to_csv(tables / "atrium_hard_training.csv", index=False)
    print("report:", tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("eval", cmd_eval), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--crowd", choices=list(AP.ALL), default="stream_v2")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--max-envs", type=int, default=4096)
        p.add_argument("--duration", type=float, default=90.0)
        p.add_argument("--generations", type=int, default=60)
        p.add_argument("--population", type=int, default=24)
        p.add_argument("--train-per-kind", type=int, default=8)
        p.add_argument("--val-per-kind", type=int, default=36)
        p.add_argument("--validate-every", type=int, default=10)
        p.add_argument("--refresh", type=int, default=5)
        p.add_argument("--testset", choices=("standard", "hard"), default="hard")
        p.add_argument("--hard-test", type=int, default=72)
        p.set_defaults(fn=fn)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
