"""CMA-ES pilot on atrium scenes (D5 follow-up): the policy-matrix CMA-ES (v4 arc planner, 11 weights, matrix
objective incl. disruption vs. the robot-absent counterfactual) trained in ``atrium`` scenes, then evaluated on
held-out recorded atrium windows. Pipeline check with timing, not a result.

* train: ``scenario_set("train", ["atrium"], ...)`` = synthetic spawning from STEPS training tracks (fresh draw
  every ``--refresh`` generations); validation: recorded windows of the STEPS *val* recordings; test: recorded
  windows of the *test* recordings (``--test`` scenes).
* crowd: ``longsim.crowds.make_crowd`` (robot-aware entry on), e.g. ``stream_s1`` (STREAM-dagger) or ``orca``.
* initial weights: random seed ``--seed`` (as the policy matrix); 60 s episodes.

  python simplenavsim/scripts/atrium_cmaes.py train --crowd stream_s1 --generations 6 --population 16
  python simplenavsim/scripts/atrium_cmaes.py test  --crowd stream_s1
  python simplenavsim/scripts/atrium_cmaes.py report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from simplenavsim.cli import cmaes_config                               # noqa: E402
from simplenavsim.core.config import _dataclass                         # noqa: E402
from simplenavsim.core.rollout import rollout                           # noqa: E402
from simplenavsim.core.scenarios import collate, scenario_set           # noqa: E402
from simplenavsim.environments.lightweight.env import LightweightEnv, RobotConfig, SimConfig  # noqa: E402
from simplenavsim.longsim import crowds as LC                           # noqa: E402
from simplenavsim.optimization.cmaes import CMAESTrainer, random_weights  # noqa: E402
from simplenavsim.optimization.evaluator import Objective              # noqa: E402
from simplenavsim.policy_matrix import common as PM                     # noqa: E402

OUT = Path(__import__("os").environ.get("ATRIUM_CMAES_OUT", ROOT / "runs/long_episodes/cmaes"))
RESULTS = ROOT / "docs/results/long_episodes_2026-12-07"


def device_of(name):
    return torch.device(name if name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))


def setup(crowd, device, max_envs):
    config = PM.base_config()
    sim = config["simulator"]
    env = LightweightEnv(LC.make_crowd(crowd, device, seed=0), _dataclass(RobotConfig, sim.get("robot")),
                         _dataclass(SimConfig, sim.get("sim")))
    controller = PM.controller_for(env, config, device)
    evaluator = PM.MatrixEvaluator(env, controller, Objective(), device=device, max_envs=max_envs)
    return config, env, controller, evaluator


def cmd_train(args):
    device = device_of(args.device)
    config, env, controller, evaluator = setup(args.crowd, device, args.max_envs)
    cfg = cmaes_config(config, seed=args.seed, num_generations=args.generations, population_size=args.population,
                       train_per_kind=args.train_per_kind, val_per_kind=args.val_per_kind, kinds=["atrium"],
                       duration=args.duration, validate_every=args.validate_every, train_refresh_every=args.refresh)
    cfg.initial = {**cfg.initial, **random_weights(controller.parameters, cfg.optimize, args.seed)}
    out = OUT / f"cmaes_atrium_{args.crowd}_s{args.seed}"
    t = time.time()
    trainer = CMAESTrainer(cfg, evaluator, out)
    print(f"setup (val scenes + model) {time.time() - t:.0f} s", flush=True)
    summary = trainer.run(resume=True)
    print(json.dumps({"best_val_objective": summary["best"]["val_objective"], "generation": summary["best"]["generation"]}))
    (out / "DONE").write_text("ok\n")


def cmd_test(args):
    """Held-out recorded atrium windows: the pilot policy vs. the default and the matrix ``cmaes_stream_s0``."""
    device = device_of(args.device)
    config, env, controller, evaluator = setup(args.crowd, device, args.max_envs)
    t = time.time()
    scenes = scenario_set("test", ["atrium"], args.test, duration=args.duration)
    print(f"test scenes {time.time() - t:.0f} s", flush=True)
    policies = {"default": controller.default_parameters(), "matrix_cmaes_stream_s0": PM.build_policy("cmaes_stream_s0", controller, [], device)[1]}
    for crowd in args.pilots.split(","):
        path = OUT / f"cmaes_atrium_{crowd}_s{args.seed}" / "best_policy.yaml"
        if path.exists():
            from simplenavsim.policies.base import load_policy_file
            policies[f"atrium_cmaes_{crowd}_s{args.seed}"] = {**controller.default_parameters(), **load_policy_file(path)[1]}
    results = evaluator.evaluate(list(policies.values()), scenes)
    rows = []
    for name, r in zip(policies, results):
        rows.append({"crowd": args.crowd, "policy": name, "objective": r.objective,
                     **{k: v for k, v in r.metrics.items() if isinstance(v, (int, float))}})
        print(rows[-1]["policy"], round(r.objective, 4), {k: round(v, 3) for k, v in r.metrics.items()
                                                          if k in ("success", "collision", "timeout")}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"test_{args.crowd}.json").write_text(json.dumps(rows, indent=1))


def cmd_report(args):
    import pandas as pd
    gens, tests = [], []
    for d in sorted(OUT.glob("cmaes_atrium_*")):
        for line in (d / "generations.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["kind"] == "train":
                gens.append({"run": d.name, "generation": r["generation"], "seconds": r["seconds"],
                             "objective_best": r["objective_best"], "objective_mean": r["objective_mean"]})
            else:
                gens.append({"run": d.name, "generation": r["generation"], "validation": r["candidate"],
                             "val_objective": r["val_objective"]})
    for f in sorted(OUT.glob("test_*.json")):
        tests += json.loads(f.read_text())
    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(gens).to_csv(tables / "atrium_cmaes_generations.csv", index=False)
    pd.DataFrame(tests).to_csv(tables / "atrium_cmaes_test.csv", index=False)
    print(pd.DataFrame(gens).to_string())
    print(pd.DataFrame(tests)[["crowd", "policy", "objective", "success", "collision", "timeout"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("test", cmd_test), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--crowd", default="stream_s1")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--max-envs", type=int, default=4096)
        p.add_argument("--duration", type=float, default=60.0)
        p.add_argument("--generations", type=int, default=6)
        p.add_argument("--population", type=int, default=16)
        p.add_argument("--train-per-kind", type=int, default=8)
        p.add_argument("--val-per-kind", type=int, default=8)
        p.add_argument("--validate-every", type=int, default=3)
        p.add_argument("--refresh", type=int, default=3)
        p.add_argument("--test", type=int, default=24)
        p.add_argument("--pilots", default="stream_s1,orca")
        p.set_defaults(fn=fn)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
