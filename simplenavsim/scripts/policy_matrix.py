#!/usr/bin/env python3
"""Policy matrix: train robot policies in one pedestrian simulator, evaluate them in every simulator.

    python simplenavsim/scripts/policy_matrix.py cmaes --sim orca --seed 0 --device cuda
    python simplenavsim/scripts/policy_matrix.py ppo   --sim orca --seed 0 --device cuda
    python simplenavsim/scripts/policy_matrix.py eval  --sim orca --policies v4 cmaes_orca_s0 --device cuda
    python simplenavsim/scripts/policy_matrix.py report

Every command resumes: CMA-ES from ``checkpoint.pkl`` (one generation lost at most), PPO from ``state.pt``
(one iteration), evaluation skips finished (simulator, policy) files. Outputs under
``checkpoints/policy_matrix/{train,eval}``; design and reward: ``docs/results/policy_matrix_2026-11-30/README.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from simplenavsim.cli import cmaes_config, setup_logging
from simplenavsim.core.config import device_from
from simplenavsim.core.metrics import principles_metrics
from simplenavsim.core.rollout import rollout
from simplenavsim.core.scenarios import collate, scenario_set
from simplenavsim.optimization.cmaes import CMAESTrainer, random_weights
from simplenavsim.optimization.evaluator import Objective
from simplenavsim.policy_matrix import common as C
from simplenavsim.policy_matrix.reward import step_rewards


def setup(sim, device, max_envs=None):
    config = C.base_config()
    env = C.make_env_for(sim, config, device)
    controller = C.controller_for(env, config, device)
    evaluator = C.MatrixEvaluator(env, controller, Objective(), device=device,
                                  max_envs=max_envs or config.get("max_envs", 4096))
    return config, env, controller, evaluator, C.pool_for(config)


# ----------------------------------------------------------------------------- CMA-ES


def cmd_cmaes(args):
    device = device_from(args.device)
    config, env, controller, evaluator, pool = setup(args.sim, device, args.max_envs)
    kinds = list(C.HARD_TRAIN_KINDS) if args.hard else None
    cfg = cmaes_config(config, seed=args.seed, num_generations=args.generations, population_size=args.population,
                       train_per_kind=args.train_per_kind, val_per_kind=args.val_per_kind, kinds=kinds)
    # Seed-study convention: CMA-ES seed s starts from random seed s's weights (train_cmaes.py --random-init s).
    cfg.initial = {**cfg.initial, **random_weights(controller.parameters, cfg.optimize, args.seed)}
    out = C.OUT / "train" / f"cmaes{'hard' if args.hard else ''}_{args.sim}_s{args.seed}"
    print(f"cmaes {args.sim} seed {args.seed} -> {out}", flush=True)
    summary = CMAESTrainer(cfg, evaluator, out, pool=pool).run(resume=True)
    print(json.dumps({"best_val_objective": summary["best"]["val_objective"], "generation": summary["best"]["generation"]}))
    (out / "DONE").write_text("ok\n")


# ----------------------------------------------------------------------------- PPO subgoals


def ppo_episode(env, policy, batch, cf):
    """Sampled rollout -> per-decision tensors ``[D, B]`` with the per-step reward of ``reward.py``."""
    policy.sample = True
    run = rollout(env, batch, policy, policy.parameter_tensor({}, batch.size, batch.robot_start.device))
    policy.sample = False
    spl = principles_metrics(run, batch, env.robot.radius, env.sim.goal_tolerance)["SPL"]
    r = step_rewards(run, cf, batch, env.robot.radius, env.sim.goal_tolerance, spl)      # [B, K]
    d, B = policy.decisions, batch.size
    dev = r.device
    k = torch.tensor([x["k"] for x in d], device=dev)
    alive = k[:, None] < run.end_step[None]                                            # [D, B]
    K = r.shape[1]
    bounds = torch.cat([k, torch.tensor([K - 1], device=dev)])
    csum = torch.cat([torch.zeros(B, 1, device=dev), r.cumsum(1)], 1)                   # csum[:, j] = sum r[:, :j]
    # decision i collects the transitions into steps k_i + 1 .. k_{i+1}
    rewards = torch.stack([csum[:, bounds[i + 1] + 1] - csum[:, bounds[i] + 1] for i in range(len(d))]) * alive
    last = (alive.long() * torch.arange(1, len(d) + 1, device=dev)[:, None]).argmax(0)
    done = torch.zeros_like(alive)
    done[last, torch.arange(B, device=dev)] = True
    stack = lambda key: torch.stack([x[key] for x in d])
    episode_return = float((r.sum(1)).mean())
    return {"x": stack("x"), "raw": stack("raw"), "logp": stack("logp"), "value": stack("value"),
            "reward": rewards, "alive": alive, "done": done}, episode_return


def cmd_ppo(args):
    sys.path.insert(0, str(Path(__file__).parent))
    from train_ppo import advantages, update

    from simplenavsim.policies.ppo import SubgoalNet, SubgoalPolicy

    device = device_from(args.device)
    torch.manual_seed(args.seed)
    config, env, controller, evaluator, pool = setup(args.sim, device, args.max_envs)
    cm = config["cmaes"]
    kinds, dt, duration = cm["kinds"], cm["dt"], cm["duration"]
    v4 = C.build_policy("v4", controller, cm["optimize"], device)[1]
    net = SubgoalNet().to(device)
    policy = SubgoalPolicy(controller, v4, net, hold=args.hold, max_offset=args.max_offset)
    evaluator = C.MatrixEvaluator(env, policy, Objective(), device=device, max_envs=evaluator.max_envs)
    optim = torch.optim.Adam(net.parameters(), lr=args.lr)
    val = scenario_set("val", kinds, args.val_per_kind or cm["val_per_kind"], dt=dt, duration=duration, pool=pool)
    out = C.OUT / "train" / f"ppo_{args.sim}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    state_file, start, best = out / "state.pt", 0, -float("inf")
    if state_file.exists():
        st = torch.load(state_file, map_location=device, weights_only=False)
        net.load_state_dict(st["net"]), optim.load_state_dict(st["optim"])
        start, best = st["iteration"], st["best"]
        torch.set_rng_state(st["rng"].cpu())
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        print(f"resumed at iteration {start}", flush=True)
    log = (out / "progress.jsonl").open("a")
    for it in range(start, args.iterations + 1):
        t0 = time.time()
        row = {"iteration": it, "std": net.log_std.exp().tolist()}
        if it % args.eval_every == 0 or it == args.iterations:
            result = evaluator.evaluate([{}], val)[0]
            row.update(val_objective=result.objective, val_success=result.metrics["success"],
                       val_collision=result.metrics["collision"], val_spl=result.metrics["SPL"])
            if result.objective > best:
                best = result.objective
                policy.save(out)
                row["saved_best"] = True
            policy.save(out, "latest")
        if it < args.iterations:
            scenes = scenario_set("train", kinds, args.per_kind, start=(args.seed * 1000 + it) * args.per_kind,
                                  dt=dt, duration=duration, pool=pool)
            batch = collate(scenes, device)
            cf = rollout(env, batch, robot_present=False)
            data, ret = ppo_episode(env, policy, batch, cf)
            adv, returns = advantages(data, args.gamma, args.lam)
            update(net, optim, data, adv, returns, args)
            row["train_return"] = ret
        row["seconds"] = time.time() - t0
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        tmp = out / "state.tmp"
        torch.save({"net": net.state_dict(), "optim": optim.state_dict(), "iteration": it + 1, "best": best,
                    "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None},
                   tmp)
        tmp.replace(state_file)
    (out / "DONE").write_text(f"best validation objective {best}\n")


# ----------------------------------------------------------------------------- evaluation


def _np(t):
    return t.detach().float().cpu().numpy()


def cmd_eval(args):
    device = device_from(args.device)
    config, env, controller, _, pool = setup(args.sim, device)
    cm = config["cmaes"]
    out = C.eval_dir(args.set) / args.sim
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in args.policies if not (out / f"{p}.pkl").exists()]
    if not todo:
        return
    kinds, per_kind, start = C.EVAL_SETS[args.set]
    if args.set == "base":
        kinds, per_kind = cm["kinds"], args.per_kind
    scenes = scenario_set("test", kinds, per_kind, start=start, dt=cm["dt"], duration=cm["duration"], pool=pool)
    batch = collate(scenes, device)
    t0 = time.time()
    cf = rollout(env, batch, robot_present=False)
    print(f"{args.sim}: counterfactual {time.time() - t0:.0f}s", flush=True)
    scene_file = out / "_scenes.pkl"
    if not scene_file.exists():       # per simulator: scenes and the robot-absent run (same for every policy)
        scene = {"names": batch.names, "kinds": [s.kind for s in scenes], "dt": batch.dt,
                 "robot_goal": _np(batch.robot_goal), "robot_start": _np(batch.robot_start),
                 "ped_mask": batch.ped_mask.cpu().numpy(), "ped_radius": _np(batch.ped_radius),
                 "ped_ref": batch.ped_ref.half().cpu().numpy(), "ped_valid": batch.ped_valid.cpu().numpy(),
                 "cf_ped_pos": cf.ped_pos.half().cpu().numpy(), "cf_ped_active": cf.ped_active.cpu().numpy()}
        tmp = scene_file.with_suffix(f".{os.getpid()}.tmp")          # concurrent evaluations of one simulator
        tmp.write_bytes(pickle.dumps(scene))
        tmp.replace(scene_file)
    for label in todo:
        t0 = time.time()
        policy, values = C.build_policy(label, controller, cm["optimize"], device)
        run = rollout(env, batch, policy, policy.parameter_tensor(values, batch.size, device))
        m = C.metrics_for(run, cf, batch, env)
        res = {"sim": args.sim, "policy": label, "spec": C.all_policies()[label], "names": batch.names,
               "kinds": [s.kind for s in scenes], "values": values,
               "metrics": {k: _np(v) for k, v in m.items() if torch.is_tensor(v)},
               "traj": {"robot_pose": _np(run.robot_pose), "robot_v": _np(run.robot_v),
                        "end_step": run.end_step.cpu().numpy(), "success": run.success.cpu().numpy(),
                        "ped_collision": run.ped_collision.cpu().numpy(),
                        "obstacle_collision": run.obstacle_collision.cpu().numpy(),
                        "ped_pos": run.ped_pos.half().cpu().numpy(), "ped_active": run.ped_active.cpu().numpy()},
               "dt": run.dt, "robot_radius": env.robot.radius, "seconds": time.time() - t0,
               "crowd_stats": {k: getattr(env.pedestrians, k) for k in ("zero_edge_calls", "calls", "fired")
                               if hasattr(env.pedestrians, k)},
               "git": os.popen(f"git -C {C.ROOT} rev-parse --short HEAD").read().strip()}
        tmp = out / f"{label}.{os.getpid()}.tmp"
        tmp.write_bytes(pickle.dumps(res))
        tmp.replace(out / f"{label}.pkl")
        s = res["metrics"]
        print(f"{args.sim} {label}: {res['seconds']:.0f}s J={s['objective'].mean():.3f} success={s['success'].mean():.3f} "
              f"collision={s['collision'].mean():.3f} disruption={np.nanmean(s['disruption_local']):.3f}", flush=True)


# ----------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("cmaes", "ppo", "eval"):
        q = sub.add_parser(name)
        q.add_argument("--sim", required=True, choices=C.EVAL_SIMS if name == "eval" else C.TRAIN_SIMS)
        q.add_argument("--device", default="cuda")
        q.add_argument("--max-envs", type=int)
        if name != "eval":
            q.add_argument("--seed", type=int, required=True)
    for flag in ("--generations", "--population", "--train-per-kind"):     # overrides for smoke tests
        sub.choices["cmaes"].add_argument(flag, type=int)
    for name in ("cmaes", "ppo"):
        sub.choices[name].add_argument("--val-per-kind", type=int)
    q = sub.choices["ppo"]
    for flag, kind, default in (("--iterations", int, 200), ("--per-kind", int, 24), ("--eval-every", int, 5),
                                ("--hold", int, 10), ("--max-offset", float, 3.0), ("--lr", float, 3e-4),
                                ("--gamma", float, 0.99), ("--lam", float, 0.95), ("--clip", float, 0.2),
                                ("--entropy", float, 0.0), ("--epochs", int, 10), ("--minibatch", int, 1024)):
        q.add_argument(flag, type=kind, default=default)
    q = sub.choices["eval"]
    q.add_argument("--policies", nargs="+", required=True)
    q.add_argument("--per-kind", type=int, default=30, help="base set only")
    q.add_argument("--set", default="base", choices=list(C.EVAL_SETS), help="scene set (policy-v2: hard, rec)")
    sub.choices["cmaes"].add_argument("--hard", action="store_true",
                                      help="policy-v2: train on the 9 base + 4 hard kinds (cmaeshard_<sim>_s<seed>)")
    rep = sub.add_parser("report")
    rep.add_argument("--out", type=Path, default=C.ROOT / "docs/results/policy_matrix_2026-11-30")
    rep.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS), help="interim status: a subset of seeds")
    args = p.parse_args()
    setup_logging()
    if args.cmd == "report":
        from simplenavsim.policy_matrix.report import report
        report(args.out, tuple(args.seeds))
        return
    {"cmaes": cmd_cmaes, "ppo": cmd_ppo, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
