"""Soft / hard ORCA filter diagnostics and STREAM-goal simulation throughput (paper runs).

``filter``: STREAM-goal (model seeds 1-3, rollout seed 0) on both window sets with the soft filter (r = 0.15 m,
gap = 0.4 m; the STREAM configuration) and, for comparison, the hard filter (calibrated ORCA radius 0.2 m, speed
governor; ``hybrid.orcaf``): share of simulated agent-steps whose executed step differs from STREAM's proposed step
by > 1 mm, and the mean / 95th percentile of |executed - proposed| over the corrected agent-steps.

``speed``: wall time of STREAM-goal (model seed 1) closed loop on one GPU, CUDA-synchronised, after warm-up:
single scenes (batch = 1) of N = 10 and 25 agents (ms per 0.4 s step), and all 549 ETH/UCY windows batched as in
the benchmark (us per agent-step), each with and without the soft filter.

    python simplenavsim/scripts/paper_diag.py filter --out results/paper_runs_2026-11-27/diagnostics
    python simplenavsim/scripts/paper_diag.py speed --out results/paper_runs_2026-11-27/diagnostics

``runtime`` (revision, results/paper_revision_2026-11-30/eval_runs/runtime): like-for-like cost per agent-step on one
node, single scenes (batch = 1) of N = 10, 20, 50 agents (the smallest ETH/UCY window with >= N agents, cut to its
first N), ``RUNTIME_STEPS`` closed-loop steps of 0.4 s after a 5-step warm-up, best of 3 repetitions, CUDA-synchronised:
(a) STREAM-goal network forward only (encode + prior + decode of one re-plan, graph prebuilt; GPU),
(a') STREAM-goal closed-loop step without filter (graph construction + forward + bookkeeping; GPU),
(b) STREAM-goal closed-loop step with the soft ORCA filter (filter on CPU), and with the TTC-gated filter (T = 1.5 s),
(c) ORCA with the oracle goal (``sim.orca``, calibrated, 4 x 0.1 s substeps; CPU) and (d) SFM (``sim.sfm``; CPU).
CPU parts are timed with torch intra-op threads = 1 and = 16.

    python simplenavsim/scripts/paper_diag.py runtime --out results/paper_revision_2026-11-30/eval_runs/runtime
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as P  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import hybrid as H  # noqa: E402
from simplenavsim.realism import sim as S  # noqa: E402

MOVED = 1e-3


def models(k, device):
    cal = P.calibration()
    sfm_p, (orca_p, orca_r) = S.calibrated(cal["sfm"], "sfm"), S.calibrated(cal["orca"], "orca")
    base = S.Stars(P.RUNS / P.VARIANT["stream_goal"].format(k=k) / "checkpoints/best.pt", device=device).with_oversample(1)
    return base, {"soft": cal["hybrid"]["orcas"], "hard": cal["hybrid"]["orcaf"]}, (sfm_p, orca_p, orca_r)


def cmd_filter(args):
    rows = []
    for set_name in ("ethucy", "steps"):
        wins = P.window_set(set_name)
        for k in P.SEEDS:
            base, specs, phys = models(k, args.device)
            for name, spec in specs.items():
                diag = P.DiagExecutor(H.executor(spec, *phys))
                P.simulate(base.with_executor(diag), wins, 0)
                d = np.concatenate(diag.disp)
                c = d[d > MOVED]
                rows.append({"set": set_name, "model_seed": k, "filter": name, "agent_steps": int(d.size),
                             "corrected_share": float((d > MOVED).mean()), "mean_correction_m": float(c.mean()) if c.size else 0.0,
                             "p95_correction_m": float(np.quantile(c, 0.95)) if c.size else 0.0,
                             "mean_over_all_steps_m": float(d.mean())})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(args.out / "filter_diagnostics.csv", index=False)


def timed(fn, reps=3):
    torch.cuda.synchronize()
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


def cmd_speed(args):
    base, specs, phys = models(1, args.device)
    wins = P.window_set("ethucy")
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "steps": D.MAX_STEPS, "rows": []}
    for n in (10, 25):
        w = min((x for x in wins if len(x.agent_ids) >= n), key=lambda x: len(x.agent_ids))
        w = __import__("dataclasses").replace(w, agent_ids=w.agent_ids[:n], obs=w.obs[:n], obs_valid=w.obs_valid[:n],
                                               goal=w.goal[:n], future=w.future[:n], future_valid=w.future_valid[:n],
                                               end_step=w.end_step[:n], goal_at_boundary=w.goal_at_boundary[:n])
        x = S.pad([w])
        for name, m in (("STREAM-goal + soft ORCA", base.with_executor(H.executor(specs["soft"], *phys))),
                        ("STREAM-goal, no filter", base)):
            m(x, 5, seed=0)   # warm-up
            sec = timed(lambda: m(x, D.MAX_STEPS, seed=0))
            out["rows"].append({"setting": f"single scene, N = {n}", "model": name, "ms_per_step": 1e3 * sec / D.MAX_STEPS})
            print(out["rows"][-1], flush=True)
    agent_steps = sum(len(w.agent_ids) * w.steps for w in wins)
    for name, m in (("STREAM-goal + soft ORCA", base.with_executor(H.executor(specs["soft"], *phys))),
                    ("STREAM-goal, no filter", base)):
        P.simulate(m, wins[:40], 0)   # warm-up
        sec = timed(lambda: P.simulate(m, wins, 0), reps=1)
        out["rows"].append({"setting": "549 ETH/UCY windows, batched (32 windows)", "model": name, "seconds": sec,
                            "us_per_agent_step": 1e6 * sec / agent_steps, "agent_steps": agent_steps})
        print(out["rows"][-1], flush=True)
    (args.out / "throughput.json").write_text(json.dumps(out, indent=1))


RUNTIME_STEPS = 50


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _best(fn, reps=3):
    best = np.inf
    for _ in range(reps):
        _sync()
        t = time.perf_counter()
        fn()
        _sync()
        best = min(best, time.perf_counter() - t)
    return best


def _cut(w, n):
    import dataclasses
    return dataclasses.replace(w, agent_ids=w.agent_ids[:n], obs=w.obs[:n], obs_valid=w.obs_valid[:n], goal=w.goal[:n],
                               future=w.future[:n], future_valid=w.future_valid[:n], end_step=w.end_step[:n],
                               goal_at_boundary=w.goal_at_boundary[:n])


def _forward_only(model, x, reps):
    """Seconds per re-plan of the network alone (graph prebuilt once from the observation)."""
    from baselines.stars_ma_batch import graph_batch_from_padded
    dev = torch.device(model.device)
    xy = torch.as_tensor(x["obs"], dtype=torch.float32, device=dev)
    valid = torch.as_tensor(x["obs_valid"], device=dev) & torch.as_tensor(x["agents"], device=dev)[..., None]
    goal = torch.as_tensor(x["goal"], dtype=torch.float32, device=dev)
    mask = valid[..., -1] & (valid.sum(-1) >= 2)
    goals = torch.cat([goal, torch.ones_like(goal[..., :1])], -1) if model.model.decoder_recipe.get("goal") else None
    g = graph_batch_from_padded(xy, valid, mask, dt=D.DT, knn=model.knn, radius=model.radius,
                                prediction_steps=model.model.prediction_steps, goal=goals)
    e = torch.randn((int(g.node_mask.sum()), model.model.latent_dim), device=dev)

    @torch.no_grad()
    def once():
        enc = model.model.encode(g)
        mu, logvar = model.model.decoder.prior_params(enc["context"])
        return model.model.decode(g, enc, (mu + torch.exp(0.5 * logvar) * e)[None])

    for _ in range(5):
        once()
    return _best(lambda: [once() for _ in range(RUNTIME_STEPS)], reps) / RUNTIME_STEPS


def cmd_runtime(args):
    import platform
    import subprocess
    base, specs, phys = models(1, args.device)
    sfm_p, orca_p, orca_r = phys
    ttc = {**specs["soft"], "ttc": 1.5}
    free = S.Stars(P.RUNS / P.VARIANT["stream_nogoal"].format(k=1) / "checkpoints/best.pt", device=args.device).with_oversample(1)
    wins = P.window_set("ethucy")
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    out = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "nvidia_smi": subprocess.run("nvidia-smi -L || true", shell=True, capture_output=True, text=True).stdout.strip(),
           "cpu": next((l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith("Model name")), platform.processor()),
           "cpus": next((l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith("CPU(s)")), ""),
           "torch": torch.__version__, "steps": RUNTIME_STEPS, "rows": []}
    for n in (10, 20, 50):
        w = _cut(min((v for v in wins if len(v.agent_ids) >= n), key=lambda v: len(v.agent_ids)), n)
        x = S.pad([w])
        row = lambda **k: out["rows"].append({"N": n, "window": w.scene_id, **k}) or print(out["rows"][-1], flush=True)
        torch.set_num_threads(16)
        sec = _forward_only(base, x, 3)
        row(part="(a) STREAM network forward only", device="gpu", threads=16, us_per_agent_step=1e6 * sec / n,
            ms_per_step=1e3 * sec)
        sec = _forward_only(free, x, 3)
        row(part="(a) STREAM goal-free network forward only", device="gpu", threads=16, us_per_agent_step=1e6 * sec / n,
            ms_per_step=1e3 * sec)
        for threads in (1, 16):
            torch.set_num_threads(threads)
            runs = [("(a') STREAM closed-loop step, no filter", "gpu", base),
                    ("(a') STREAM goal-free closed-loop step, no filter", "gpu", free),
                    ("(b) STREAM closed-loop step + soft ORCA filter", "gpu + cpu filter",
                     base.with_executor(H.executor(specs["soft"], *phys))),
                    ("(b') STREAM closed-loop step + TTC-gated soft ORCA (T = 1.5 s)", "gpu + cpu filter",
                     base.with_executor(H.executor(ttc, *phys))),
                    ("(c) ORCA (calibrated, oracle goal)", "cpu", lambda x, k, **_: S.orca(x, k, params=orca_p, radius=orca_r)),
                    ("(d) SFM (calibrated, oracle goal)", "cpu", lambda x, k, **_: S.sfm(x, k, params=sfm_p))]
            for name, devname, m in runs:
                m(x, 5, seed=0)   # warm-up
                sec = _best(lambda: m(x, RUNTIME_STEPS, seed=0)) / RUNTIME_STEPS
                row(part=name, device=devname, threads=threads, us_per_agent_step=1e6 * sec / n, ms_per_step=1e3 * sec)
    torch.set_num_threads(16)
    (args.out / "runtime.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(out["rows"]).to_csv(args.out / "runtime.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["filter", "speed", "runtime"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"filter": cmd_filter, "speed": cmd_speed, "runtime": cmd_runtime}[args.stage](args)


if __name__ == "__main__":
    main()
