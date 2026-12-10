"""Paper closed-loop runs (results/paper_runs_2026-11-27): STREAM (goal-conditioned and goal-free) vs baselines.

Closed-loop crowd simulation of every window's cohort for up to 20 s (50 steps at 0.4 s), on two window sets:

* ``ethucy``: the 549 ETH/UCY realism windows (``simplenavsim.realism.data.benchmark_windows``, stride 10) - zero-shot
  for STREAM (no ETH/UCY data in training);
* ``steps``: windows built by the same rule (stride 10, cohort = tracks present at the last observed step,
  goal = the track's last recorded position) from the 20 recordings of the STEPS **test** split
  (``datasets/steps/split_manifests/grouped-seed42.csv``; unseen recordings), subsampled to ``STEPS_WINDOWS`` with a
  fixed seed.

Rows (``METHODS``): ground truth, CV, SFM / ORCA with the oracle goal (calibrated on the ETH/UCY calibration
recordings, ``results/stars_final_2026-11-24/calibration/calibration.json``) and with the CV goal, SocialVAE rolled out
(predict 12, execute 4, the forecast-benchmark ``@4`` scheme), and STREAM = STARS (SSL encoder fine-tuned, 4 datasets,
CVAE KL 0.0799) + zero-shot RFT, executed through the soft ORCA filter (radius 0.15 m, gap 0.4 m), re-forecast every
0.4 s; ``stream_goal`` reads each agent's goal (the same goal SFM / ORCA get), ``stream_nogoal`` does not.

    python simplenavsim/scripts/paper_bench.py sim --set ethucy --methods cv,sfm --out results/paper_runs_2026-11-27/ethucy
    python simplenavsim/scripts/paper_bench.py metrics --set ethucy --out results/paper_runs_2026-11-27/ethucy
    python simplenavsim/scripts/paper_bench.py tables --out results/paper_runs_2026-11-27
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from simplenavsim.realism import data as D
from simplenavsim.realism import hybrid as H
from simplenavsim.realism import metrics as M
from simplenavsim.realism import sim as S

D.MAX_STEPS = 50
D.HORIZONS = {2.0: 5, 4.0: 10, 4.8: 12, 8.0: 20, 12.0: 30, 16.0: 40, 20.0: 50}
REPORT_H = (4.8, 8.0, 12.0, 16.0, 20.0)
REPO = Path(__file__).resolve().parents[2]
CAL = REPO / "results/stars_final_2026-11-24/calibration/calibration.json"
RUNS = REPO / "experiments/stars_ma/runs"
STEPS_WINDOWS = 600
BLOCK, REPS = 50, 2000
DENSITY = {"sparse (2-5)": (2, 5), "medium (6-15)": (6, 15), "dense (16+)": (16, 10 ** 6)}
FREEZE_SPEED, FREEZE_STEPS, FREEZE_GOAL_DIST, MOVING_SPEED = 0.05, 5, 1.0, 0.2
SEEDS = (1, 2, 3)
VARIANT = {"stream_goal": "ep_rft_tsg_s{k}", "stream_nogoal": "ep_rft_ts_s{k}",
           "stream_goal_nofilter": "ep_rft_tsg_s{k}", "stream_goal_norft": "ep_tsg_pre4_s{k}"}
# Revision (results/paper_revision_2026-11-30/eval_runs): STREAM-goal checkpoints with a changed filter / latent noise.
# ttc: TTC-gated soft ORCA trigger (hybrid.ttc_hit); rho: AR(1) latent correlation (0 = i.i.d. per re-plan);
# orca = "published": the filter uses sim.ORCA_PUBLISHED (neighbour dist 10 m, 10 neighbours, horizon 5 s) instead of
# the ETH/UCY-calibrated ORCA (neighbour dist 5 m), with ``radius`` (default: the soft filter's 0.15 m).
# filter = False: no soft ORCA filter (raw STREAM step, as stream_goal_nofilter); base = the paired reference row.
REVISION = {"stream_nogoal_nofilter": {"filter": False, "base": "stream_nogoal", "ckpt": "ep_rft_ts_s{k}"},
            "stream_goal_nofilter_iid": {"filter": False, "rho": 0.0, "base": "stream_goal_nofilter"},
            "stream_nogoal_nofilter_iid": {"filter": False, "rho": 0.0, "base": "stream_nogoal_nofilter", "ckpt": "ep_rft_ts_s{k}"},
            # an identical re-run of stream_goal (same code / seeds, other GPU session): run-to-run noise floor
            "stream_goal_rerun": {},
            "stream_goal_ttc10": {"ttc": 1.0}, "stream_goal_ttc15": {"ttc": 1.5}, "stream_goal_iid": {"rho": 0.0},
            "stream_goal_orcapub": {"orca": "published"}, "stream_goal_orcagen": {"orca": "published", "radius": 0.3}}
# Goal-conditioned evidence (results/goal_conditioned_2026-12-03): one-change variants of STREAM † without the filter
# (pretraining / RFT runs gc_*), LOSO models with one checkpoint per ETH/UCY fold ("{fold}": the window's held-out
# scene; ETH/UCY only) and RFT variants for the speed study. All without the soft ORCA filter, paired with
# stream_goal_nofilter.
LOSO = "loso:"   # per-fold checkpoints under experiments/forecast_bench/loso (RUNS may be a symlink: no "..")
GC = {"stream_goal_nossl": "gc_rft_nossl_s{k}", "stream_goal_nonf": "gc_rft_nonf_s{k}", "stream_goal_det": "gc_rft_det_s{k}",
      "stream_goal_frozen": "gc_rft_frozen_s{k}", "stream_goal_norft_nofilter": "ep_tsg_pre4_s{k}",
      "stream_goal_prog": "gc_rft_prog_s{k}", "stream_goal_gbh": "gc_rft_gbh_s{k}",
      "stream_goal_nofilter_repro": "ep_rft_tsg_s{k}",   # identical re-run of stream_goal_nofilter (code check)
      "stream_goal_ethucyonly": LOSO + "ep_scratch_rft_tsg_s{k}/{fold}", "stream_goal_loso": LOSO + "ep_loso_rft_tsg_s{k}/{fold}"}
REVISION.update({v: {"filter": False, "base": "stream_goal_nofilter", "ckpt": c} for v, c in GC.items()})
# Walkability study (results/walkability_2026-12-04): STREAM † + walkability rays (short RFT fine-tune of
# ep_rft_tsg_s{k}, zero-initialised map inputs) and the identical fine-tune without maps (control); no filter.
WALK = {"stream_goal_map": "wm_ft_map_s{k}", "stream_goal_ftctl": "wm_ft_nomap_s{k}"}
WALK_BANK = REPO / "experiments/walkability/eval_bank.pt"
REVISION.update({v: {"filter": False, "base": "stream_goal_nofilter", "ckpt": c} for v, c in WALK.items()})
VARIANT.update({k: v.get("ckpt", "ep_rft_tsg_s{k}") for k, v in REVISION.items()})
# SocialVAE + closed-loop rollout fine-tuning (results/socialvae_rft_2026-12-04, forecast_bench.finetune_socialvae_rft):
# per-fold (ETH/UCY) / STEPS checkpoints under experiments/socialvae_rft/<run>/<fold|steps>; x4 = predict 12, execute 4
# (as the socialvae row), x1 = execute 1 per re-plan (STREAM's schedule). socialvae_rft0: the same code with 0 epochs
# (the init checkpoints; must reproduce the socialvae row).
# Model fixes (results/model_fixes_2026-12-07, scorecard.py): "stream_ck_<run stem>_s<k>" = checkpoint
# RUNS/<run stem>_s<k>/checkpoints/best.pt, closed loop without the soft ORCA filter (as stream_goal_nofilter).
CK = "stream_ck_"
CKSP = "stream_cksp_"   # the same with the test-time preferred-speed adapter (round 4 B1)
SVRFT_DIR = REPO / "experiments/socialvae_rft"
SVRFT = {"socialvae_rft": "x4_s{k}", "socialvae_rft_x1": "x1_s{k}", "socialvae_rft0": "x4_e0"}
LABEL = {"ground_truth": "Real (replay)", "cv": "Constant velocity", "sfm": "SFM †", "orca": "ORCA †",
         "sfm_cvgoal": "SFM, CV goal", "orca_cvgoal": "ORCA, CV goal", "socialvae": "SocialVAE rolled out (@4)",
         "socialvae_orcas": "SocialVAE rolled out (@4) + soft ORCA",
         "stream_goal": "STREAM-goal †", "stream_nogoal": "STREAM goal-free",
         "stream_goal_nofilter": "STREAM-goal † without soft ORCA", "stream_goal_norft": "STREAM-goal † without RFT",
         "stream_nogoal_nofilter": "STREAM goal-free without soft ORCA",
         "stream_goal_nofilter_iid": "STREAM-goal † without soft ORCA, i.i.d. latent (rho = 0)",
         "stream_nogoal_nofilter_iid": "STREAM goal-free without soft ORCA, i.i.d. latent (rho = 0)",
         "stream_goal_rerun": "STREAM-goal † (identical re-run)",
         "stream_goal_ttc10": "STREAM-goal †, TTC-gated soft ORCA (T = 1.0 s)",
         "stream_goal_ttc15": "STREAM-goal †, TTC-gated soft ORCA (T = 1.5 s)",
         "stream_goal_iid": "STREAM-goal †, i.i.d. latent (rho = 0)",
         "stream_goal_orcapub": "STREAM-goal †, soft ORCA with published ORCA parameters (r = 0.15 m)",
         "stream_goal_orcagen": "STREAM-goal †, soft ORCA with published ORCA parameters (r = 0.3 m)",
         "goal_straight": "Straight to goal † (observed speed)",
         "stream_goal_nossl": "STREAM † without SSL init (end-to-end encoder)",
         "stream_goal_nonf": "STREAM † without node motion features (edge-only SSL encoder)",
         "stream_goal_det": "STREAM † with a deterministic decoder (no CVAE)",
         "stream_goal_frozen": "STREAM † with the SSL encoder frozen",
         "stream_goal_norft_nofilter": "STREAM † without RFT (no filter)",
         "stream_goal_nofilter_repro": "STREAM † without soft ORCA (identical re-run)",
         "stream_goal_prog": "STREAM †, RFT progress weight 3",
         "stream_goal_gbh": "STREAM †, RFT without within-horizon goals",
         "stream_goal_ethucyonly": "STREAM †, ETH/UCY only (LOSO from scratch + per-fold RFT)",
         "stream_goal_loso": "STREAM †, LOSO fine-tuned (B'†) + per-fold RFT",
         "stream_goal_map": "STREAM † + walkability map (short RFT fine-tune)",
         "stream_goal_ftctl": "STREAM †, same short RFT fine-tune without map (control)",
         "socialvae_rft": "SocialVAE + closed-loop RFT (@4)", "socialvae_rft_x1": "SocialVAE + closed-loop RFT (@1)",
         "socialvae_rft0": "SocialVAE through the RFT code, 0 epochs (@4)"}


# ----------------------------------------------------------------------------- windows


def steps_test_recordings() -> list[str]:
    m = pd.read_csv(D.ROOT / "steps/split_manifests/grouped-seed42.csv")
    return sorted(m[(m.dataset == "steps") & (m.split == "test")].recording)


def load_steps_recording(name: str) -> D.Recording:
    frame = pd.read_parquet(D.ROOT / "steps/converted" / f"{name}.traj.parquet").sort_values(["track_id", "step"])
    tracks = {int(i): (g["step"].to_numpy(np.int64), g[["x", "y"]].to_numpy(np.float64)) for i, g in frame.groupby("track_id")}
    return D.Recording(name, tracks, int(frame["step"].max()))


def window_set(name: str, max_windows: int | None = None) -> list[D.Window]:
    if name == "ethucy":
        wins = D.benchmark_windows(stride=10)
    elif name == "steps":
        wins = [w for r in steps_test_recordings() for w in D.windows(load_steps_recording(r), "steps", stride=10)]
        for w in wins:
            w.meta["pooled_split"] = "steps_test"
        if len(wins) > STEPS_WINDOWS:
            keep = np.sort(np.random.default_rng(0).choice(len(wins), STEPS_WINDOWS, replace=False))
            wins = [wins[i] for i in keep]
    elif name == "calibration":
        wins = D.benchmark_windows(recordings={"calibration": D.CALIBRATION}, stride=10)
    else:
        raise KeyError(name)
    if max_windows:
        wins = wins[:max_windows]
    return wins


# ----------------------------------------------------------------------------- simulators


def calibration() -> dict:
    return json.loads(CAL.read_text())


def make_sim(method: str, set_name: str, device: str):
    """``f(x, steps, seed, dataset=...)`` for a method name (``stream_*_s<k>`` = model seed k)."""
    cal = calibration()
    sfm_p, (orca_p, orca_r) = S.calibrated(cal["sfm"], "sfm"), S.calibrated(cal["orca"], "orca")
    simple = {"cv": S.cv, "sfm": lambda x, n, **k: S.sfm(x, n, params=sfm_p),
              "orca": lambda x, n, **k: S.orca(x, n, params=orca_p, radius=orca_r),
              "goal_straight": S.goal_straight,
              "sfm_cvgoal": lambda x, n, **k: S.sfm(H.cv_goal(x), n, params=sfm_p),
              "orca_cvgoal": lambda x, n, **k: S.orca(H.cv_goal(x), n, params=orca_p, radius=orca_r)}
    if method in simple:
        return simple[method]
    rft = re.fullmatch(r"(socialvae_rft(?:_x1)?)_s(\d)", method)
    if method in ("socialvae", "socialvae_orcas") or rft or method == "socialvae_rft0":
        from forecast_bench.closed_loop import receding
        from forecast_bench.predict_socialvae import make_predictor
        wrap = receding if method != "socialvae_orcas" else \
            (lambda f, st: receding_exec(f, st, H.executor(cal["hybrid"]["orcas"], sfm_p, orca_p, orca_r)))
        stride, variant = 4, (lambda fold: "steps" if fold == "steps" else f"official:{fold}")
        if rft or method == "socialvae_rft0":   # closed-loop RFT checkpoints (results/socialvae_rft_2026-12-04)
            run = SVRFT[rft.group(1)].format(k=rft.group(2)) if rft else SVRFT["socialvae_rft0"]
            stride = 1 if run.startswith("x1") else 4
            variant = lambda fold: f"ckpt:{SVRFT_DIR / run / fold / 'best.pt'}"
        if set_name == "steps":   # SocialVAE trained on STEPS (in-domain, as STREAM)
            fn = wrap(make_predictor(variant("steps"), device), stride)
            return lambda x, n, seed=0, dataset="", **k: fn(x, n, seed=seed)
        fns = {}   # ETH/UCY: the official checkpoint of the window's leave-one-scene-out fold

        def per_fold(x, n, seed=0, dataset="", **k):
            if dataset not in fns:
                fns[dataset] = wrap(make_predictor(variant(dataset), device), stride)
            return fns[dataset](x, n, seed=seed)
        return per_fold
    m = re.fullmatch(r"(stream_[a-z0-9_]+)_s(\d)", method)
    if m and "{fold}" in VARIANT.get(m.group(1), ""):   # one checkpoint per ETH/UCY fold (no filter)
        assert set_name == "ethucy" and not REVISION[m.group(1)].get("filter", True), method
        spec, fns = VARIANT[m.group(1)].format(k=m.group(2), fold="{fold}"), {}

        def per_fold_stream(x, n, seed=0, dataset="", **k):
            if dataset not in fns:
                ckpt = REPO / "experiments/forecast_bench/loso" / spec.removeprefix(LOSO).format(fold=dataset) / "best.pt"
                fns[dataset] = S.Stars(ckpt, device=device).with_oversample(1)
            return fns[dataset](x, n, seed=seed)
        return per_fold_stream
    sp = re.match(r"stream_ck(fx)?(sp(\d*)([msc]*))?_", m.group(1)) if m else None
    if sp and (sp.group(1) or sp.group(2)):
        # fx: decoder social layer also for edge-less batches (round 7); sp<N>: test-time preferred-speed adapter
        # (realism.speed_adapter), firing after N consecutive slow steps
        model = S.Stars(RUNS / f"{m.group(1)[sp.end():]}_s{m.group(2)}" / "checkpoints/best.pt", device=device).with_oversample(1)
        if sp.group(1):
            model.model.decoder.always_social = True
        if sp.group(2):
            from simplenavsim.realism.speed_adapter import PreferredSpeedExecutor
            v = sp.group(4)   # round 8 variants: m median target, s target x0.9, c no rescaling near others
            model = model.with_executor(PreferredSpeedExecutor(int(sp.group(3) or 0), stat="median" if "m" in v else "mean",
                                                               scale=0.9 if "s" in v else 1.0, near_cap="c" in v))
        return model
    if m and m.group(1).startswith(CK):   # any checkpoint, no filter (scorecard.py): stream_ck_<run>_s<k>
        return S.Stars(RUNS / f"{m.group(1).removeprefix(CK)}_s{m.group(2)}" / "checkpoints/best.pt", device=device).with_oversample(1)
    if m and m.group(1) in VARIANT:
        path = RUNS / VARIANT[m.group(1)].format(k=m.group(2)) / "checkpoints/best.pt"
        model = S.Stars(path, device=device).with_oversample(1)
        rev = REVISION.get(m.group(1), {})
        if m.group(1) != "stream_goal_nofilter" and rev.get("filter", True):
            spec = {**cal["hybrid"]["orcas"], **({"ttc": rev["ttc"]} if "ttc" in rev else {}),
                    **({"radius": rev["radius"]} if "radius" in rev else {})}
            model = model.with_executor(H.executor(spec, sfm_p, S.ORCA_PUBLISHED if rev.get("orca") == "published" else orca_p, orca_r))
        if "rho" in rev:
            model.intent_correlation = float(rev["rho"])
        if model.model.decoder_recipe.get("map"):   # walkability rays: leakage-safe evaluation maps (walkability.py)
            payload = torch.load(WALK_BANK, map_location="cpu", weights_only=False)
            from baselines.walkmap import MapBank
            model.model.map_bank = MapBank.from_state(payload["bank"], device)
            index = payload["index"]
            model.map_of = (lambda w: index["steps"]) if set_name == "steps" else (lambda w: index[w.scene_id])
        return model
    raise KeyError(method)


def stochastic(method: str) -> bool:
    return method.startswith("stream_") or method.startswith("socialvae")


def receding_exec(predict, stride: int, executor):
    """SocialVAE rolled out as ``forecast_bench.closed_loop.receding`` (predict 12 steps, follow them for ``stride``
    steps, re-predict), with every executed 0.4 s step passed through ``executor`` (the soft ORCA filter): the
    proposed step is the forecast's next displacement from the agent's current (executed) position."""
    def run(x, steps, seed: int = 0, **_):
        B, N = x["agents"].shape
        out = np.zeros((B, N, steps, 2))
        rng = np.random.default_rng(seed)
        for b in range(B):
            a = x["agents"][b]
            xb = {"obs": x["obs"][b:b + 1, a], "obs_valid": x["obs_valid"][b:b + 1, a], "agents": np.ones((1, int(a.sum())), bool),
                  "goal": x["goal"][b:b + 1, a]}
            obs, valid = xb["obs"][0].copy(), xb["obs_valid"][0].copy()
            state = executor.start(xb)
            done, k = [], 0
            while k < steps:
                pred = np.nan_to_num(predict(obs, valid, k=1, seed=int(rng.integers(1 << 31)))[:, 0], nan=0.0)   # [n, 12, 2]
                prev = obs[:, -1]
                for j in range(min(stride, steps - k)):
                    cur = obs[:, -1]
                    anchor = prev if j == 0 else pred[:, j - 1]
                    plan = cur[:, None] + (pred[:, j:] - anchor[:, None])      # re-anchored at the executed position
                    nxt, state = executor.step(state, torch.as_tensor(cur[None]), torch.as_tensor(plan[None]),
                                               torch.ones((1, len(cur)), dtype=torch.bool))
                    nxt = nxt[0].numpy()
                    done.append(nxt)
                    obs = np.concatenate([obs, nxt[:, None]], 1)[:, -D.OBS:]
                    valid = np.concatenate([valid, np.ones((len(cur), 1), bool)], 1)[:, -D.OBS:]
                    k += 1
            out[b, a] = np.stack(done, 1)[:, :steps]
        return out
    return run


class DiagExecutor:
    """Wraps an executor and records, per agent-step, whether the executed step differs from the proposed one
    (``plan[:, :, 0]``) and by how much (soft / hard ORCA filter diagnostics)."""

    def __init__(self, inner):
        self.inner, self.disp, self.n = inner, [], 0

    def start(self, x):
        self._agents = torch.as_tensor(np.asarray(x["agents"], bool))
        return self.inner.start(x)

    def step(self, state, cur, plan, node_mask):
        nxt, state = self.inner.step(state, cur, plan, node_mask)
        d = torch.linalg.norm(nxt.double().cpu() - plan[:, :, 0].double().cpu(), dim=-1)[self._agents]
        self.n += int(d.numel())
        self.disp.append(d.numpy())
        return nxt, state


class WindowDiagExecutor(DiagExecutor):
    """``DiagExecutor`` that keeps, per executed step, the [B, N] mask of agents whose executed step differs from the
    proposed one by > ``MOVED`` m (so counts can be restricted to each window's own steps / agents)."""
    MOVED = 1e-3

    def start(self, x):
        self.moved = []
        return super().start(x)

    def step(self, state, cur, plan, node_mask):
        nxt, state = self.inner.step(state, cur, plan, node_mask)
        d = torch.linalg.norm(nxt.double().cpu() - plan[:, :, 0].double().cpu(), dim=-1)
        self.moved.append(((d > self.MOVED) & self._agents).numpy())
        return nxt, state


def simulate(fn, wins, seed: int, diag: dict | None = None) -> dict:
    """``diag`` (dict, STREAM with an executor only): filled with {scene_id: [N, steps] executed step modified}."""
    out = {}
    if diag is not None:
        fn = fn.with_executor(WindowDiagExecutor(fn.executor))
    order = sorted(wins, key=lambda w: (w.dataset, w.recording, len(w.agent_ids)))
    groups, cur = [], []
    for w in order:   # never mix datasets in a batch (per-fold checkpoints)
        if cur and (len(cur) == 32 or cur[0].dataset != w.dataset):
            groups.append(cur)
            cur = []
        cur.append(w)
    groups += [cur] if cur else []
    for g in groups:
        x = S.pad(g)
        if getattr(fn, "map_of", None) is not None:
            x["map_id"] = np.array([fn.map_of(w) for w in g])
        traj = fn(x, D.MAX_STEPS, seed=seed, dataset=g[0].dataset)
        moved = np.stack(fn.executor.moved, 2) if diag is not None else None          # [B, N, steps]
        for b, w in enumerate(g):
            out[w.scene_id] = np.asarray(traj[b, :len(w.agent_ids), :w.steps], np.float32)
            if diag is not None:
                diag[w.scene_id] = moved[b, :len(w.agent_ids), :w.steps]
    return out


def cmd_sim(args) -> None:
    wins = window_set(args.set, args.max_windows)
    tdir = args.out / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    for method in args.methods.split(","):
        seeds = range(args.seeds) if stochastic(method) else [0]
        fn = None
        for seed in seeds:
            path = tdir / f"{method}_r{seed}.npz"
            if path.exists():
                continue
            if method == "ground_truth":
                trajs = {w.scene_id: w.future.astype(np.float32) for w in wins}
            else:
                fn = fn or make_sim(method, args.set, args.device)
                start = time.perf_counter()
                diag = {} if args.diag and getattr(fn, "executor", None) is not None else None
                trajs = simulate(fn, wins, seed, diag)
                print(f"{method} r{seed}: {time.perf_counter() - start:.0f} s", flush=True)
                if diag is not None:
                    ddir = args.out / "filter_diag"
                    ddir.mkdir(exist_ok=True)
                    np.savez_compressed(ddir / f"{method}_r{seed}.npz", **diag)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **trajs)
            tmp.rename(path)


# ----------------------------------------------------------------------------- metrics


def extra_metrics(traj, w) -> dict:
    """Goal reaching and freezing over the whole simulated window (all cohort agents with a full history)."""
    full = w.obs_valid.all(1)
    start = w.obs[:, -1]
    path = np.concatenate([start[:, None], traj], 1)
    speed = np.linalg.norm(np.diff(path, axis=1), axis=-1) / D.DT                  # [N, T]
    gpath = np.concatenate([start[:, None], w.future], 1)
    gspeed = np.linalg.norm(np.diff(gpath, axis=1), axis=-1) / D.DT                # NaN where missing
    dgoal = np.nan_to_num(np.linalg.norm(traj - w.goal[:, None], axis=-1), nan=np.inf)   # [N, T] (replay: NaN after the track end)
    # goal reaching: agents whose real track ends (reaches its goal) inside the simulated window, not at the
    # recording boundary
    # (tracks ending exactly at t0 have no future step and are excluded: their goal is the current position)
    reach_ok = full & (w.end_step > w.t0) & (w.end_step <= w.t0 + w.steps) & ~w.goal_at_boundary
    reached = reach_ok & (dgoal.min(1) < M.REACHED)
    # freezing: >= FREEZE_STEPS consecutive steps with simulated speed < FREEZE_SPEED while > 1 m from the goal and
    # the real pedestrian moving (> MOVING_SPEED, recorded) at those steps
    cond = (speed < FREEZE_SPEED) & (dgoal > FREEZE_GOAL_DIST) & (np.nan_to_num(gspeed, nan=0.0) > MOVING_SPEED)
    run = np.zeros(cond.shape[0], int)
    best = np.zeros(cond.shape[0], int)
    for t in range(cond.shape[1]):
        run = np.where(cond[:, t], run + 1, 0)
        best = np.maximum(best, run)
    freeze_ok = full & (w.future_valid.sum(1) >= FREEZE_STEPS)
    frozen = freeze_ok & (best >= FREEZE_STEPS)
    return {"goal_agents": int(reach_ok.sum()), "goal_reached_n": int(reached.sum()),
            "freeze_agents": int(freeze_ok.sum()), "frozen_n": int(frozen.sum())}


def density(n: int) -> str:
    for name, (lo, hi) in DENSITY.items():
        if lo <= n <= hi:
            return name
    return "single"


def score_file(trajs, wins, method, seed, kin):
    rows = []
    for w in wins:
        t = trajs[w.scene_id]
        base = {"method": method, "seed": seed, "scene_id": w.scene_id, "dataset": w.dataset, "recording": w.recording,
                "block": f"{w.recording}:{w.start // BLOCK}", "cohort": len(w.agent_ids), "density": density(len(w.agent_ids))}
        rows.append({**base, "horizon_s": -1.0, **extra_metrics(t, w)})
        for label, h in D.HORIZONS.items():
            if label not in REPORT_H or not w.scored(h).any():
                continue
            row, _, k = M.window_metrics(t, w, h)
            row.pop("min_separation")
            rows.append({**base, "horizon_s": label, **{c: row[c] for c in ("agents", "ade_sum", "fde_sum",
                                                                              "contact20_agents", "contact40_agents")}})
            if label in (8.0, 20.0):
                for q, v in k.items():
                    kin.setdefault((method, seed, label, q), []).append(v)
    return rows


def diversity(files: list, wins, step: int) -> float:
    d = []
    for w in wins:
        if w.steps < step:
            continue
        x = np.stack([f[w.scene_id][:, step - 1] for f in files])
        d.append(np.mean([np.linalg.norm(x[a] - x[b], axis=-1) for a, b in itertools.combinations(range(len(files)), 2)], 0))
    return float(np.mean(np.concatenate(d))) if d else float("nan")


def cmd_metrics(args) -> None:
    wins = window_set(args.set, args.max_windows)
    tdir, mdir = args.out / "trajectories", args.out / "metrics"
    mdir.mkdir(exist_ok=True)
    files = sorted(tdir.glob("*_r*.npz"))
    rows, kin, div = [], {}, []
    by_model = {}
    for p in files:
        name, seed = re.fullmatch(r"(.+)_r(\d+)", p.stem).groups()
        by_model.setdefault(name, []).append(p)
    old = None
    if args.reuse:   # metrics dir of the same window set: methods scored there are copied, not re-scored
        old = pd.read_csv(args.reuse / "per_window.csv.gz")
        keep = set(old.method) & set(by_model)
        rows = old[old.method.isin(keep)].to_dict("records")
        with np.load(args.reuse / "kinematics.npz") as f:
            kin = {tuple(k.split("|")[:2]) + (float(k.split("|")[2]), k.split("|")[3]): [f[k]] for k in f.files
                   if k.split("|")[0] in keep}
        kin = {(m, int(sd), h, q): v for (m, sd, h, q), v in kin.items()}
        div = pd.read_csv(args.reuse / "diversity.csv").query("model in @keep").to_dict("records")
        by_model = {k: v for k, v in by_model.items() if k not in keep}
    for name, paths in sorted(by_model.items()):
        for p in paths:
            with np.load(p) as f:
                trajs = {k: f[k] for k in f.files}
            rows += score_file(trajs, wins, name, int(re.fullmatch(r".+_r(\d+)", p.stem).group(1)), kin)
        if len(paths) > 1:
            loaded = [np.load(p) for p in paths]
            div.append({"model": name, "rollouts": len(paths), **{f"div_{lab:g}s": diversity(loaded, wins, h)
                                                                  for lab, h in D.HORIZONS.items() if lab in (4.8, 8.0, 12.0, 20.0)}})
        print(name, len(paths), flush=True)
    pd.DataFrame(rows).to_csv(mdir / "per_window.csv.gz", index=False)
    pd.DataFrame(div).to_csv(mdir / "diversity.csv", index=False)
    np.savez_compressed(mdir / "kinematics.npz", **{f"{m}|{s}|{h:g}|{q}": np.concatenate(v) for (m, s, h, q), v in kin.items()})
    counts = [{"set": args.set, "windows": len(wins), "agents_cohort": int(sum(len(w.agent_ids) for w in wins)),
               **{f"scored_{lab:g}s": int(sum(w.scored(h).sum() for w in wins)) for lab, h in D.HORIZONS.items() if lab in REPORT_H},
               **{f"windows_{k}": sum(density(len(w.agent_ids)) == k for w in wins) for k in DENSITY}}]
    pd.DataFrame(counts).to_csv(mdir / "counts.csv", index=False)


# ----------------------------------------------------------------------------- statistics


def model_of(method: str) -> tuple[str, int | None]:
    m = re.fullmatch(r"(stream_[a-z0-9_]+|socialvae_rft(?:_x1)?)_s(\d)", method)
    return (m.group(1), int(m.group(2))) if m else (method, None)


RATIO = {"ade": ("ade_sum", "agents"), "fde": ("fde_sum", "agents"), "contact20": ("contact20_agents", "agents"),
         "contact40": ("contact40_agents", "agents"), "goal_reached": ("goal_reached_n", "goal_agents"),
         "frozen": ("frozen_n", "freeze_agents")}


class Boot:
    """Stratified block bootstrap (blocks of 50 steps of one recording, resampled within each dataset)."""

    def __init__(self, frame: pd.DataFrame, seed: int = 0):
        self.blocks = frame[["dataset", "block"]].drop_duplicates().sort_values(["dataset", "block"])
        rng = np.random.default_rng(seed)
        self.draws = {d: rng.integers(0, n, (REPS, n)) for d, n in self.blocks.groupby("dataset").size().items()}

    def sums(self, frame: pd.DataFrame, cols) -> tuple[np.ndarray, np.ndarray]:
        """Point sums [C] and bootstrap sums [REPS, C] of ``cols`` over blocks."""
        point, boot = np.zeros(len(cols)), np.zeros((REPS, len(cols)))
        for d, idx in self.draws.items():
            names = self.blocks[self.blocks.dataset == d].block.tolist()
            arr = frame[frame.dataset == d].groupby("block")[list(cols)].sum().reindex(names, fill_value=0).to_numpy()
            point += arr.sum(0)
            boot += arr[idx].sum(1)
        return point, boot


def ratio_stats(frame, boot: Boot, metric):
    num, den = RATIO[metric]
    p, b = boot.sums(frame, [num, den])
    with np.errstate(invalid="ignore", divide="ignore"):
        return p[0] / p[1] if p[1] else np.nan, b[:, 0] / b[:, 1]


def ci(x):
    x = np.asarray(x)[np.isfinite(x)]
    return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))) if len(x) else (np.nan, np.nan)


def expected(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-window expected sums over rollout seeds (and model seeds when several methods are pooled)."""
    cols = [c for c in frame.columns if c.endswith(("_sum", "_n", "_agents")) or c == "agents"]
    return frame.groupby(["scene_id", "dataset", "block", "horizon_s", "density"], as_index=False)[cols].mean()


def stats_table(per: pd.DataFrame, rows_spec, slices=None):
    """Point values + 95% CIs per (row, metric, horizon); rows_spec: [(label, methods)] (methods pooled = mean over
    model seeds)."""
    boot = Boot(per[per.method == "ground_truth"])
    out = []
    for label, methods in rows_spec:
        f = per[per.method.isin(methods)]
        if f.empty:
            continue
        e = expected(f)
        for h in sorted(e.horizon_s.unique()):
            eh = e[e.horizon_s == h]
            metrics = ["goal_reached", "frozen"] if h < 0 else ["ade", "fde", "contact20", "contact40"]
            for sl in [None] + (list(DENSITY) if slices and h >= 0 else []):
                es = eh if sl is None else eh[eh.density == sl]
                for metric in metrics:
                    p, b = ratio_stats(es, boot, metric)
                    lo, hi = ci(b)
                    out.append({"row": label, "horizon_s": h, "slice": sl or "all", "metric": metric, "value": p,
                                "ci_low": lo, "ci_high": hi, "agents": float(es[RATIO[metric][1]].sum())})
    return pd.DataFrame(out)


def paired(per: pd.DataFrame, a_methods, b_methods, metric, horizon, sl=None):
    """Paired difference a - b (same bootstrap draws) on one metric / horizon / density slice."""
    boot = Boot(per[per.method == "ground_truth"])
    vals = []
    for ms in (a_methods, b_methods):
        f = per[per.method.isin(ms) & (per.horizon_s == horizon)]
        e = expected(f)
        if sl:
            e = e[e.density == sl]
        vals.append(ratio_stats(e, boot, metric))
    (pa, ba), (pb, bb) = vals
    lo, hi = ci(ba - bb)
    return pa - pb, lo, hi


def w1(a, b, n=512):
    q = np.linspace(0, 1, n)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q)))) if len(a) and len(b) else np.nan


def kin_table(mdir: Path, horizon: float = 8.0) -> pd.DataFrame:
    kin = np.load(mdir / "kinematics.npz")
    keys = [k.split("|") for k in kin.files]
    rows = {}
    for m, s, h, q in keys:
        if float(h) != horizon or m == "ground_truth":
            continue
        model, mseed = model_of(m)
        v = kin[f"{m}|{s}|{h}|{q}"]
        rows.setdefault((model, mseed, q), []).append(v)
    gt = {q: kin[f"ground_truth|0|{horizon:g}|{q}"] for q in ("speed", "acceleration", "turning", "nn_distance")}
    out = []
    for (model, mseed, q), vs in rows.items():
        v = np.concatenate(vs)
        out.append({"model": model, "model_seed": mseed, "quantity": q, "mean": float(v.mean()) if len(v) else np.nan,
                    "w1": w1(v, gt[q]), "gt_mean": float(gt[q].mean())})
    return pd.DataFrame(out)


def rows_spec(per):
    methods = sorted(per.method.unique())
    spec = []
    for m in ["ground_truth", "cv", "sfm", "orca", "sfm_cvgoal", "orca_cvgoal", "socialvae", "socialvae_orcas", "goal_straight",
              "socialvae_rft0"]:
        if m in methods:
            spec.append((m, [m]))
    for v in [*VARIANT, "socialvae_rft", "socialvae_rft_x1"]:
        ms = [m for m in methods if model_of(m)[0] == v]
        if ms:
            spec.append((v, ms))
            spec += [(f"{v}_s{model_of(m)[1]}", [m]) for m in ms]
    return spec


def cmd_stats(args) -> None:
    mdir = args.out / "metrics"
    per = pd.read_csv(mdir / "per_window.csv.gz")
    spec = rows_spec(per)
    st = stats_table(per, spec, slices=True)
    st.to_csv(mdir / "stats.csv", index=False)
    # paired comparisons, per model seed (claim rule: CI excludes 0 with the same sign in all 3 seeds)
    pairs = [("stream_goal", "sfm"), ("stream_goal", "orca"), ("stream_goal", "cv"), ("stream_goal", "stream_nogoal"),
             ("stream_goal", "socialvae"), ("stream_goal", "socialvae_orcas"), ("stream_goal", "sfm_cvgoal"), ("stream_goal", "orca_cvgoal"), ("stream_nogoal", "cv"), ("stream_nogoal", "sfm_cvgoal"),
             ("stream_nogoal", "orca_cvgoal"), ("stream_nogoal", "socialvae"), ("stream_goal", "stream_goal_nofilter"),
             ("stream_goal", "stream_goal_norft")] + [(v, r.get("base", "stream_goal")) for v, r in REVISION.items()] + \
            [(a, b) for a in ("stream_goal_nofilter", "stream_nogoal_nofilter")
             for b in ("sfm", "orca", "cv", "sfm_cvgoal", "orca_cvgoal", "socialvae", "socialvae_orcas")] + \
            [("stream_goal_nofilter", "stream_nogoal_nofilter"), ("stream_goal_nofilter", "goal_straight"),
             ("stream_nogoal_nofilter", "goal_straight"), ("stream_goal_ethucyonly", "stream_goal_loso"), ("stream_goal_map", "stream_goal_ftctl")] + \
            [(v, "stream_goal_rerun") for v in ("stream_goal_ttc10", "stream_goal_ttc15", "stream_goal_orcapub", "stream_goal_orcagen")] + \
            [(a, b) for a in ("socialvae_rft", "socialvae_rft_x1") for b in ("socialvae", "stream_goal_nofilter", "stream_nogoal_nofilter")] + \
            [("socialvae_rft_x1", "socialvae_rft"), ("socialvae_rft0", "socialvae")]
    have = {model_of(m)[0] for m in per.method.unique()}
    out = []
    for a, b in pairs:
        if a not in have or b not in have:
            continue
        for k in SEEDS:
            am = [f"{a}_s{k}"] if model_of(f"{a}_s{k}")[1] else [a]
            bm = [f"{b}_s{k}"] if model_of(f"{b}_s{k}")[1] else [b]
            if not set(am) <= set(per.method) or not set(bm) <= set(per.method):
                continue
            for h in REPORT_H:
                for metric in ("ade", "fde", "contact20", "contact40"):
                    for sl in [None, *DENSITY] if metric in ("ade", "contact40") else [None]:
                        d, lo, hi = paired(per, am, bm, metric, h, sl)
                        out.append({"a": a, "b": b, "model_seed": k, "horizon_s": h, "metric": metric, "slice": sl or "all",
                                    "a_minus_b": d, "ci_low": lo, "ci_high": hi})
            for metric in ("goal_reached", "frozen"):
                d, lo, hi = paired(per, am, bm, metric, -1.0)
                out.append({"a": a, "b": b, "model_seed": k, "horizon_s": -1.0, "metric": metric, "slice": "all",
                            "a_minus_b": d, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(out).to_csv(mdir / "paired.csv", index=False)
    kin_table(mdir, 8.0).to_csv(mdir / "kinematics_8s.csv", index=False)
    kin_table(mdir, 20.0).to_csv(mdir / "kinematics_20s.csv", index=False)
    print(st[(st.slice == "all") & (st.metric == "ade")].pivot(index="row", columns="horizon_s", values="value").round(3))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["sim", "metrics", "stats"])
    p.add_argument("--set", default="ethucy", choices=["ethucy", "steps", "calibration"])
    p.add_argument("--methods", default="")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-windows", type=int)
    p.add_argument("--reuse", type=Path, help="metrics: copy already-scored methods from this metrics dir")
    p.add_argument("--diag", action="store_true", help="sim: also save per-agent-step filter modifications (STREAM)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    {"sim": cmd_sim, "metrics": cmd_metrics, "stats": cmd_stats}[args.stage](args)


if __name__ == "__main__":
    main()
