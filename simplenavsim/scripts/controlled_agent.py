"""Controlled-agent test and perturbation probe (results/controlled_agent_2026-12-07).

Does a closed-loop crowd model respond to an agent whose motion it does not control? Human data only: in every window
of the paper benchmark (``paper_bench.window_set``: 549 held-out ETH/UCY windows, 600 held-out STEPS windows) one
recorded pedestrian is the *controlled agent* (stand-in for a robot). Its future is fixed (replayed from the recording
or edited); every other cohort member is simulated in closed loop, exactly as in the benchmark (same batching, same
random draws). The controlled agent's executed positions enter everybody's history (STREAM: ``Stars._rollout`` hook
after every executed 0.4 s step; SFM / ORCA: pinned at every 0.1 s substep, ``paper_probe.physics``; SocialVAE @4:
its rows of every 4-step chunk are overwritten before the chunk becomes history; CV ignores everyone).

Controlled agent (``select``). Eligible: full 8-step history, a gap-free recorded future of >= 20 steps (8 s) and a
mean recorded speed over those 8 s >= 0.5 m/s, and at least one *other* agent scored at 8 s. Rule ``most``: the
eligible agent with the most other 8 s-scored agents within 3 m of it (recorded positions, any of the 20 future steps);
ties -> lowest cohort index. Rule ``rand``: one eligible agent drawn uniformly (rng seeded by crc32 of the window id).
Beyond its recorded track the controlled agent holds its last recorded position (gaps: linear interpolation).

Conditions (``CONDS``):
* ``free``: nobody replaced (the benchmark rollouts; sanity check: must reproduce paper_bench trajectories);
* ``seen_<rule>``: controlled agent replayed, visible to the others;
* ``blind_<rule>``: controlled agent replayed but removed from the scene for the model (``agents`` False: not a
  graph node / neighbour, also in the observed history), i.e. the others cannot see it;
* perturbation probe (rule ``most``, visible): ``stop`` (stands still at its last observed position from t0, goal =
  that position), ``veer`` (recorded path shifted sideways by 1 m, ramped in over the first 5 steps (2 s), toward
  the side of its nearest 8 s-scored neighbour at their recorded closest approach; goal shifted likewise), ``fast``
  (recorded path traversed at 1.5x speed, then holding; goal unchanged).

Scoring (``metrics``): ADE / FDE of the *other* scored agents (``Window.scored``) at 4.8 / 8 / 12 s, sliced by their
recorded closest approach to the controlled agent over the horizon (both recorded). Probe (``probe``): per other agent
scored at 8 s, the perturbed rollout vs the ``seen_most`` rollout of the same model and seeds (paired), over 8 s.

    python simplenavsim/scripts/controlled_agent.py select
    python simplenavsim/scripts/controlled_agent.py sim --set ethucy --methods stream_goal_nofilter_s1 --seeds 5
    python simplenavsim/scripts/controlled_agent.py metrics --set ethucy
    python simplenavsim/scripts/controlled_agent.py stats
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as P  # noqa: E402  (sets D.MAX_STEPS = 50)
from paper_probe import physics  # noqa: E402

D, S = P.D, P.S
# Deterministic CUDA kernels (scatter / index_add in the graph model): identical inputs give identical rollouts, so the
# paired condition differences are not blurred by run-to-run GPU noise (benchmark re-runs differ by up to metres in
# single windows, ADE within ~0.007 m: results/goal_conditioned_2026-12-03/closed_loop_repro_ethucy.md).
import os  # noqa: E402
if os.environ.get("CA_DETERMINISTIC", "1") == "1":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
OUT = P.REPO / "results/controlled_agent_2026-12-07"
H8 = 20                     # 8 s: replay requirement and probe horizon
NEAR, MIN_SPEED = 3.0, 0.5
VEER, VEER_RAMP, FAST = 1.0, 5, 1.5
CONDS = ("free", "seen_most", "blind_most", "seen_rand", "blind_rand", "stop", "veer", "fast")
PERT = ("stop", "veer", "fast")
HS = {4.8: 12, 8.0: 20, 12.0: 30}
BINS = {"d<1": (0, 1), "1-2": (1, 2), "2-3": (2, 3), "3-5": (3, 5), "5-10": (5, 10), "d>10": (10, np.inf)}
DET = ("cv", "sfm", "orca")
CONTACT, REACT = 0.4, 0.2


# ----------------------------------------------------------------------------- selection / scripts


def rec_min_dist(w, i, h):
    """[N] min recorded distance of every agent to agent ``i`` over future steps < h (both recorded); inf if none."""
    fut, ok = w.future[:, :h], w.future_valid[:, :h] & w.future_valid[i, :h]
    d = np.linalg.norm(fut - fut[i], axis=-1)
    return np.where(ok, d, np.inf).min(1) if h else np.full(len(fut), np.inf)


def select(w) -> dict:
    n = len(w.agent_ids)
    out = {"scene_id": w.scene_id, "dataset": w.dataset, "most": -1, "rand": -1, "eligible": 0, "nbrs_most": 0,
           "nbrs_rand": 0}
    if w.steps < H8:
        return out
    scored = w.scored(H8)
    fv = w.future_valid[:, :H8].all(1)
    path = np.concatenate([w.obs[:, -1:], np.nan_to_num(w.future[:, :H8])], 1)
    speed = np.linalg.norm(np.diff(path, axis=1), axis=-1).mean(1) / D.DT
    elig = w.obs_valid.all(1) & fv & (speed >= MIN_SPEED)
    cands, counts = [], []
    for i in np.flatnonzero(elig):
        others = scored & (np.arange(n) != i)
        if not others.any():
            continue
        cands.append(int(i))
        counts.append(int((rec_min_dist(w, i, H8)[others] < NEAR).sum()))
    if not cands:
        return out
    most = cands[int(np.argmax(counts))]
    rand = cands[int(np.random.default_rng(zlib.crc32(w.scene_id.encode())).integers(len(cands)))]
    out.update(most=most, rand=rand, eligible=len(cands), nbrs_most=max(counts), nbrs_rand=counts[cands.index(rand)])
    return out


def selection(set_name, wins=None) -> dict:
    path = OUT / f"selection_{set_name}.csv"
    if not path.exists():
        wins = wins or P.window_set(set_name)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([select(w) for w in wins]).to_csv(path, index=False)
    f = pd.read_csv(path)
    return {r.scene_id: r for r in f.itertuples()}


def recorded_path(w, i, steps):
    """[steps, 2] recorded future of agent ``i`` (linear over gaps, holding after the last recorded step)."""
    t = np.arange(-1, w.steps)
    ok = np.concatenate([[True], w.future_valid[i]])
    pts = np.concatenate([w.obs[i, -1:], w.future[i]])
    q = np.arange(steps, dtype=float)
    return np.stack([np.interp(q, t[ok], pts[ok, c]) for c in (0, 1)], -1)


def veer_side(w, i):
    """Unit lateral vector (perpendicular to the agent's 8 s heading) toward its nearest 8 s-scored neighbour."""
    p0 = w.obs[i, -1]
    u = w.future[i, H8 - 1] - p0
    u = u / max(np.linalg.norm(u), 1e-9)
    nvec = np.array([-u[1], u[0]])
    d = rec_min_dist(w, i, H8)
    d[~(w.scored(H8) & (np.arange(len(d)) != i))] = np.inf
    j = int(np.argmin(d))
    ok = w.future_valid[j, :H8]
    dist = np.where(ok, np.linalg.norm(w.future[j, :H8] - w.future[i, :H8], axis=-1), np.inf)
    t = int(np.argmin(dist))
    side = np.sign((w.future[j, t] - w.future[i, t]) @ nvec) or 1.0
    return side * nvec


def script(w, i, kind, steps=D.MAX_STEPS):
    """Controlled agent's executed positions [steps, 2] and goal for condition kind (replay / stop / veer / fast)."""
    rec, goal = recorded_path(w, i, steps), w.goal[i].copy()
    p0 = w.obs[i, -1]
    if kind == "stop":
        return np.repeat(p0[None], steps, 0), p0.copy()
    if kind == "veer":
        n = veer_side(w, i)
        ramp = np.minimum(1.0, (np.arange(steps) + 1) / VEER_RAMP)[:, None]
        return rec + VEER * ramp * n, goal + VEER * n
    if kind == "fast":
        t = np.arange(-1, steps)
        pts = np.concatenate([p0[None], rec])
        q = np.minimum(FAST * (np.arange(steps) + 1) - 1, steps - 1)
        return np.stack([np.interp(q, t, pts[:, c]) for c in (0, 1)], -1), goal
    return rec, goal


def plan(cond):
    """(rule, blind, script kind) of a condition; rule None = nobody replaced."""
    if cond == "free":
        return None, False, None
    if cond in PERT:
        return "most", False, cond
    kind, rule = cond.split("_")
    return rule, kind == "blind", "replay"


# ----------------------------------------------------------------------------- simulators


def socialvae(method, set_name, device):
    """Raw SocialVAE predictors per fold, as paper_bench.make_sim (official LOSO checkpoints / STEPS; RFT x4)."""
    from forecast_bench.predict_socialvae import make_predictor
    rft = re.fullmatch(r"socialvae_rft_s(\d)", method)
    variant = (lambda fold: f"ckpt:{P.SVRFT_DIR / f'x4_s{rft.group(1)}' / fold / 'best.pt'}") if rft else \
        (lambda fold: "steps" if fold == "steps" else f"official:{fold}")
    cache = {}

    def get(dataset):
        key = "steps" if set_name == "steps" else dataset
        if key not in cache:
            cache[key] = make_predictor(variant(key), device)
        return cache[key]
    return get


def receding_forced(predict, x, steps, seed, fm, scr, stride=4):
    """forecast_bench.closed_loop.receding (predict 12, execute ``stride``) with agents ``fm`` [B, N] following
    ``scr`` [B, N, steps + 1, 2] (index 0 = last observed): their rows of each executed chunk are overwritten before
    the chunk becomes the next history. Identical to ``receding`` (same draws) when nothing is forced."""
    B, N = x["agents"].shape
    out = np.zeros((B, N, steps, 2))
    rng = np.random.default_rng(seed)
    scr = np.concatenate([scr, np.repeat(scr[:, :, -1:], stride, 2)], 2)   # the last chunk may run past ``steps``
    for b in range(B):
        a = x["agents"][b]
        idx = np.flatnonzero(a)
        f = fm[b, a]
        obs, valid = x["obs"][b, a].copy(), x["obs_valid"][b, a].copy()
        done, k = [], 0
        for _ in range(math.ceil(steps / stride)):
            pred = np.nan_to_num(predict(obs, valid, k=1, seed=int(rng.integers(1 << 31)))[:, 0, :stride], nan=0.0)
            n = pred.shape[1]
            if f.any():
                pred[f] = scr[b, idx[f], 1 + k:1 + k + n]
            k += n
            done.append(pred)
            obs = np.concatenate([obs, pred], 1)[:, -D.OBS:]
            valid = np.concatenate([valid, np.ones(pred.shape[:2], bool)], 1)[:, -D.OBS:]
        out[b, a] = np.concatenate(done, 1)[:, :steps]
    return np.where(fm[..., None, None], scr[:, :, 1:steps + 1], out)


class Runner:
    def __init__(self, method, set_name, device):
        self.method, self.set_name, self.device = method, set_name, device
        cal = P.calibration()
        self.sfm_p, (self.orca_p, self.orca_r) = S.calibrated(cal["sfm"], "sfm"), S.calibrated(cal["orca"], "orca")
        if method.startswith("stream"):
            self.kind, self.model = "stream", P.make_sim(method, set_name, device)
        elif method.startswith("socialvae"):
            self.kind, self.model = "socialvae", socialvae(method, set_name, device)
        else:
            self.kind, self.model = method, None

    def __call__(self, x, steps, seed, dataset, fm, scr):
        if self.kind == "stream":
            if not fm.any():
                return self.model(x, steps, seed=seed, dataset=dataset)
            fmt = torch.as_tensor(fm, device=self.model.device)
            sct = torch.as_tensor(scr[:, :, 1:], dtype=torch.float32, device=self.model.device)
            traj = self.model(x, steps, seed=seed, dataset=dataset,
                              hook=lambda k, nxt: torch.where(fmt[..., None], sct[:, :, k], nxt))
            return np.where(fm[..., None, None], scr[:, :, 1:], traj)   # blind: not a node, still at its script
        if self.kind == "socialvae":
            return receding_forced(self.model(dataset), x, steps, seed, fm, scr)
        if self.kind == "cv":
            return np.where(fm[..., None, None], scr[:, :, 1:], S.cv(x, steps))
        if not fm.any():   # the benchmark functions (sanity: reproduce paper_bench exactly)
            return S.sfm(x, steps, params=self.sfm_p) if self.kind == "sfm" else \
                S.orca(x, steps, params=self.orca_p, radius=self.orca_r)
        traj = physics(self.kind, x, steps, fm, scr, self.sfm_p, self.orca_p, self.orca_r)
        return np.where(fm[..., None, None], scr[:, :, 1:], traj)


def groups(wins):
    """paper_bench.simulate batching (same order / batch layout -> same random draws per agent)."""
    order = sorted(wins, key=lambda w: (w.dataset, w.recording, len(w.agent_ids)))
    out, cur = [], []
    for w in order:
        if cur and (len(cur) == 32 or cur[0].dataset != w.dataset):
            out.append(cur)
            cur = []
        cur.append(w)
    return out + ([cur] if cur else [])


def simulate(run, wins, sel, cond, seed):
    rule, blind, kind = plan(cond)
    out = {}
    for g in groups(wins):
        x = S.pad(g)
        B, N = x["agents"].shape
        fm, scr = np.zeros((B, N), bool), np.repeat(x["obs"][:, :, -1:], D.MAX_STEPS + 1, 2)
        for b, w in enumerate(g):
            i = int(getattr(sel[w.scene_id], rule)) if rule else -1
            if i < 0:
                continue
            path, goal = script(w, i, kind)
            fm[b, i], scr[b, i, 1:], x["goal"][b, i] = True, path, goal
            if blind:
                x["agents"][b, i] = False
        traj = run(x, D.MAX_STEPS, seed, g[0].dataset, fm, scr)
        for b, w in enumerate(g):
            out[w.scene_id] = np.asarray(traj[b, :len(w.agent_ids), :w.steps], np.float32)
    return out


def tdir(set_name):
    return OUT / set_name / "trajectories"


def cmd_sim(args):
    wins = P.window_set(args.set)
    sel = selection(args.set, wins)
    d = tdir(args.set)
    d.mkdir(parents=True, exist_ok=True)
    conds = args.conds.split(",")
    for method in args.methods.split(","):
        seeds = [0] if method in DET else ([int(s) for s in args.seed_list.split(",")] if args.seed_list else range(args.seeds))
        run = None
        for seed in seeds:
            for cond in conds:
                path = d / f"{method}__{cond}_r{seed}.npz"
                if path.exists():
                    continue
                run = run or Runner(method, args.set, args.device)
                t = time.perf_counter()
                trajs = simulate(run, wins, sel, cond, seed)
                print(f"{args.set} {method} {cond} r{seed}: {time.perf_counter() - t:.0f} s", flush=True)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **trajs)
                tmp.rename(path)


# ----------------------------------------------------------------------------- metrics


def model_of(method):
    m = re.fullmatch(r"(.+)_s(\d)", method)
    return (m.group(1), int(m.group(2))) if m else (method, 0)


def heading_normal(w):
    v = w.obs[:, -1] - w.obs[:, -2]
    u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    return np.stack([-u[:, 1], u[:, 0]], -1)


def score_ade(traj, w, i, cond, rule):
    rows = []
    base = {"cond": cond, "rule": rule, "scene_id": w.scene_id, "dataset": w.dataset,
            "block": f"{w.recording}:{w.start // P.BLOCK}"}
    for lab, h in HS.items():
        s = w.scored(h)
        s[i] = False
        if not s.any():
            continue
        d = rec_min_dist(w, i, h)[s]
        err = np.linalg.norm(traj[s, :h] - w.future[s, :h], axis=-1)
        ade, fde = err.mean(1), err[:, -1]
        masks = {"all": np.ones(len(d), bool), "near": d < NEAR, "far": d >= NEAR,
                 **{k: (d >= lo) & (d < hi) for k, (lo, hi) in BINS.items()}}
        for sl, m in masks.items():
            rows.append({**base, "horizon_s": lab, "slice": sl, "agents": int(m.sum()), "ade_sum": float(ade[m].sum()),
                         "fde_sum": float(fde[m].sum())})
    return rows


def probe_rows(pert, ref, w, i, cond):
    """Per other 8 s-scored agent: response of the perturbed rollout vs the seen_most rollout (same seeds)."""
    s = w.scored(H8)
    s[i] = False
    rows = []
    c_p, c_r = pert[i, :H8], ref[i, :H8]
    nrm = heading_normal(w)
    start = w.obs[:, -1]
    for j in np.flatnonzero(s):
        yp, yr = pert[j, :H8], ref[j, :H8]
        dev = yp - yr
        mag = np.linalg.norm(dev, axis=-1)
        dp = np.linalg.norm(yp - c_p, axis=-1)
        sp = np.linalg.norm(np.diff(np.concatenate([start[j:j + 1], yp]), axis=0), axis=-1) / D.DT
        sr = np.linalg.norm(np.diff(np.concatenate([start[j:j + 1], yr]), axis=0), axis=-1) / D.DT
        on = np.flatnonzero(mag > REACT)
        rows.append({"cond": cond, "scene_id": w.scene_id, "dataset": w.dataset, "block": f"{w.recording}:{w.start // P.BLOCK}",
                     "agent": int(j), "exposure": float(np.linalg.norm(yr - c_p, axis=-1).min()),   # no-reaction clearance
                     "ref_clearance": float(np.linalg.norm(yr - c_r, axis=-1).min()),
                     "rec_clearance": float(rec_min_dist(w, i, H8)[j]),
                     "clearance": float(dp.min()), "lateral_dev": float(np.abs(dev @ nrm[j]).max()),
                     "max_dev": float(mag.max()), "speed_change": float(sp.mean() - sr.mean()),
                     "reacted": bool(len(on)), "onset_s": float((on[0] + 1) * D.DT) if len(on) else np.nan,
                     "onset_dist": float(dp[on[0]]) if len(on) else np.nan})
    return rows


def interaction_rows(traj, w, i, source):
    """Lateral deviation of every other 8 s-scored agent from its constant-velocity extrapolation (max over 8 s,
    perpendicular to its observed heading) vs its closest approach to the controlled agent (same trajectories)."""
    s = w.scored(H8)
    s[i] = False
    nrm = heading_normal(w)
    v = (w.obs[:, -1] - w.obs[:, -2])
    cvp = w.obs[:, -1:, :] + v[:, None] * np.arange(1, H8 + 1)[None, :, None]
    rows = []
    for j in np.flatnonzero(s):
        dev = traj[j, :H8] - cvp[j]
        rows.append({"source": source, "scene_id": w.scene_id, "dataset": w.dataset, "agent": int(j),
                     "block": f"{w.recording}:{w.start // P.BLOCK}",
                     "closest": float(np.linalg.norm(traj[j, :H8] - traj[i, :H8], axis=-1).min()),
                     "cv_lateral": float(np.abs(dev @ nrm[j]).max())})
    return rows


def cmd_metrics(args):
    wins = P.window_set(args.set)
    sel = selection(args.set, wins)
    d = tdir(args.set)
    mdir = OUT / args.set / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in sorted(d.glob("*__*_r*.npz")):
        if p.stem.endswith(".tmp"):
            continue
        method, cond, seed = re.fullmatch(r"(.+)__(.+)_r(\d+)", p.stem).groups()
        files.setdefault(method, {}).setdefault(int(seed), {})[cond] = p
    ade, probe, inter = [], [], []
    gt = {w.scene_id: w.future for w in wins}
    for w in wins:   # recorded human-human statistic (rule most)
        i = int(sel[w.scene_id].most)
        if i >= 0:
            inter += interaction_rows(np.nan_to_num(w.future), w, i, "recorded")
    for method, by_seed in sorted(files.items()):
        model, mseed = model_of(method)
        acc = {}
        for seed, conds in sorted(by_seed.items()):
            loaded = {c: np.load(p) for c, p in conds.items()}
            for cond, f in loaded.items():
                rule, _, _ = plan(cond)
                for r in ([rule] if rule else ["most", "rand"]):
                    for w in wins:
                        i = int(getattr(sel[w.scene_id], r))
                        if i < 0:
                            continue
                        for row in score_ade(f[w.scene_id], w, i, cond, r):
                            key = (row["cond"], row["rule"], row["scene_id"], row["horizon_s"], row["slice"])
                            a = acc.setdefault(key, {**row, "ade_sum": 0.0, "fde_sum": 0.0, "n": 0})
                            a["ade_sum"] += row["ade_sum"]
                            a["fde_sum"] += row["fde_sum"]
                            a["n"] += 1
            if "seen_most" in loaded:
                for w in wins:
                    i = int(sel[w.scene_id].most)
                    if i < 0:
                        continue
                    ref = loaded["seen_most"][w.scene_id]
                    inter += [{**r, "method": model, "model_seed": mseed, "seed": seed}
                              for r in interaction_rows(ref, w, i, "sim")]
                    for cond in PERT:
                        if cond in loaded:
                            probe += [{**r, "method": model, "model_seed": mseed, "seed": seed}
                                      for r in probe_rows(loaded[cond][w.scene_id], ref, w, i, cond)]
            print(args.set, method, seed, sorted(loaded), flush=True)
        for a in acc.values():   # expectation over rollout seeds (sums averaged)
            n = a.pop("n")
            ade.append({"method": model, "model_seed": mseed, "rollouts": n, **a,
                        "ade_sum": a["ade_sum"] / n, "fde_sum": a["fde_sum"] / n})
    del gt
    pd.DataFrame(ade).to_csv(mdir / "ade.csv.gz", index=False)
    pd.DataFrame(probe).to_csv(mdir / "probe.csv.gz", index=False)
    pd.DataFrame(inter).to_csv(mdir / "interaction.csv.gz", index=False)
    pd.DataFrame([{"scene_id": w.scene_id, "dataset": w.dataset, "block": f"{w.recording}:{w.start // P.BLOCK}"}
                  for w in wins]).to_csv(mdir / "blocks.csv", index=False)


def cmd_sanity(args):
    """free condition vs the benchmark trajectories of the same method / seed (paper_bench sim)."""
    wins = P.window_set(args.set)
    src = {"stream_goal_nofilter": P.REPO / f"results/goal_conditioned_2026-12-03/{args.set}/trajectories",
           "stream_nogoal_nofilter": P.REPO / f"results/goal_conditioned_2026-12-03/{args.set}/trajectories",
           "socialvae_rft": P.REPO / f"results/socialvae_rft_2026-12-04/{args.set}/trajectories"}
    rows = []
    for p in sorted(tdir(args.set).glob("*__free_r*.npz")):
        method, _, seed = re.fullmatch(r"(.+)__(.+)_r(\d+)", p.stem).groups()
        model, _ = model_of(method)
        ref = src.get(model, P.REPO / f"results/goal_conditioned_2026-12-03/{args.set}/trajectories") / f"{method}_r{seed}.npz"
        if not ref.exists():
            rows.append({"method": method, "seed": seed, "reference": "missing"})
            continue
        a, b = np.load(p), np.load(ref)
        diff = max(float(np.nanmax(np.abs(a[w.scene_id] - b[w.scene_id]))) for w in wins)
        res = {"method": method, "seed": int(seed), "reference": str(ref.relative_to(P.REPO)), "max_abs_diff_m": diff}
        for lab, h in HS.items():
            for name, f in (("ours", a), ("bench", b)):
                num = den = 0.0
                for w in wins:
                    s = w.scored(h)
                    if s.any():
                        num += np.linalg.norm(f[w.scene_id][s, :h] - w.future[s, :h], axis=-1).mean(1).sum()
                        den += s.sum()
                res[f"ade_{lab:g}s_{name}"] = num / den
        rows.append(res)
        print(res, flush=True)
    pd.DataFrame(rows).to_csv(OUT / args.set / "sanity_free_vs_benchmark.csv", index=False)


# ----------------------------------------------------------------------------- statistics

LABEL = {"stream_goal_nofilter": "STREAM †", "stream_nogoal_nofilter": "STREAM goal-free", "sfm": "SFM †", "orca": "ORCA †",
         "cv": "Constant velocity", "socialvae": "SocialVAE (@4)", "socialvae_rft": "SocialVAE + RFT (@4)"}
ORDER = list(LABEL)
SETS = {"ethucy": "ETH/UCY (549 windows)", "steps": "STEPS test (600 windows)"}


class Boot(P.Boot):
    """paper_bench.Boot (blocks of 50 steps per recording, stratified by dataset, 2000 reps, seed 0) with generic
    column sums."""


def ratio(boot, frame, num, den):
    p, b = boot.sums(frame, [num, den])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (p[0] / p[1] if p[1] else np.nan), b[:, 0] / b[:, 1]


def pooled(f):
    """Per-window expectation over model seeds (each row already averaged over rollout seeds)."""
    cols = [c for c in f.columns if c.endswith("_sum") or c == "agents"]
    return f.groupby(["scene_id", "dataset", "block"], as_index=False)[cols].mean()


def fmt(p, lo, hi, nd=3):
    return f"{p:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def claim(per_seed):
    """Claim rule: every model seed's CI excludes 0 with the same sign."""
    signs = {(1 if lo > 0 else -1 if hi < 0 else 0) for _, lo, hi in per_seed}
    return "yes (" + ("+" if 1 in signs else "-") + ")" if len(signs) == 1 and 0 not in signs else "no"


def ade_stats(set_name):
    mdir = OUT / set_name / "metrics"
    f = pd.read_csv(mdir / "ade.csv.gz")
    boot = Boot(pd.read_csv(mdir / "blocks.csv"))
    rows = []
    comps = {"seen-free": ("seen", "free"), "seen-blind": ("seen", "blind"), "blind-free": ("blind", "free")}
    for (method, rule, h, sl), g in f.groupby(["method", "rule", "horizon_s", "slice"]):
        def cond_of(kind):
            return "free" if kind == "free" else f"{kind}_{rule}"
        seeds = sorted(g.model_seed.unique())
        vals = {}
        for kind in ("free", "seen", "blind"):
            for ms in [None] + seeds:
                gg = g[(g.cond == cond_of(kind)) & ((g.model_seed == ms) if ms is not None else True)]
                if gg.empty:
                    continue
                vals[(kind, ms)] = ratio(boot, pooled(gg), "ade_sum", "agents")
        base = {"set": set_name, "method": method, "rule": rule, "horizon_s": h, "slice": sl,
                "agents": int(g[g.cond == "free"].groupby("scene_id").agents.first().sum())}
        for kind in ("free", "seen", "blind"):
            if (kind, None) in vals:
                p, b = vals[(kind, None)]
                rows.append({**base, "quantity": f"ade_{kind}", "model_seed": "pooled", "value": p, "ci_low": ci_(b)[0],
                             "ci_high": ci_(b)[1]})
        for name, (a, c) in comps.items():
            for ms in [None] + seeds:
                if (a, ms) not in vals or (c, ms) not in vals:
                    continue
                (pa, ba), (pc, bc) = vals[(a, ms)], vals[(c, ms)]
                lo, hi = ci_(ba - bc)
                rows.append({**base, "quantity": name, "model_seed": "pooled" if ms is None else ms, "value": pa - pc,
                             "ci_low": lo, "ci_high": hi, "rel": (pa - pc) / pc if pc else np.nan})
    # difference in differences: (seen - blind) near minus far, (seen - free) near minus far
    for (method, rule, h), g in f[f.slice.isin(["near", "far"])].groupby(["method", "rule", "horizon_s"]):
        for name, (a, c) in (("did_seen-blind", ("seen", "blind")), ("did_seen-free", ("seen", "free"))):
            ca = lambda k: "free" if k == "free" else f"{k}_{rule}"
            for ms in [None] + sorted(g.model_seed.unique()):
                gs = g if ms is None else g[g.model_seed == ms]
                parts = {}
                for sl in ("near", "far"):
                    for k in (a, c):
                        gg = gs[(gs.slice == sl) & (gs.cond == ca(k))]
                        if gg.empty:
                            break
                        parts[(sl, k)] = ratio(boot, pooled(gg), "ade_sum", "agents")
                if len(parts) < 4:
                    continue
                d = lambda i: (parts[("near", a)][i] - parts[("near", c)][i]) - (parts[("far", a)][i] - parts[("far", c)][i])
                lo, hi = ci_(d(1))
                rows.append({"set": set_name, "method": method, "rule": rule, "horizon_s": h, "slice": "near-far",
                             "quantity": name, "model_seed": "pooled" if ms is None else ms, "value": d(0),
                             "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def ci_(b):
    return P.ci(b)


PROBE_COLS = {"reacted": "reaction rate (%)", "lateral_dev": "lateral dev. (m)", "speed_change": "speed change (m/s)",
              "clearance_gain": "clearance gain (m)", "contact": "contact < 0.4 m (%)", "contact_noreact": "no-reaction contact (%)",
              "onset_dist": "onset distance (m)"}
EXPOSURE = {"exposed (<1 m)": (0, 1.0), "1-3 m": (1.0, 3.0), "unexposed (>5 m)": (5.0, np.inf)}


def probe_stats(set_name):
    mdir = OUT / set_name / "metrics"
    f = pd.read_csv(mdir / "probe.csv.gz")
    boot = Boot(pd.read_csv(mdir / "blocks.csv"))
    f["clearance_gain"] = f.clearance - f.exposure
    f["contact"] = (f.clearance < CONTACT).astype(float)
    f["contact_noreact"] = (f.exposure < CONTACT).astype(float)
    f["reacted"] = f.reacted.astype(float)
    f["onset_has"] = f.onset_dist.notna().astype(float)
    f["onset_dist"] = f.onset_dist.fillna(0.0)
    # per agent: mean over rollout seeds within a model seed, then over model seeds
    key = ["method", "cond", "scene_id", "dataset", "block", "agent"]
    a = f.groupby(key + ["model_seed"], as_index=False)[list(PROBE_COLS) + ["exposure", "onset_has"]].mean()
    rows = []
    for ms in ["pooled"] + sorted(a.model_seed.unique()):
        aa = a if ms == "pooled" else a[a.model_seed == ms]
        aa = aa.groupby(key, as_index=False)[list(PROBE_COLS) + ["exposure", "onset_has"]].mean()
        aa["one"] = 1.0
        for (method, cond), g in aa.groupby(["method", "cond"]):
            for ex, (lo_, hi_) in EXPOSURE.items():
                gg = g[(g.exposure >= lo_) & (g.exposure < hi_)]
                if gg.empty:
                    continue
                for col in PROBE_COLS:
                    den = "onset_has" if col == "onset_dist" else "one"
                    p, b = ratio(boot, gg, col, den)
                    scale = 100 if col in ("reacted", "contact", "contact_noreact") else 1
                    lo, hi = ci_(b)
                    rows.append({"set": set_name, "method": method, "model_seed": ms, "cond": cond, "exposure": ex,
                                 "agents": len(gg), "metric": col, "value": p * scale, "ci_low": lo * scale,
                                 "ci_high": hi * scale})
    return pd.DataFrame(rows)


CLOSE_BINS = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, np.inf]


def interaction_stats(set_name):
    f = pd.read_csv(OUT / set_name / "metrics" / "interaction.csv.gz")
    f["method"] = f.method.fillna("recorded")
    f["bin"] = pd.cut(f.closest, CLOSE_BINS, right=False).astype(str)
    g = f.groupby(["method", "bin"]).cv_lateral.agg(["mean", "median", "count"]).reset_index()
    g["set"] = set_name
    return g


def cmd_stats(args):
    out = []
    for s in ("ethucy", "steps"):
        if (OUT / s / "metrics" / "ade.csv.gz").exists():
            out.append((s, ade_stats(s), probe_stats(s), interaction_stats(s)))
    pd.concat([o[1] for o in out]).to_csv(OUT / "ade_stats.csv", index=False)
    pd.concat([o[2] for o in out]).to_csv(OUT / "probe_stats.csv", index=False)
    pd.concat([o[3] for o in out]).to_csv(OUT / "interaction_stats.csv", index=False)
    print("written", OUT)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["select", "sim", "metrics", "sanity", "stats"])
    p.add_argument("--set", default="ethucy", choices=["ethucy", "steps"])
    p.add_argument("--methods", default="")
    p.add_argument("--conds", default=",".join(CONDS))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-list", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.stage == "select":
        for s in ("ethucy", "steps"):
            f = pd.DataFrame(selection(s).values())
            print(s, len(f), "windows;", int((f.most >= 0).sum()), "with a controlled agent; mean nbrs (most / rand)",
                  f[f.most >= 0].nbrs_most.mean().round(2), f[f.most >= 0].nbrs_rand.mean().round(2))
        return
    {"sim": cmd_sim, "metrics": cmd_metrics, "sanity": cmd_sanity, "stats": cmd_stats}[args.stage](args)


if __name__ == "__main__":
    main()
