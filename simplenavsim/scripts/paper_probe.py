"""Agent-perturbation (interactivity) probe P4 (results/paper_runs_2026-11-27/probe).

In each selected scene one pedestrian (the cohort member farthest from the target at the last observed step) is
replaced by a scripted agent; everyone else is simulated by the model for 12 s (30 steps of 0.4 s). The same model
is also run on the unperturbed scene with the same batch layout and random draws, and the target's two rollouts are
compared. Scripts, in the target's frame at t0 (position p, unit heading u from its last observed step, speed v;
n = u rotated +90 deg), all straight lines with a consistent 3.2 s scripted history:

* ``head_on``: starts 8 m ahead of the target on its heading line (p + 8u) and walks toward it (-u) at 1.3 m/s;
* ``crossing``: walks along -n at 1.3 m/s through the point the target would reach in 4 s at constant velocity
  (p + 4 v u), arriving there at t = 4 s (so it starts 5.2 m to the target's left);
* ``abrupt_stop``: starts 3 m ahead of the target (p + 3u), walks along u at the target's speed v, and stops dead
  at t = 1.2 s (stays there).

The scripted agent is forced onto its script at every step (SFM / ORCA: every 0.1 s substep; STREAM: every executed
step, after the soft ORCA filter). Its goal is the script's end point. Replay = everybody follows the recording
(no reaction by construction).

Scenes: windows with >= 3 cohort agents and >= 12 s left, whose target has a full history, a recorded track over
the whole 12 s, and observed speed >= 0.6 m/s; one seeded target per scene; 60 ETH/UCY + 40 STEPS scenes.

Metrics (target pedestrian, 12 s): collision = min distance to the scripted agent < 0.4 m (0.2 m discs touch);
lateral deviation = max_t |(x_pert(t) - x_unpert(t)) . n| (m); clearance = min distance to the scripted agent (m);
reaction onset = first t with |x_pert(t) - x_unpert(t)| > 0.2 m (s; episodes without it count as "no reaction");
peak jerk = max_t |third difference of position| / dt^3 over the perturbed rollout (m/s^3).

    python simplenavsim/scripts/paper_probe.py sim --out results/paper_runs_2026-11-27/probe
    python simplenavsim/scripts/paper_probe.py table --out results/paper_runs_2026-11-27/probe
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_bench as P  # noqa: E402
from simplenavsim.core.state import PedestrianState  # noqa: E402
from simplenavsim.pedestrians.orca import orca_velocities  # noqa: E402
from simplenavsim.pedestrians.social_force import integrate, social_forces  # noqa: E402
from simplenavsim.realism import data as D  # noqa: E402
from simplenavsim.realism import sim as S  # noqa: E402

STEPS = 30
SPEED = 1.3
SCENES = {"ethucy": 60, "steps": 40}
KINDS = ("head_on", "crossing", "abrupt_stop")
CONTACT, REACT = 0.4, 0.2


def select(set_name, count, rng):
    out = []
    for w in P.window_set(set_name):
        if len(w.agent_ids) < 3 or w.steps < STEPS:
            continue
        v = (w.obs[:, -1] - w.obs[:, -2]) / D.DT
        ok = w.scored(STEPS) & (np.linalg.norm(v, axis=-1) >= 0.6)
        if ok.any():
            out.append((w, int(rng.choice(np.flatnonzero(ok)))))
    idx = sorted(rng.choice(len(out), min(count, len(out)), replace=False))
    return [out[i] for i in idx]


def script(w, j, kind):
    """[OBS + STEPS, 2] scripted positions (history then future) and the replaced agent index."""
    p, u = w.obs[j, -1], w.obs[j, -1] - w.obs[j, -2]
    v = np.linalg.norm(u) / D.DT
    u = u / np.linalg.norm(u)
    n = np.array([-u[1], u[0]])
    t = np.arange(-(D.OBS - 1), STEPS + 1)[:, None] * D.DT          # history t <= 0 (t = 0: last observed step)
    if kind == "head_on":
        xy = p + 8.0 * u - SPEED * t * u
    elif kind == "crossing":
        c = p + 4.0 * v * u
        xy = c + n * SPEED * (4.0 - t)
    else:
        xy = p + 3.0 * u + v * np.minimum(t, 1.2) * u
    far = np.linalg.norm(w.obs[:, -1] - p, axis=-1)
    far[j] = -1
    return xy, int(np.argmax(far))


def perturb(w, i, xy):
    obs, ov, goal, fut, fv = w.obs.copy(), w.obs_valid.copy(), w.goal.copy(), w.future.copy(), w.future_valid.copy()
    obs[i], ov[i], goal[i] = xy[:D.OBS], True, xy[-1]
    fut[i, :STEPS], fv[i, :STEPS] = xy[D.OBS:D.OBS + STEPS], True
    return dataclasses.replace(w, obs=obs, obs_valid=ov, goal=goal, future=fut, future_valid=fv)


def physics(kind, x, steps, forced, scr, sfm_p, orca_p, orca_r):
    """SFM / ORCA (as ``realism.sim``) with ``forced [B, N]`` agents pinned to ``scr [B, N, steps + 1, 2]``
    (index 0 = last observed step), linearly interpolated at the substeps."""
    vel0, speed = S.observed_motion(x["obs"], x["obs_valid"])
    agents = torch.as_tensor(x["agents"])
    B, N = agents.shape
    f = torch.as_tensor(forced)
    st = torch.as_tensor(scr)
    pos, vel = torch.as_tensor(x["obs"][:, :, -1].copy()), torch.as_tensor(vel0)
    p = sfm_p if kind == "sfm" else orca_p
    max_speed = (p.max_speed_factor * torch.as_tensor(speed)).clamp(min=0.5)
    dt, out = D.DT / S.SUBSTEPS, []
    batch = S._batch(agents, S.RADIUS)
    robot = SimpleNamespace(pos=torch.full((B, 2), 1e6, dtype=torch.float64))
    absent = torch.zeros(B, dtype=torch.bool)
    rad = torch.full((B, N), orca_r, dtype=torch.float64)
    for k in range(steps):
        for sub in range(S.SUBSTEPS):
            a = (sub + 1) / S.SUBSTEPS
            target = st[:, :, k] * (1 - a) + st[:, :, k + 1] * a
            svel = (st[:, :, k + 1] - st[:, :, k]) / D.DT
            if kind == "sfm":
                state = PedestrianState(pos, vel, agents, ~agents)
                desired = torch.as_tensor(S._toward(pos.numpy(), x["goal"], speed, D.DT))
                acc = social_forces(state, desired, batch, robot, 0.0, absent, sfm_p)
                pos, vel = integrate(state, acc, max_speed, dt)
            else:
                pref = torch.as_tensor(S._toward(pos.numpy(), x["goal"], speed, D.DT))
                vel = orca_velocities(pos, vel, pref, agents, rad, max_speed, dt, orca_p)
                pos = pos + vel * dt
            pos = torch.where(f[..., None], target, pos)
            vel = torch.where(f[..., None], svel, vel)
        out.append(pos.numpy().copy())
    return np.stack(out, 2)


def run_model(name, wins, forced, scr, seed, device, diag=None):
    """Positions [N, STEPS, 2] per window; forced agents pinned to their scripts. ``diag`` (list, STREAM only): gets
    one [N, STEPS] mask per window of agent-steps whose executed step was modified by the filter (> 1 mm)."""
    cal = P.calibration()
    sfm_p, (orca_p, orca_r) = S.calibrated(cal["sfm"], "sfm"), S.calibrated(cal["orca"], "orca")
    model = P.make_sim(name, "ethucy", device) if name.startswith("stream") else None
    if diag is not None and model is not None and model.executor is not None:
        model = model.with_executor(P.WindowDiagExecutor(model.executor))
    else:
        diag = None
    out = []
    for a in range(0, len(wins), 16):
        g = wins[a:a + 16]
        x = S.pad(g)
        B, N = x["agents"].shape
        fm, sc = np.zeros((B, N), bool), np.zeros((B, N, STEPS + 1, 2))
        for b in range(B):
            if forced[a + b] is not None:
                fm[b, forced[a + b]] = True
                sc[b, forced[a + b]] = scr[a + b][D.OBS - 1:]
        if model is None:
            traj = physics(name, x, STEPS, fm, sc, sfm_p, orca_p, orca_r)
        else:
            fmt = torch.as_tensor(fm, device=model.device)
            sct = torch.as_tensor(sc[:, :, 1:], dtype=torch.float32, device=model.device)
            traj = model(x, STEPS, seed=seed, hook=lambda k, nxt: torch.where(fmt[..., None], sct[:, :, k], nxt))
            if diag is not None:
                moved = np.stack(model.executor.moved, 2)
                diag += [moved[b, :len(w.agent_ids)] for b, w in enumerate(g)]
        out += [traj[b, :len(w.agent_ids)] for b, w in enumerate(g)]
    return out


def cmd_sim(args):
    rng = np.random.default_rng(0)
    rows = []
    for set_name, count in SCENES.items():
        sel = select(set_name, count, rng)
        base = [w for w, _ in sel]
        for kind in KINDS:
            pert, forced, scr = [], [], []
            for w, j in sel:
                xy, i = script(w, j, kind)
                pert.append(perturb(w, i, xy))
                forced.append(i)
                scr.append(xy)
            models = [("replay", None), ("sfm", 0), ("orca", 0)] + [(f"stream_goal_s{k}", 0) for k in P.SEEDS] + \
                     [(f"stream_goal_nofilter_s{k}", 0) for k in P.SEEDS]
            if args.models:
                models = [(m, None if m == "replay" else 0) for m in args.models.split(",")]
            for name, seed in models:
                dg = [] if args.diag else None
                if name == "replay":
                    unp = [w.future[:, :STEPS] for w in base]
                    per = [w.future[:, :STEPS] for w in pert]
                else:
                    unp = run_model(name, base, [None] * len(base), [None] * len(base), seed, args.device)
                    per = run_model(name, pert, forced, scr, seed, args.device, dg)
                for e, ((w, j), u, p, i, xy) in enumerate(zip(sel, unp, per, forced, scr)):
                    rows.append({"set": set_name, "scene_id": w.scene_id, "kind": kind, "model": name, "target": j,
                                 **probe_metrics(w, j, u[j], p[j], xy[D.OBS:D.OBS + STEPS],
                                                 np.delete(p, [i, j], 0))})
                    if dg:   # filter-modified agent-steps of the perturbed rollout, scripted agent excluded
                        keep = np.delete(dg[e], i, 0)
                        rows[-1].update(modified_steps=int(keep.sum()), agent_steps=int(keep.size),
                                        target_modified_steps=int(dg[e][j].sum()))
                print(set_name, kind, name, flush=True)
    pd.DataFrame(rows).to_csv(args.out / "probe_episodes.csv", index=False)


def probe_metrics(w, j, unp, per, scripted, others):
    u = w.obs[j, -1] - w.obs[j, -2]
    u = u / np.linalg.norm(u)
    n = np.array([-u[1], u[0]])
    diff = per - unp
    dev = np.linalg.norm(diff, axis=-1)
    react = np.flatnonzero(dev > REACT)
    d_s = np.linalg.norm(per - scripted, axis=-1)
    path = np.concatenate([w.obs[j, -3:], per], 0)
    jerk = np.linalg.norm(np.diff(path, n=3, axis=0), axis=-1) / D.DT ** 3
    upath = np.concatenate([w.obs[j, -3:], unp], 0)
    ujerk = np.linalg.norm(np.diff(upath, n=3, axis=0), axis=-1) / D.DT ** 3
    return {"collision": bool(d_s.min() < CONTACT), "clearance": float(d_s.min()),
            "lateral_dev": float(np.abs(diff @ n).max()), "max_dev": float(dev.max()),
            "reacted": bool(len(react)), "onset_s": float((react[0] + 1) * D.DT) if len(react) else np.nan,
            "peak_jerk": float(jerk.max()), "peak_jerk_unperturbed": float(ujerk.max())}


def boot_ci(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    r = np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))
    m = x[r].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def cmd_table(args):
    ep = pd.read_csv(args.out / "probe_episodes.csv")
    ep["model"] = ep.model.str.replace(r"_s\d$", "", regex=True)
    rows = []
    for (kind, model), f in ep.groupby(["kind", "model"], sort=False):
        g = f.groupby("scene_id")   # STREAM: mean over its 3 model seeds per scene; CIs resample scenes
        per_scene = g[["collision", "lateral_dev", "clearance", "reacted", "peak_jerk", "peak_jerk_unperturbed"]].mean()
        onset = g.onset_s.mean()
        row = {"kind": kind, "model": model, "scenes": len(per_scene)}
        for c, scale in (("collision", 100), ("lateral_dev", 1), ("clearance", 1), ("reacted", 100), ("peak_jerk", 1),
                         ("peak_jerk_unperturbed", 1)):
            lo, hi = boot_ci(per_scene[c] * scale)
            row.update({c: float(per_scene[c].mean() * scale), f"{c}_lo": lo, f"{c}_hi": hi})
        lo, hi = boot_ci(onset)
        row.update({"onset_s": float(np.nanmedian(onset)) if onset.notna().any() else np.nan,
                    "onset_mean_s": float(onset.mean()), "onset_lo": lo, "onset_hi": hi})
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out / "probe_summary.csv", index=False)
    print(pd.DataFrame(rows)[["kind", "model", "scenes", "collision", "lateral_dev", "clearance", "reacted", "onset_mean_s",
                              "peak_jerk", "peak_jerk_unperturbed"]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sim", "table"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--models", default="", help="sim: comma-separated models (default: the paper set)")
    ap.add_argument("--diag", action="store_true", help="sim: record filter-modified agent-steps (STREAM)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"sim": cmd_sim, "table": cmd_table}[args.stage](args)


if __name__ == "__main__":
    main()
