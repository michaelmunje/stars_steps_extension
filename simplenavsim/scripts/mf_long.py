"""Long-episode check of the scorecard (results/model_fixes_2026-12-07), with D5's runner (branch long-episodes,
worktree /scratch/09865/mmunje/stars-longsim, ``simplenavsim/scripts/long_episodes.py``; its code is imported from
there unchanged, nothing is written to that worktree).

Recorded mode: the 35 non-overlapping 4.8-min windows of the STEPS test recordings, recorded entries, goal = track
end. Model ``ck_<run stem>_s<k>`` = checkpoint ``experiments/stars_ma/runs/<run stem>_s<k>`` driven by D5's
``StreamCrowdModel``; rollout seeds 0, 1, 2. Outputs in ``experiments/model_fixes/long`` (git-ignored); the replay,
the scene file and D5's STREAM † runs (= ``ck_ep_rft_tsg``) are linked from D5's output.

    python simplenavsim/scripts/mf_long.py sim --runs mf_ovl1 --train-seeds 1,2,3
    python simplenavsim/scripts/mf_long.py stats
    python simplenavsim/scripts/mf_long.py compare --pairs mf_ovl1:wm_ft_nomap,wm_ft_nomap:ep_rft_tsg

Metrics (D5 definitions): walkers stalled % (≥ 1 m from goal, < 0.2 m in 4 s), frozen walkers (% of walkers,
stalled ≥ 30 s), stall bout mean (s), dwell median (s), mean speed (m/s), speed W1, NN W1, pairs < 0.3 m.
``compare``: paired a - b per training seed (rollout seeds averaged per window), 95 % CI over recordings
(D5's ``paired_boot``); claim = same sign in all 3 training seeds.
"""
from __future__ import annotations

import argparse
import re
import os
import sys
from pathlib import Path

LONGSIM = Path("/scratch/09865/mmunje/stars-longsim")
HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "experiments/model_fixes/long"
os.environ.setdefault("LONG_EP_OUT", str(OUT))
# This worktree's ``baselines`` package (a superset of D5's, identical at the branch point; it knows the round-6
# longer-history decoder input) is imported first, so D5's code loads such checkpoints; everything else is D5's.
sys.path.insert(0, str(HERE / "src"))
import baselines.history  # noqa: E402,F401
import baselines.train_stars_ma  # noqa: E402,F401
sys.path = [str(LONGSIM / "src"), str(LONGSIM / "simplenavsim/scripts")] + [p for p in sys.path if "stars-fixes" not in p]
for _m in [m for m in sys.modules if m == "simplenavsim" or m.startswith("simplenavsim.")]:
    del sys.modules[_m]   # this worktree's simplenavsim (pulled in by train_stars_ma) must not shadow D5's

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import long_episodes as L  # noqa: E402
from simplenavsim.longsim import crowds as C  # noqa: E402

D5_OUT = LONGSIM / "runs/long_episodes/out"
RUNS_ABS = "/scratch/09865/mmunje/stars-forecasting/experiments/stars_ma/runs/{run}/checkpoints/best.pt"
RESULTS = HERE / "results/model_fixes_2026-12-07/long"
SEEDS = (1, 2, 3)


def register(stems):
    """``<stem>`` -> model ck_<stem>_s<k>; ``sp:<stem>`` -> cksp_<stem>_s<k> = the same + the test-time
    preferred-speed adapter (``realism.speed_adapter``, applied to every 0.4 s re-forecast target)."""
    C.RUNS = RUNS_ABS
    for stem in stems:
        base_stem = re.sub(r"^(fx)?(sp\d*[msc]*)?(ra\d+)?:", "", stem)
        C.STREAM_RUNS[f"ck_{base_stem}"] = base_stem + "_s{k}"
    L.STOCHASTIC = tuple(L.STOCHASTIC) + ("ck",)
    if not getattr(C, "_mf_wrapped", False):
        base = C.make_crowd

        def make_crowd(name, *args, **kw):
            sp = re.match(r"ck(fx)?(sp(\d*)([msc]*))?(ra(\d+))?_", name)
            model = base("ck_" + name[sp.end():] if sp else name, *args, **kw)
            cls = type(model)
            if getattr(getattr(model, "model", None), "decoder_recipe", {}).get("hist"):
                cls = _hist_class(cls)
            if sp and sp.group(1):   # round 7: decoder social layer also for edge-less batches
                model.model.decoder.always_social = True
            if sp and sp.group(2):   # preferred-speed adapter; letters: m median, s x0.9, c no rescaling near others
                cls = _speed_class(cls)
                model._sp_patience = int(sp.group(3) or 0)
                model._sp_stat = "median" if "m" in sp.group(4) else "mean"
                model._sp_scale = 0.9 if "s" in sp.group(4) else 1.0
                model._sp_near = "c" in sp.group(4)
            if sp and sp.group(5):   # round 10: optional robot-only ORCA safety layer, trigger distance in cm
                cls = _robot_avoid_class(cls)
                model._ra_trigger = int(sp.group(6)) / 100.0
            model.__class__ = cls
            return model
        C.make_crowd, C._mf_wrapped = make_crowd, True


def _hist_class(cls):
    """D5's StreamCrowdModel with the round-6 longer-history features (baselines.history) passed to the graph,
    carried forward from each pedestrian's executed motion (reset when a pedestrian spawns)."""
    import torch
    from baselines import history as HI
    from baselines.stars_ma_batch import graph_batch_from_padded
    from baselines.stars_ma_graph import to_scene

    class HistStreamCrowd(cls):
        def _forecast_goal(self, batch, robot, robot_present):
            B, P = batch.ped_mask.shape
            frames = [self.robot_buffer[max(0, len(self.robot_buffer) - 1 - self.stride * (self.history - 1 - i))]
                      for i in range(self.history)] if self.robot_buffer else [robot.pos] * self.history
            extra_pos = torch.stack(frames, dim=1)
            extra_valid = (robot_present & torch.tensor(self.include_robot, device=robot_present.device))[:, None] \
                .expand(B, self.history).clone()
            xy, valid = self._history(extra_pos, extra_valid)
            N = xy.shape[1]
            # history state [B, N, HIST_DIM]: updated from the last 0.4 s of motion of every active pedestrian
            cur, act = xy[:, :, -1].float(), valid[..., -1]
            if getattr(self, "_h", None) is None or self._h.shape[:2] != (B, N):
                self._h, self._h_prev, self._h_act = torch.zeros((B, N, HI.HIST_DIM), device=cur.device), cur.clone(), act.clone()
            else:
                speed = torch.linalg.norm(cur - self._h_prev.to(cur.device), dim=-1) / HI.DT
                both = act & self._h_act.to(act.device)
                self._h = torch.where(both[..., None], HI.update(self._h, speed), torch.zeros_like(self._h))
                self._h_prev, self._h_act = cur.clone(), act.clone()
            goal = torch.cat([self.goal, batch.robot_goal[:, None]], 1)
            goal = torch.cat([goal, torch.ones_like(goal[..., :1])], -1)
            node_mask = valid[..., -1] & (valid.sum(-1) >= 2)
            out = xy[:, :, -1].clone()
            if not bool(node_mask.any()):
                return out[:, :P]
            dev = self.device
            order = torch.argsort((~node_mask).to(torch.int8), dim=1, stable=True).to(dev)
            take = lambda v: torch.gather(v.to(dev), 1, order.view(B, N, *([1] * (v.dim() - 2))).expand_as(v))
            packed = torch.gather(node_mask.to(dev), 1, order)
            refs = None
            if self.map_input:
                mid = batch.map_id if batch.map_id is not None else torch.full((B,), -1, dtype=torch.long)
                refs = torch.zeros((B, N, 4), dtype=torch.float64, device=dev)
                refs[..., 0] = mid.to(dev, torch.float64)[:, None]
                refs = take(refs)
            graph = graph_batch_from_padded(take(xy.float()), take(valid), packed, dt=self.dt_model, knn=self.knn,
                                            radius=self.radius, prediction_steps=self.model.prediction_steps,
                                            goal=take(goal.float()) if self.goal_input else None, map_ref=refs,
                                            hist=take(self._h.float()))
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                                 enabled=self.amp and dev.type == "cuda"):
                encoded = self.model.encode(graph)
                mu, logvar = self.model.decoder.prior_params(encoded["context"])
                e = take(self.eps.float())[graph.node_mask]
                z = (mu + torch.exp(0.5 * logvar) * e.to(mu.dtype))[None]
                local = self.model.decode(graph, encoded, z)[0].float()
            full = graph.to_padded(to_scene(local, graph.origin, graph.heading))
            unpacked = torch.zeros_like(full).scatter_(1, order[..., None, None].expand_as(full), full)
            out = torch.where(node_mask.to(dev)[..., None], unpacked[:, :, 0], out.to(dev))
            return out[:, :P].to(batch.ped_ref.device)

    return HistStreamCrowd


def _robot_avoid_class(cls):
    """Optional simulator safety layer (round 10; not part of STREAM): ORCA applied to pedestrian-robot pairs only.
    A model-driven pedestrian whose next model-rate position comes within ``_ra_trigger`` m (centre to centre) of the
    robot's constant-velocity position has its 0.4 s step re-planned by ORCA with the robot as the only neighbour
    (pedestrian radius 0.15 m as the soft filter, robot time horizon 2 s, 4 sub-steps); pedestrian-pedestrian
    interaction is untouched. Without a robot it does nothing."""
    import torch
    from simplenavsim.pedestrians.orca import OrcaParams, orca_velocities
    params = OrcaParams(max_neighbors=0, obstacles=False)

    class RobotAvoidStreamCrowd(cls):
        def step(self, state, batch, k, robot, robot_radius, robot_present):
            self._ra_radius = float(robot_radius)
            return super().step(state, batch, k, robot, robot_radius, robot_present)

        def _forecast(self, batch, robot, robot_present):
            target = super()._forecast(batch, robot, robot_present)
            if not self.buffer or not bool(robot_present.any()):
                return target
            dt = 0.4
            cur = self.buffer[-1][0].to(target.device).float()
            rpos = robot.pos.to(target.device).float()
            rvel = torch.stack([torch.cos(robot.pose[:, 2]), torch.sin(robot.pose[:, 2])], -1).to(target.device).float() \
                * robot.v.to(target.device).float()[:, None]
            driven = (self._model_driven > 0).to(target.device)
            hit = driven & robot_present.to(target.device)[:, None] & \
                (torch.linalg.norm(target - (rpos + rvel * dt)[:, None], dim=-1) < self._ra_trigger)
            if not bool(hit.any()):
                return target
            pos, pref = cur.double(), ((target - cur) / dt).double()
            vel = pref.clone()
            rad = torch.full(hit.shape, 0.15, dtype=torch.float64, device=pos.device)
            top = (torch.linalg.norm(pref, dim=-1) * 1.3).clamp(min=0.5)
            rp, rv = rpos.double(), rvel.double()
            for _ in range(4):
                vel = orca_velocities(pos, vel, pref, hit, rad, top, dt / 4, params, robot_pos=rp, robot_vel=rv,
                                      robot_radius=getattr(self, "_ra_radius", 0.3), robot_present=robot_present.to(pos.device))
                pos = pos + torch.where(hit[..., None], vel, pref) * (dt / 4)
                rp = rp + rv * (dt / 4)
            self._ra_fired = getattr(self, "_ra_fired", 0) + int(hit.sum())
            return torch.where(hit[..., None], pos.to(target.dtype), target)

    return RobotAvoidStreamCrowd


def _speed_class(cls):
    import torch
    import importlib.util   # this worktree's adapter (D5's src comes first on sys.path)
    spec = importlib.util.spec_from_file_location("mf_speed_adapter", HERE / "src/simplenavsim/realism/speed_adapter.py")
    SA = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SA)

    class SpeedStreamCrowd(cls):
        def _forecast(self, batch, robot, robot_present):
            target = super()._forecast(batch, robot, robot_present)
            if not self.buffer:
                return target
            cur = self.buffer[-1][0].to(target.device).double()
            if getattr(self, "_sp_prev", None) is None or self._sp_prev.shape != cur.shape:
                self._sp_samples = []
            else:   # walking speed over the last re-forecast interval (reference steps during warm-up count too)
                ok = self.buffer[-1][1].cpu() & self._sp_act
                sp = torch.linalg.norm((cur - self._sp_prev).cpu(), dim=-1) / SA.DT
                w = ok & (sp > SA.WALK) & (sp < 3.0)
                self._sp_samples.append(torch.where(w, sp, torch.full_like(sp, float("nan"))))
            self._sp_prev, self._sp_act = cur.clone(), self.buffer[-1][1].cpu().clone()
            if self._sp_samples:
                x = torch.stack(self._sp_samples, -1)
                v = torch.nanmedian(x, -1).values if getattr(self, "_sp_stat", "mean") == "median" else torch.nanmean(x, -1)
                pref = torch.nan_to_num(v, nan=0.0) * getattr(self, "_sp_scale", 1.0)
            else:
                pref = torch.zeros(cur.shape[:2], dtype=torch.float64)
            driven = (self._model_driven > 0) & ~self.stationary
            if getattr(self, "_sp_slow", None) is None or self._sp_slow.shape != cur.shape[:2]:
                self._sp_slow = torch.zeros(cur.shape[:2], dtype=torch.long)
            near = SA.near_others(cur, self.buffer[-1][1].to(cur.device)) if getattr(self, "_sp_near", False) else None
            new, _ = SA.adapt(cur, target.double(), self.goal.double().to(target.device), pref.to(target.device),
                              driven.to(target.device), slow=self._sp_slow, patience=self._sp_patience, near=near)
            return new.to(target.dtype)

    return SpeedStreamCrowd


def model_name(run: str, k) -> str:
    """``<stem>`` -> ck_<stem>_s<k>; ``sp[N]:<stem>`` -> cksp[N]_<stem>_s<k> (adapter, patience N)."""
    m = re.match(r"(fx)?(sp\d*[msc]*)?(ra\d+)?:", run)
    return (f"ck{m.group(1) or ''}{m.group(2) or ''}{m.group(3) or ''}_{run[m.end():]}" if m and m.end() > 1
            else f"ck_{run}") + f"_s{k}"


def link_d5():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("scenes_recorded.npz", "recorded__replay__s0.npz"):
        if not (OUT / name).exists():
            (OUT / name).symlink_to(D5_OUT / name)
    for k in SEEDS:
        for r in (0, 1, 2):
            dst = OUT / f"recorded__ck_ep_rft_tsg_s{k}__s{r}.npz"
            if not dst.exists():
                dst.symlink_to(D5_OUT / f"recorded__stream_s{k}__s{r}.npz")


def cmd_sim(args):
    link_d5()
    stems = args.runs.split(",")
    register(stems)
    models = [model_name(s, k) for s in stems for k in args.train_seeds.split(",")]
    L.cmd_sim(argparse.Namespace(mode="recorded", models=",".join(models), seeds=args.seeds, device="auto"))


def cmd_stats(args):
    link_d5()
    L.cmd_stats(argparse.Namespace(workers=args.workers))


METRICS = {"stalled": ("minutes", 100), "speed_mean": ("minutes", 1), "w1_speed": ("minutes", 1), "w1_nn": ("minutes", 1),
           "overlap_030": ("minutes", 100), "frozen_pct": ("episodes", 1), "stall_mean": ("episodes", 1),
           "dwell_median": ("episodes", 1)}


def tables():
    mins = pd.read_csv(OUT / "stats/minutes.csv.gz")
    eps = pd.read_csv(OUT / "stats/episodes.csv.gz")
    eps["frozen_pct"] = 100 * eps.frozen / eps.walkers.clip(lower=1)
    per = {"minutes": mins.groupby(["model", "seed", "recording", "window"]).mean(numeric_only=True).reset_index(),
           "episodes": eps}
    return per


def cmd_compare(args):
    per = tables()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    # levels
    for stem in sorted({m.rsplit("_s", 1)[0] for m in per["episodes"].model if m.startswith("ck")} | {"real"}):
        for metric, (tab, sc) in METRICS.items():
            f = per[tab]
            g = f[f.model == "real"] if stem == "real" else f[f.model.str.match(f"{stem}_s\\d$")]
            if g.empty or metric not in g:
                continue
            est, lo, hi = L.cluster_boot(g.assign(v=g[metric] * sc), "v")
            rows.append({"kind": "level", "a": re.sub(r"^ck((?:fx)?(?:sp\d*[msc]*)?(?:ra\d+)?)_", r"\1:", stem).removeprefix(":"), "b": "", "seed": "pooled", "metric": metric,
                         "value": est, "ci_low": lo, "ci_high": hi})
    for pair in [p for p in args.pairs.split(",") if p]:
        a, b = split_pair(pair)
        for k in SEEDS:
            for metric, (tab, sc) in METRICS.items():
                f = per[tab]
                fa, fb = f[f.model == model_name(a, k)], f[f.model == model_name(b, k)]
                if fa.empty or fb.empty:
                    continue
                est, lo, hi = L.paired_boot(fa.assign(v=fa[metric] * sc), fb.assign(v=fb[metric] * sc), "v")
                rows.append({"kind": "paired", "a": a, "b": b, "seed": k, "metric": metric, "value": est,
                             "ci_low": lo, "ci_high": hi})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{args.name}.csv", index=False)
    lines = ["| row | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for a, g in df[df.kind == "level"].groupby("a", sort=False):
        g = g.set_index("metric")
        lines.append(f"| {a} | " + " | ".join(f"{g.loc[m, 'value']:.3g} [{g.loc[m, 'ci_low']:.3g}, {g.loc[m, 'ci_high']:.3g}]"
                                              if m in g.index else "" for m in METRICS) + " |")
    lines += ["", "| a - b | metric | seed 1 | seed 2 | seed 3 | claim |", "|---|---|---|---|---|---|"]
    for (a, b, m), g in df[df.kind == "paired"].groupby(["a", "b", "metric"], sort=False):
        cells = [f"{r.value:+.3g} [{r.ci_low:+.3g}, {r.ci_high:+.3g}]" for r in g.sort_values("seed").itertuples()]
        claim = "n/a" if len(g) < 3 else "yes (+)" if (g.ci_low > 0).all() else "yes (-)" if (g.ci_high < 0).all() else "no"
        lines.append(f"| {a} - {b} | {m} | " + " | ".join(cells + [""] * (3 - len(cells))) + f" | {claim} |")
    (RESULTS / f"{args.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def split_pair(pair: str):
    """``a:b`` where a / b may carry the ``sp:`` prefix (e.g. ``sp:x:x``)."""
    t, out = pair.split(":"), []
    while t:
        x = t.pop(0)
        out.append(f"{x}:{t.pop(0)}" if re.fullmatch(r"(fx)?(sp\d*[msc]*)?(ra\d+)?", x) and x else x)
    a, b = out
    return a, b


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["sim", "stats", "compare"])
    p.add_argument("--runs", default="")
    p.add_argument("--train-seeds", default="1,2,3")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--pairs", default="")
    p.add_argument("--name", default="long")
    args = p.parse_args(argv)
    {"sim": cmd_sim, "stats": cmd_stats, "compare": cmd_compare}[args.stage](args)


if __name__ == "__main__":
    main()
