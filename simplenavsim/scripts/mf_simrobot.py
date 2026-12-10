"""Blind-robot yielding test (copied from D9, branch thor-magni ``simplenavsim/scripts/thor_simrobot.py`` at e64fd68, for
results/model_fixes_2026-12-07 round 9; only the output dir and the model-prefix filter changed).

Do robot-aware crowd models over-yield to SimpleNavSim's 0.3 m robot? (results/thor_magni_2026-12-09, follow-up 6)

D5's robot smoke setup (``long_episodes.py robot``, imported unchanged through ``mf_long``): 60 s episodes on the
recorded STEPS atrium windows (2 per window), the v4 CMA-ES planner (``cmaes_stream_s0``) driving the SimpleNavSim
robot (radius from ``policy_matrix.common.base_config``) across the atrium, robot-aware entry on. Crowd models
``ck_<stem>_s<k>`` (any checkpoint; ``cksp10_`` = + D7's delayed preferred-speed adapter).

Per model / training seed, from the 0.1 s rollout (model-driven pedestrians only, i.e. after their warm-up):

* robot outcomes: success, collision, pedestrian collision, timeout, time to goal;
* encounters: pedestrians that come within ``ENCOUNTER`` m of the robot centre; per encounter the minimum centre
  distance (mean and quantiles), and the share below ``CONTACT`` (0.25 m pedestrian + 0.3 m robot) and below 1.0 m;
* yielding: pedestrian speed within ``NEAR`` m of the robot divided by the same pedestrians' speed farther away.

    python simplenavsim/scripts/thor_simrobot.py sim --models ck_ep_rft_tsg_s1,ck_thor_rfmix_f100_s1 --name s1
    python simplenavsim/scripts/thor_simrobot.py stats
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.argv, _argv = sys.argv[:1], sys.argv          # mf_long parses nothing at import; keep ours
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mf_long as MF  # noqa: E402  (D5's long_episodes as MF.L, crowds as MF.C; registers ck_ models)
sys.argv = _argv

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

L, C = MF.L, MF.C
OUT = MF.HERE / "results/model_fixes_2026-12-07/simrobot"
ENCOUNTER, NEAR, CONTACT = 2.0, 1.5, 0.55


class BlindPolicy:
    """A robot that ignores pedestrians: heads for its goal at ``speed`` (slowing to turn), so any clearance comes from
    the pedestrians' yielding. The episode ends at the first contact (SimpleNavSim rule), so the contact rate measures
    how often the crowd fails to yield."""

    name = "blind"
    parameters = ()
    parameter_names: list = []

    def __init__(self, speed: float = 0.8, w_max: float = 1.5):
        self.speed, self.w_max, self.last_info = speed, w_max, {}

    def reset(self, batch_size: int) -> None:
        self.last_info = {}

    def parameter_tensor(self, values, batch, device="cpu"):
        return torch.zeros((batch, 0), device=device)

    def act(self, obs, params):
        d = obs.goal - obs.robot_pose[:, :2]
        err = torch.atan2(d[:, 1], d[:, 0]) - obs.robot_pose[:, 2]
        err = torch.atan2(torch.sin(err), torch.cos(err))
        w = (2.0 * err).clamp(-self.w_max, self.w_max)
        v = self.speed * torch.cos(err).clamp(min=0.0)
        return torch.stack([v, w], -1)


def encounter_rows(run, model_name: str, robot_radius: float) -> list[dict]:
    pos = run.ped_pos.cpu().numpy()                       # [B, P, T, 2]
    act = run.ped_active.cpu().numpy()                    # [B, P, T]
    rob = run.robot_pose[..., :2].cpu().numpy()           # [B, T, 2]
    B, P, T, _ = pos.shape
    d = np.linalg.norm(pos - rob[:, None], axis=-1)       # [B, P, T]
    d = np.where(act, d, np.inf)
    sp = np.full((B, P, T), np.nan)
    sp[..., 1:] = np.linalg.norm(np.diff(pos, axis=2), axis=-1) / run.dt
    sp[~(act & np.concatenate([np.zeros((B, P, 1), bool), act[..., :-1]], -1))] = np.nan
    rows = []
    for b in range(B):
        e = int(run.end_step[b]) + 1
        for p in range(P):
            dm = d[b, p, :e]
            if not np.isfinite(dm).any() or np.nanmin(dm) >= ENCOUNTER:
                continue
            s = sp[b, p, :e]
            near, far = (dm < NEAR) & np.isfinite(s), (dm >= NEAR + 1.0) & np.isfinite(dm) & np.isfinite(s)
            rows.append({"model": model_name, "episode": b, "ped": p, "min_dist": float(np.nanmin(dm)),
                         "speed_near": float(np.mean(s[near])) if near.any() else np.nan,
                         "speed_far": float(np.mean(s[far])) if far.any() else np.nan})
    return rows


def cmd_sim(args):
    from simplenavsim.policy_matrix import common as PM
    from simplenavsim.core.metrics import all_metrics
    from simplenavsim.environments.lightweight.env import LightweightEnv
    stems = sorted({m.split("_", 1)[1].rsplit("_s", 1)[0] for m in args.models.split(",") if m.startswith("ck")})
    MF.register(stems + [f"sp10:{s}" for s in stems])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PM.base_config()
    sc = L.robot_scenes(args.per_window)
    batch = L.collate(sc, device)
    rows, enc = [], []
    for name in args.models.split(","):
        model = C.make_crowd(name, device, seed=0, robot_aware=True)
        env = LightweightEnv(model, *L._robot_sim(config))
        if args.policy == "blind":
            policy, values = BlindPolicy(args.speed), {}
        else:
            policy = PM.controller_for(env, config, device)
            _, values = PM.build_policy(args.policy, policy, [], device)
        t = time.time()
        run = L.rollout(env, batch, policy, policy.parameter_tensor([values] * batch.size, batch.size, device))
        m = all_metrics(run, None, batch, env.robot.radius, env.robot.max_speed, env.sim.goal_tolerance)
        row = {"model": name, "episodes": batch.size, "robot_radius": env.robot.radius, "seconds": time.time() - t}
        for k in ("success", "collision", "timeout", "path_efficiency"):
            row[k] = float(m[k].float().mean())
        row["ped_collision"] = float(run.ped_collision.float().mean())
        row["end_time_s"] = float((run.end_step.float() * run.dt).mean())
        att = L.collision_attribution(run, model)   # D5: is the hit pedestrian still on its recorded warm-up?
        row["ped_collisions_n"] = len(att)
        row["warmup_collisions_n"] = sum(a["warmup"] for a in att)
        row["collision_ped_age_median_s"] = float(np.median([a["age_s"] for a in att])) if att else np.nan
        label = args.policy if args.policy != "blind" or args.speed == 0.8 else f"blind{args.speed}"
        row["policy"] = label
        rows.append(row)
        enc += [{**e, "policy": label} for e in encounter_rows(run, name, env.robot.radius)]
        print(row, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"robot_{args.name}.csv", index=False)
    pd.DataFrame(enc).to_csv(OUT / f"encounters_{args.name}.csv.gz", index=False)


def boot(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (reps, len(x))).mean(1)
    return float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def cmd_stats(args):
    rob = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("robot_*.csv")) if "stats" not in p.name])
    enc = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("encounters_*.csv.gz"))])
    enc["contact"] = (enc.min_dist < CONTACT).astype(float)
    enc["under1"] = (enc.min_dist < 1.0).astype(float)
    enc["yield_ratio"] = enc.speed_near / enc.speed_far
    enc["policy"] = enc.get("policy", "cmaes_stream_s0")
    rob["policy"] = rob.get("policy", "cmaes_stream_s0")
    enc["policy"] = enc.policy.fillna("cmaes_stream_s0")
    rob["policy"] = rob.policy.fillna("cmaes_stream_s0")
    enc["family"] = enc.policy + ":" + enc.model.str.replace(r"_s\d$", "", regex=True)
    rob["family"] = rob.policy + ":" + rob.model.str.replace(r"_s\d$", "", regex=True)
    enc["model"] = enc.policy + ":" + enc.model
    rob["model"] = rob.policy + ":" + rob.model
    out = []
    for (fam, model), g in list(enc.groupby(["family", "model"])) + [((f, f), g) for f, g in enc.groupby("family")]:
        r = {"family": fam, "model": model, "encounters": len(g)}
        for k in ("min_dist", "contact", "under1", "yield_ratio"):
            r[k], r[k + "_lo"], r[k + "_hi"] = boot(g[k])
        r["min_dist_q10"], r["min_dist_q50"] = float(g.min_dist.quantile(.1)), float(g.min_dist.median())
        rr = rob[rob.model == model] if model != fam else rob[rob.family == fam]
        for k in ("success", "collision", "ped_collision", "timeout", "end_time_s"):
            r[k] = float(rr[k].mean())
        out.append(r)
    df = pd.DataFrame(out).sort_values(["family", "model"])
    df.to_csv(OUT / "stats.csv", index=False)
    pooled = df[df.family == df.model]
    cols = ["family", "encounters", "min_dist", "min_dist_q10", "min_dist_q50", "contact", "under1", "yield_ratio",
            "success", "collision", "ped_collision", "end_time_s"]
    print(pooled[cols].round(3).to_string(index=False))
    t = pooled[cols].round(3)
    (OUT / "stats.md").write_text("| " + " | ".join(cols) + " |\n" + "|---" * len(cols) + "|\n"
                                  + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["sim", "stats"])
    p.add_argument("--models", default="")
    p.add_argument("--policy", default="cmaes_stream_s0", help="a policy_matrix label, or 'blind' (BlindPolicy)")
    p.add_argument("--speed", type=float, default=0.8, help="blind robot speed (m/s)")
    p.add_argument("--per-window", type=int, default=2)
    p.add_argument("--name", default="run")
    args = p.parse_args()
    {"sim": cmd_sim, "stats": cmd_stats}[args.stage](args)


if __name__ == "__main__":
    main()
