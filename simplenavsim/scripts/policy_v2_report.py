#!/usr/bin/env python3
"""policy-v2 report (2026-12-07): PPO and CMA-ES rows, harder scenes, recorded-crowd subset, ranking agreement.

    python simplenavsim/scripts/policy_v2_report.py            # writes docs/results/policy_v2_2026-12-07/{tables,paired,ranking}.md + summary.json

Inputs: per-scene evaluation pickles of three scene sets (``common.EVAL_SETS``):
  base  the original 270 test scenes (checkpoints/policy_matrix/eval/<crowd>/<policy>.pkl, unchanged)
  hard  4 harder kinds x 40 (checkpoints/policy_v2/eval_hard/<crowd>/<policy>.pkl)
  rec   60 more recorded STEPS test scenes (checkpoints/policy_v2/eval_rec/...)
A compact per-scene cache is kept in checkpoints/policy_v2/metrics_cache.pkl (delete it to re-read the pickles).

Aggregation (the audit's five_crowd convention extended to six crowds): for a policy seed and scene, the NaN-aware
mean over the row's held-out crowds, then the mean over seeds x scenes. Held-out = every crowd except the training
crowd's family (STREAM† and goal-free STREAM are one family: a row trained in either is never scored in either).
Paired comparisons use the crowds held out for both rows; per scene the 3 seeds then the crowds are averaged; 95%
percentile bootstrap over scenes (10,000 resamples). Time counts successes only; SEAN path efficiency counts
SEAN-completed episodes only.

Ranking agreement: every policy seed is one policy. Reference ranking = Replay on all recorded STEPS scenes
(base recorded 30 + rec 60 + hard recorded_dense 40 = 130). Kendall tau-b and Spearman rho between the reference
and each crowd's ranking; 95% CI from 2,000 bootstrap resamples of scene names (joint across crowds, so a crowd
evaluated on the same scenes is resampled paired). Noise ceiling: split-half agreement of the reference with itself.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

from simplenavsim.policy_matrix import common as C
from simplenavsim.policy_matrix.report import load_sean_metrics, sean_for

# PV2_ROUND=v2b (D3b, 2026-12-10): two more crowds (STREAM-rf+sp10, STREAM-rfmix-ro30+sp10, both always_social),
# CMA-ES hard-mix rows trained in them, output docs/results/policy_v2b_2026-12-10. All STREAM crowds are one family.
ROUND = os.environ.get("PV2_ROUND", "v2")
OUT_DIR = C.ROOT / ("docs/results/policy_v2_2026-12-07" if ROUND == "v2" else "docs/results/policy_v2b_2026-12-10")
CACHE = C.V2_OUT / "metrics_cache.pkl"
OLD_SIMS = ("replay", "social_force", "orca", "socialvae", "stream", "stream_nogoal")
SIMS = OLD_SIMS + (() if ROUND == "v2" else ("stream_rf", "stream_ro30"))
NAMES = {"replay": "Replay", "social_force": "SFM", "orca": "ORCA", "socialvae": "SocialVAE", "stream": "STREAM†",
         "stream_nogoal": "STREAM goal-free", "stream_rf": "STREAM-rf+sp10", "stream_ro30": "STREAM-ro30+sp10"}
TRAIN_OF = {"cmaes": OLD_SIMS, "ppo": OLD_SIMS, "cmaeshard": SIMS}
FAMILY = {s: ("stream" if s.startswith("stream") else s) for s in SIMS}
SETS = ("base", "hard", "rec")
REFS = ("default", "v4", "random_s0", "random_s1", "random_s2")
KEYS = ("objective", "success", "collision", "timeout", "time_to_goal", "SPL", "personal_violation_rate",
        "intimate_violation_rate", "disruption_local")
KIND_NAMES = {"crossing": "Crossing", "head_on": "Head-on", "overtaking": "Overtaking", "following": "Following",
              "group_toward": "Oncoming group", "narrow_passage": "Narrow passage", "stationary_group": "Standing group",
              "dense_flow": "Two-way corridor", "recorded": "Recorded STEPS", "dense_flow_hi": "Corridor 2-3x",
              "dense_crossing": "Dense crossing", "bottleneck_flow": "Bottleneck flow",
              "recorded_dense": "Recorded STEPS, densest"}
# (key, label, scale, digits, subset, lower_is_better)
SHOW = [("success", "Success %", 100, 1, "all"), ("collision", "Collision %", 100, 2, "all"),
        ("timeout", "Timeout %", 100, 2, "all"), ("time_to_goal", "Time to goal s (successes)", 1, 2, "success"),
        ("sean_path_efficiency", "Path efficiency (SEAN completed; lower is better)", 1, 3, "completed"),
        ("SPL", "SPL", 1, 3, "all"), ("personal_violation_rate", "Personal-zone rate (< 1.2 m)", 1, 3, "all"),
        ("disruption_local", "Disruption D (m)", 1, 3, "all"), ("objective", "Objective J", 1, 3, "all")]


def learners():
    out = ["cmaes", "ppo"]
    if all((C.OUT / "train" / f"cmaeshard_{s}_s{k}" / "DONE").exists() for s in TRAIN_OF["cmaeshard"] for k in C.SEEDS):
        out.append("cmaeshard")
    return out


def rows():
    """row -> (label, [policy labels], training crowd or None)."""
    out = {"v4": ("Old v4 (reference, no training here)", ["v4"], None),
           "default": ("Default weights", ["default"], None),
           "random": ("Random weights (CMA-ES starts)", [f"random_s{s}" for s in C.SEEDS], None)}
    lname = {"cmaes": "CMA-ES", "ppo": "PPO-subgoal", "cmaeshard": "CMA-ES (hard training)"}
    for l in learners():
        for s in TRAIN_OF[l]:
            out[f"{l}_{s}"] = (f"{lname[l]}, {NAMES[s]}", [f"{l}_{s}_s{k}" for k in C.SEEDS], s)
    return out


# ----------------------------------------------------------------------------- data


def load():
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    sean_fn, _ = load_sean_metrics()
    labels = [l for _, ls, _ in rows().values() for l in ls]
    changed = False
    for st in SETS:
        for sim in SIMS:
            d = C.eval_dir(st) / sim
            if not (d / "_scenes.pkl").exists():
                continue
            scene = None
            for lab in labels:
                f = d / f"{lab}.pkl"
                key = (st, sim, lab)
                if not f.exists() or (key in cache and cache[key]["mtime"] == f.stat().st_mtime):
                    continue
                scene = scene or pickle.loads((d / "_scenes.pkl").read_bytes())
                res = pickle.loads(f.read_bytes())
                m = {k: np.asarray(res["metrics"][k], float) for k in KEYS}
                sean = sean_for(res, scene, sean_fn)
                m["completed"] = np.asarray(sean["completed"], float)
                m["sean_path_efficiency"] = np.asarray(sean["sean_path_efficiency"], float)
                cache[key] = {"mtime": f.stat().st_mtime, "names": list(res["names"]), "kinds": list(res["kinds"]),
                              "m": m}
                changed = True
                print("read", key, file=sys.stderr, flush=True)
    if changed:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_bytes(pickle.dumps(cache))
    return cache


class Data:
    """Scene-aligned arrays across sets: value(sim, label, key) -> [N] over the union of scene names."""

    def __init__(self, cache):
        self.cache = cache
        self.names, self.kinds, self.set_of = [], [], []
        for st in SETS:
            any_key = next((k for k in cache if k[0] == st), None)
            if any_key is None:
                continue
            self.names += cache[any_key]["names"]
            self.kinds += cache[any_key]["kinds"]
            self.set_of += [st] * len(cache[any_key]["names"])
        self.kinds, self.set_of = np.array(self.kinds), np.array(self.set_of)
        self.index = {n: i for i, n in enumerate(self.names)}

    def has(self, sim, lab):
        return all((st, sim, lab) in self.cache for st in SETS if (self.set_of == st).any())

    def value(self, sim, lab, key, subset="all"):
        v = np.full(len(self.names), np.nan)
        for st in SETS:
            c = self.cache.get((st, sim, lab))
            if c is None:
                continue
            idx = [self.index[n] for n in c["names"]]
            x = c["m"][key].copy()
            if subset == "success":
                x[c["m"]["success"] < 1] = np.nan
            if subset == "completed":
                x[c["m"]["completed"] < 1] = np.nan
            v[idx] = x
        return v


def heldout(sim_train):
    return [s for s in SIMS if sim_train is None or FAMILY[s] != FAMILY[sim_train]]


def row_scene(data, labels, crowds, key, subset, mask):
    """[seeds, scenes]: per seed and scene the NaN-aware mean over ``crowds``."""
    with np.errstate(all="ignore"):
        return np.stack([np.nanmean(np.stack([data.value(c, l, key, subset)[mask] for c in crowds]), 0)
                         for l in labels])


def nanmean(x):
    with np.errstate(all="ignore"):
        return float(np.nanmean(x))


def pboot(d, reps=10000, seed=0):
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    st = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    lo, hi = np.percentile(st, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), len(d)


def fmt_ci(m, lo, hi, scale, digits):
    s = f"{m * scale:+.{digits}f} [{lo * scale:+.{digits}f}, {hi * scale:+.{digits}f}]"
    return f"**{s}**" if lo > 0 or hi < 0 else s


# ----------------------------------------------------------------------------- tables


def subsets(data):
    rec = np.isin(data.kinds, ["recorded", "recorded_dense"])
    return {"base": data.set_of == "base", "hard": data.set_of == "hard",
            "recorded": rec, "base+hard": np.isin(data.set_of, ["base", "hard"])}


SUBSET_TEXT = {"base": "original 270 test scenes", "hard": "160 hard scenes (4 kinds x 40)",
               "recorded": "130 recorded STEPS scenes (base 30 + rec 60 + recorded_dense 40)",
               "base+hard": "all 430 base + hard scenes"}


def complete(data, labels):
    return all(data.has(c, l) for c in SIMS for l in labels)


def heldout_tables(data, summary):
    lines = []
    R = rows()
    for sub, mask in subsets(data).items():
        lines += [f"## Held-out summary: {SUBSET_TEXT[sub]}", "",
                  "Per policy seed and scene: mean over the row's held-out crowds (all six crowds except its own "
                  "training family), then mean over 3 seeds x scenes. References: mean over all six crowds.", "",
                  "| Trained in | " + " | ".join(lab for _, lab, *_ in SHOW) + " |", "|" + " --- |" * (len(SHOW) + 1)]
        for r, (desc, labels, tr) in R.items():
            if not complete(data, labels):
                lines.append(f"| {desc} | " + " | ".join("—" for _ in SHOW) + " |")
                continue
            cells = []
            for key, _, scale, digits, subset in SHOW:
                v = nanmean(row_scene(data, labels, heldout(tr), key, subset, mask))
                summary.setdefault("heldout", {}).setdefault(sub, {}).setdefault(r, {})[key] = v
                cells.append(f"{v * scale:.{digits}f}")
            lines.append(f"| {desc} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def matrix_tables(data, summary):
    lines = []
    R = rows()
    for sub in ("base", "hard", "recorded"):
        mask = subsets(data)[sub]
        for key, label, scale, digits, subset in SHOW:
            if key not in ("success", "collision", "time_to_goal", "objective"):
                continue
            lines += [f"### {label}: {SUBSET_TEXT[sub]}", "",
                      "| Trained in ↓ / evaluated in → | " + " | ".join(NAMES[s] for s in SIMS) + " | held-out |",
                      "|" + " --- |" * (len(SIMS) + 2)]
            for r, (desc, labels, tr) in R.items():
                cells = []
                for c in SIMS:
                    if not all(data.has(c, l) for l in labels):
                        cells.append("—")
                        continue
                    v = nanmean(np.stack([data.value(c, l, key, subset)[mask] for l in labels]))
                    summary.setdefault("matrix", {}).setdefault(sub, {}).setdefault(r, {}).setdefault(c, {})[key] = v
                    cell = f"{v * scale:.{digits}f}"
                    cells.append(f"**{cell}**" if tr is not None and FAMILY[c] == FAMILY[tr] and c == tr else cell)
                ho = summary.get("heldout", {}).get(sub, {}).get(r, {}).get(key)
                cells.append("—" if ho is None else f"{ho * scale:.{digits}f}")
                lines.append(f"| {desc} | " + " | ".join(cells) + " |")
            lines.append("")
    return lines


def kind_tables(data):
    """Held-out success / collision / time / J per scene kind (CMA-ES and PPO rows + v4)."""
    lines = []
    R = rows()
    kinds = list(dict.fromkeys(data.kinds))
    for key, label, scale, digits, subset in SHOW:
        if key not in ("success", "collision", "time_to_goal", "objective"):
            continue
        lines += [f"### {label} per scene kind (held-out crowds)", "",
                  "| Trained in | " + " | ".join(KIND_NAMES[k] for k in kinds) + " |", "|" + " --- |" * (len(kinds) + 1)]
        for r, (desc, labels, tr) in R.items():
            if r.startswith("random") or r == "default" or not complete(data, labels):
                continue
            cells = []
            for k in kinds:
                v = nanmean(row_scene(data, labels, heldout(tr), key, subset, data.kinds == k))
                cells.append(f"{v * scale:.{digits}f}")
            lines.append(f"| {desc} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


PAIR_KEYS = [("success", "Success Δ pt", 100, 1, "all"), ("collision", "Collision Δ pt", 100, 2, "all"),
             ("time_to_goal", "Time Δ s", 1, 2, "success"),
             ("sean_path_efficiency", "Path eff. Δ", 1, 3, "completed"), ("objective", "J Δ", 1, 3, "all")]


def ref_rows():
    out = [(l, f"{l}_stream") for l in learners()]
    if ROUND != "v2" and "cmaeshard" in learners():
        out += [("cmaeshard", "cmaeshard_stream_rf"), ("cmaeshard", "cmaeshard_stream_ro30")]
    return out


def paired_tables(data, summary):
    lines = []
    R = rows()
    for learner, ref in ref_rows():
        if not complete(data, R[ref][1]):
            continue
        for sub, mask in subsets(data).items():
            lines += [f"### {R[ref][0]} minus the other {learner.upper()} rows: {SUBSET_TEXT[sub]}", "",
                      "Crowds held out for both rows; per scene the mean over 3 seeds, then over those crowds; "
                      "95% bootstrap CI over scenes. Bold = CI excludes 0.", "",
                      "| vs (crowds) | " + " | ".join(l for _, l, *_ in PAIR_KEYS) + " |", "|" + " --- |" * (len(PAIR_KEYS) + 1)]
            others = [f"{learner}_{s}" for s in SIMS if f"{learner}_{s}" != ref and f"{learner}_{s}" in R] + ["v4"]
            for o in others:
                if not complete(data, R[o][1]):
                    continue
                crowds = [c for c in heldout("stream") if R[o][2] is None or FAMILY[c] != FAMILY[R[o][2]]]
                cells = []
                for key, _, scale, digits, subset in PAIR_KEYS:
                    with np.errstate(all="ignore"):
                        a = np.nanmean(row_scene(data, R[ref][1], crowds, key, subset, mask), 0)
                        b = np.nanmean(row_scene(data, R[o][1], crowds, key, subset, mask), 0)
                    m, lo, hi, n = pboot(a - b)
                    summary.setdefault("paired", {}).setdefault(sub, {}).setdefault(f"{ref}-{o}", {})[key] = \
                        {"mean": m, "lo": lo, "hi": hi, "n": n, "crowds": crowds, "ref": nanmean(a), "other": nanmean(b)}
                    cells.append(fmt_ci(m, lo, hi, scale, digits))
                lines.append(f"| {R[o][0]} ({', '.join(NAMES[c] for c in crowds)}) | " + " | ".join(cells) + " |")
            lines.append("")
    # the reference evaluation: Replay on the recorded scenes only (non-reactive, closest to real crowds)
    rec = subsets(data)["recorded"]
    for learner, ref in ref_rows():
        if not complete(data, R[ref][1]):
            continue
        lines += [f"### {R[ref][0]} minus other rows, evaluated in Replay on the 130 recorded scenes", "",
                  "Replay is the training crowd of the Replay rows (not held out for them). Bold = CI excludes 0.", "",
                  "| vs | " + " | ".join(l for _, l, *_ in PAIR_KEYS) + " |", "|" + " --- |" * (len(PAIR_KEYS) + 1)]
        for o in [f"{l}_{s}" for l in learners() for s in SIMS if f"{l}_{s}" != ref and f"{l}_{s}" in R] + ["v4"]:
            if not complete(data, R[o][1]):
                continue
            cells = []
            for key, _, scale, digits, subset in PAIR_KEYS:
                with np.errstate(all="ignore"):
                    a = np.nanmean(row_scene(data, R[ref][1], ["replay"], key, subset, rec), 0)
                    b = np.nanmean(row_scene(data, R[o][1], ["replay"], key, subset, rec), 0)
                m, lo, hi, _ = pboot(a - b)
                summary.setdefault("paired_replay_recorded", {}).setdefault(f"{ref}-{o}", {})[key] = \
                    {"mean": m, "lo": lo, "hi": hi, "ref": nanmean(a), "other": nanmean(b)}
                cells.append(fmt_ci(m, lo, hi, scale, digits))
            lines.append(f"| {R[o][0]} | " + " | ".join(cells) + " |")
        lines.append("")
    # learner comparison: CMA-ES minus PPO trained in the same crowd
    pairs = [("cmaes", "ppo", "CMA-ES minus PPO-subgoal")]
    if "cmaeshard" in learners():
        pairs.append(("cmaeshard", "cmaes", "CMA-ES hard-trained minus CMA-ES base-trained"))
    for (la, lb, title), sub in [(p, s) for p in pairs for s in ("base", "hard", "recorded")]:
        mask = subsets(data)[sub]
        lines += [f"### {title}, same training crowd: {SUBSET_TEXT[sub]}", "",
                  "| Trained in (held-out crowds) | " + " | ".join(l for _, l, *_ in PAIR_KEYS) + " |",
                  "|" + " --- |" * (len(PAIR_KEYS) + 1)]
        for s in SIMS:
            if f"{la}_{s}" not in R or f"{lb}_{s}" not in R:
                continue
            a_l, b_l = R[f"{la}_{s}"][1], R[f"{lb}_{s}"][1]
            if not (complete(data, a_l) and complete(data, b_l)):
                continue
            cells = []
            for key, _, scale, digits, subset in PAIR_KEYS:
                with np.errstate(all="ignore"):
                    a = np.nanmean(row_scene(data, a_l, heldout(s), key, subset, mask), 0)
                    b = np.nanmean(row_scene(data, b_l, heldout(s), key, subset, mask), 0)
                m, lo, hi, _ = pboot(a - b)
                cells.append(fmt_ci(m, lo, hi, scale, digits))
            lines.append(f"| {NAMES[s]} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


# ----------------------------------------------------------------------------- ranking agreement


RANK_KEYS = [("objective", "J"), ("task", "SPL − 2·collision (no disruption term)"), ("success", "success"),
             ("collision", "collision (lower better)"), ("time_to_goal", "time to goal (successes; lower better)")]


def policy_matrix_values(data, policies, sim, key):
    """[policies, scenes]."""
    if key == "task":
        return np.stack([data.value(sim, p, "SPL") - 2 * data.value(sim, p, "collision") for p in policies])
    subset = "success" if key == "time_to_goal" else "all"
    return np.stack([data.value(sim, p, key, subset) for p in policies])


def tau_rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return kendalltau(a[ok], b[ok]).statistic, spearmanr(a[ok], b[ok]).statistic


def ranking(data, summary, reps=2000):
    R = rows()
    trained = [l for r, (_, ls, tr) in R.items() if tr is not None and not r.startswith("cmaeshard") for l in ls]
    sets_of_policies = {"38 policies (36 trained seeds + v4 + default)": trained + ["v4", "default"],
                        "18 CMA-ES policies": [l for l in trained if l.startswith("cmaes_")],
                        "18 PPO-subgoal policies": [l for l in trained if l.startswith("ppo_")]}
    if "cmaeshard" in learners():
        hard = [l for r, (_, ls, tr) in R.items() if r.startswith("cmaeshard") for l in ls]
        both = [l for l in trained if l.startswith("cmaes_")] + hard
        sets_of_policies[f"{len(both)} CMA-ES policies (base- and hard-trained)"] = both
        if ROUND != "v2":
            sets_of_policies[f"{len(hard)} hard-trained CMA-ES policies"] = hard
    sub = subsets(data)
    rec = sub["recorded"]
    proc = ~rec & sub["base+hard"]
    variants = {"all scenes": np.ones(len(data.names), bool), "procedural scenes only": proc,
                "recorded scenes only": rec}
    rng = np.random.default_rng(0)
    N = len(data.names)
    lines = []
    for pname, policies in sets_of_policies.items():
        if not all(data.has(c, p) for c in SIMS for p in policies):
            lines += [f"(skipped {pname}: incomplete)", ""]
            continue
        for key, klabel in RANK_KEYS:
            if key != "objective" and pname.startswith("18 PPO"):
                continue
            vals = {c: policy_matrix_values(data, policies, c, key) for c in SIMS}       # [P, N]
            sign = -1 if key in ("collision", "time_to_goal") else 1

            def score(c, mask, idx=None):
                v = vals[c][:, mask] if idx is None else vals[c][:, idx][:, mask[idx]]
                with np.errstate(all="ignore"):
                    return sign * np.nanmean(v, 1)

            ref = score("replay", rec)
            boots = [rng.integers(0, N, N) for _ in range(reps)]
            lines += [f"### Ranking by {klabel}: {pname}", "",
                      "Kendall tau-b / Spearman rho with the reference ranking (Replay, 130 recorded STEPS scenes); "
                      "[95% CI]. Bold = CI excludes 0.", "",
                      "| Evaluation crowd | " + " | ".join(f"τ {v}" for v in variants) + " | " +
                      " | ".join(f"ρ {v}" for v in variants) + " |", "|" + " --- |" * (2 * len(variants) + 1)]
            for c in SIMS:
                taus, rhos = [], []
                for vname, mask in variants.items():
                    if c == "replay" and vname == "recorded scenes only":
                        taus.append("1 (reference)"), rhos.append("1 (reference)")
                        continue
                    t, r = tau_rho(score(c, mask), ref)
                    bt = np.array([tau_rho(score(c, mask, i), score("replay", rec, i)) for i in boots])
                    tl, th = np.nanpercentile(bt[:, 0], [2.5, 97.5])
                    rl, rh = np.nanpercentile(bt[:, 1], [2.5, 97.5])
                    summary.setdefault("ranking", {}).setdefault(pname, {}).setdefault(key, {}).setdefault(c, {})[vname] = \
                        {"tau": t, "tau_ci": [tl, th], "rho": r, "rho_ci": [rl, rh]}
                    taus.append(fmt_r(t, tl, th)), rhos.append(fmt_r(r, rl, rh))
                lines.append(f"| {NAMES[c]} | " + " | ".join(taus) + " | " + " | ".join(rhos) + " |")
            # noise ceiling: split-half of the reference scenes
            ridx = np.flatnonzero(rec)
            halves = []
            for _ in range(500):
                perm = rng.permutation(ridx)
                h1, h2 = np.zeros(N, bool), np.zeros(N, bool)
                h1[perm[: len(perm) // 2]], h2[perm[len(perm) // 2:]] = True, True
                halves.append(tau_rho(score("replay", h1), score("replay", h2)))
            halves = np.array(halves)
            summary["ranking"][pname][key]["split_half_replay_recorded"] = halves.mean(0).tolist()
            lines += ["", f"Noise ceiling: two random halves of the 130 recorded scenes (65 each) in Replay agree "
                          f"with τ = {halves[:, 0].mean():.2f}, ρ = {halves[:, 1].mean():.2f} (mean of 500 splits).", ""]
        # crowd x crowd agreement (all scenes, J)
    policies = sets_of_policies["38 policies (36 trained seeds + v4 + default)"]
    if all(data.has(c, p) for c in SIMS for p in policies):
        lines += ["### Crowd-to-crowd agreement (38 policies, J, all scenes): Kendall tau-b", "",
                  "| | " + " | ".join(NAMES[c] for c in SIMS) + " |", "|" + " --- |" * (len(SIMS) + 1)]
        sc = {c: np.nanmean(policy_matrix_values(data, policies, c, "objective"), 1) for c in SIMS}
        for a in SIMS:
            lines.append(f"| {NAMES[a]} | " + " | ".join(f"{tau_rho(sc[a], sc[b])[0]:.2f}" for b in SIMS) + " |")
        lines.append("")
    return lines


def fmt_r(v, lo, hi):
    s = f"{v:.2f} [{lo:.2f}, {hi:.2f}]"
    return f"**{s}**" if lo > 0 or hi < 0 else s


def per_policy_listing(data):
    """Each policy's value in Replay-recorded and in every crowd (all scenes), J and task score."""
    R = rows()
    rec = subsets(data)["recorded"]
    lines = ["### Per-policy J (each seed): Replay on recorded scenes vs every crowd on all scenes", "",
             "| Policy | Replay, recorded | " + " | ".join(NAMES[c] + ", all" for c in SIMS) + " |",
             "|" + " --- |" * (len(SIMS) + 2)]
    for r, (_, labels, tr) in R.items():
        if r.startswith("random"):
            continue
        for p in labels:
            if not all(data.has(c, p) for c in SIMS):
                continue
            cells = [f"{nanmean(data.value('replay', p, 'objective')[rec]):.3f}"] + \
                    [f"{nanmean(data.value(c, p, 'objective')):.3f}" for c in SIMS]
            lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return lines + [""]


def main():
    data = Data(load())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"n_scenes": {s: int((data.set_of == s).sum()) for s in SETS},
               "kinds": {k: int((data.kinds == k).sum()) for k in dict.fromkeys(data.kinds)},
               "learners": learners()}
    t = ["# policy-v2 tables", "", "Generated by `simplenavsim/scripts/policy_v2_report.py`. Collision = centre "
         "distance < 0.55 m. Bold matrix cell = trained in that crowd.", ""]
    t += heldout_tables(data, summary)
    t += ["## Full matrices", ""] + matrix_tables(data, summary)
    t += ["## Per scene kind", ""] + kind_tables(data)
    (OUT_DIR / "tables.md").write_text("\n".join(t) + "\n")
    p = ["# policy-v2 paired comparisons", ""] + paired_tables(data, summary)
    (OUT_DIR / "paired.md").write_text("\n".join(p) + "\n")
    r = ["# policy-v2 ranking agreement", ""] + ranking(data, summary) + per_policy_listing(data)
    (OUT_DIR / "ranking.md").write_text("\n".join(r) + "\n")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
