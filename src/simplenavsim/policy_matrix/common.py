"""Simulators, policies, evaluator and scenes of the policy matrix.

Every row (training simulator) uses the same robot (``simulator.yaml``), the same controller (the v4
trajectory-rollout planner: ``policy_stars_best.yaml``, STARS ``cvae_kl01_finetune`` as its pedestrian
predictor, hard safety filter), the same scenes (``cmaes_crowd_v4.yaml``: 9 kinds, train / validation /
test seeds, STEPS recordings for ``recorded``) and the same reward (``reward.py``). Only the pedestrians differ.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from simplenavsim.cli import ROOT, recording_pool
from simplenavsim.core.config import CONFIG_DIR, load_config, load_yaml, make_controller, make_env, make_predictor
from simplenavsim.core.metrics import all_metrics, summarize
from simplenavsim.core.rollout import rollout
from simplenavsim.core.scenarios import collate
from simplenavsim.optimization.cmaes import random_weights
from simplenavsim.optimization.evaluator import CandidateResult, Evaluator, _repeat_rollout
from simplenavsim.policies.base import load_policy_file
from simplenavsim.policy_matrix.reward import episode_objective, extra_metrics

FORCES = load_yaml(CONFIG_DIR / "pedestrians.yaml")["social_force"]
STREAM = "experiments/stars_ma/runs/ep_rft_tsg_s{k}/checkpoints/best.pt"
STREAM_NOGOAL = "experiments/stars_ma/runs/ep_rft_ts_s{k}/checkpoints/best.pt"
# policy-v2 D3b (2026-12-10): improved STREAM crowds, both with the delayed preferred-speed adapter (sp10) and the
# decoder fix always_social (stars-final docs/stream_models.md): STREAM-rf (weights-v4) and STREAM-rfmix-ro30 (v6)
STREAM_RF = "/scratch/09865/mmunje/stars-final/experiments/stars_ma/runs/mf_rf_last_s{k}/checkpoints/best.pt"
STREAM_RO30 = "/scratch/09865/mmunje/stars-final/experiments/stars_ma/runs/thor_rfmixro30_f100_s{k}/checkpoints/best.pt"
V2_SIMS = ("stream_rf", "stream_ro30")
TRAIN_SIMS = ("replay", "social_force", "orca", "socialvae", "stream", "stream_nogoal") + V2_SIMS
# supplementary evaluation-only columns: other model seeds of the two STREAM variants
EVAL_SIMS = TRAIN_SIMS + ("stream_s2", "stream_s3", "stream_nogoal_s2", "stream_nogoal_s3", "stream_as")
SIM_NAMES = {"replay": "Replay", "social_force": "Social Force", "orca": "ORCA", "socialvae": "SocialVAE",
             "stream": "STREAM†", "stream_s2": "STREAM† (model s2)", "stream_s3": "STREAM† (model s3)",
             "stream_nogoal": "STREAM goal-free", "stream_nogoal_s2": "STREAM goal-free (model s2)",
             "stream_nogoal_s3": "STREAM goal-free (model s3)", "stream_rf": "STREAM-rf+sp10",
             "stream_ro30": "STREAM-rfmix-ro30+sp10", "stream_as": "STREAM† (always_social)"}
# two-block view: crowds whose pedestrians have no destination input vs. crowds that walk to a destination
BLOCKS = {"goal-free crowds": ("replay", "socialvae", "stream_nogoal"),
          "goal-driven crowds": ("social_force", "orca", "stream")}
OUT = Path(os.environ.get("PM_OUT", ROOT / "checkpoints/policy_matrix"))
CONFIG = CONFIG_DIR / "cmaes_crowd_principles.yaml"
V4 = "checkpoints/simplenavsim/cmaes_crowd_v4/best_policy.yaml"
SEEDS = (0, 1, 2)
# policy-v2 (2026-12-07): evaluation scene sets -> (kinds, per kind, seed start); base = the original 270 test scenes
BASE_KINDS = ("crossing", "head_on", "overtaking", "following", "group_toward", "narrow_passage", "stationary_group",
              "dense_flow", "recorded")
HARD_KINDS = ("dense_flow_hi", "dense_crossing", "bottleneck_flow", "recorded_dense")
EVAL_SETS = {"base": (BASE_KINDS, 30, 0), "hard": (HARD_KINDS, 40, 0), "rec": (("recorded",), 60, 30)}
# CMA-ES on the harder training distribution: the 9 base kinds + the 4 hard kinds, 8 training scenes per kind
HARD_TRAIN_KINDS = BASE_KINDS + HARD_KINDS
V2_OUT = OUT.parent / "policy_v2"


def eval_dir(scene_set: str) -> Path:
    return OUT / "eval" if scene_set == "base" else V2_OUT / f"eval_{scene_set}"


def pedestrians(sim: str, device) -> dict:
    dev = str(device)
    if sim == "replay":
        return {"model": "replay"}
    if sim == "social_force":
        return {"model": "social_force", "social_force": FORCES}
    if sim == "orca":
        return {"model": "orca", "orca": {"mode": "goal"}}
    if sim == "socialvae":
        return {"model": "socialvae_crowd", "socialvae_crowd": {"checkpoint": "steps", "device": dev}}
    if sim in V2_SIMS:
        path = STREAM_RF if sim == "stream_rf" else STREAM_RO30
        return {"model": "stream_crowd", "stream_crowd": {"checkpoint": path.format(k=1), "device": dev,
                                                          "always_social": True, "speed_patience": 10}}
    if sim == "stream_as":     # STREAM† exactly as before, plus always_social: checks the bug never fired
        return {"model": "stream_crowd", "stream_crowd": {"checkpoint": STREAM.format(k=1), "device": dev,
                                                          "always_social": True}}
    if sim.startswith("stream"):
        base, _, k = sim.partition("_s") if sim[-3:-1] == "_s" else (sim, "", "1")
        path = STREAM_NOGOAL if base == "stream_nogoal" else STREAM
        return {"model": "stream_crowd", "stream_crowd": {"checkpoint": path.format(k=int(k)), "device": dev}}
    raise KeyError(sim)


def base_config() -> dict:
    """The seed-study config (``cmaes_crowd_principles.yaml``: scenes, CMA-ES budget) with this study's objective."""
    config = load_config(CONFIG)
    config["objective"] = {"weights": None}
    return config


def make_env_for(sim: str, config: dict, device):
    return make_env(config["simulator"], pedestrians(sim, device))


def controller_for(env, config: dict, device):
    """The v4 planner with its STARS predictor (weights set per policy)."""
    return make_controller(config["policy"], "social", env.robot, make_predictor(config["policy"]["predictor"], device))


def metrics_for(run, cf, batch, env) -> dict[str, torch.Tensor]:
    m = all_metrics(run, cf, batch, env.robot.radius, env.robot.max_speed, env.sim.goal_tolerance)
    m.update(extra_metrics(run, batch, env.robot.radius))
    m["objective"] = episode_objective(m)
    return m


class MatrixEvaluator(Evaluator):
    """``Evaluator`` scoring candidates with ``reward.episode_objective`` (needs the counterfactual)."""

    def evaluate(self, parameter_sets, scenarios):
        base = collate(scenarios, self.device)
        cf = self.counterfactual(scenarios, base)
        S = len(scenarios)
        per_chunk = max(1, self.max_envs // S)
        results = []
        for start in range(0, len(parameter_sets), per_chunk):
            chunk = parameter_sets[start:start + per_chunk]
            n = len(chunk)
            batch = base.repeat(n)
            rows = [values for values in chunk for _ in range(S)]
            run = rollout(self.env, batch, self.policy, self.policy.parameter_tensor(rows, batch.size, self.device))
            metrics = metrics_for(run, _repeat_rollout(cf, n), batch, self.env)
            for c, values in enumerate(chunk):
                sl = slice(c * S, (c + 1) * S)
                mc = {key: value[sl] for key, value in metrics.items()}
                results.append(CandidateResult(dict(values), float(metrics["objective"][sl].mean()), summarize(mc)))
        return results


def reference_policies() -> dict[str, tuple]:
    """label -> (kind, spec): untrained references."""
    out = {"default": ("weights", None), "v4": ("weights", V4)}
    out.update({f"random_s{s}": ("random", s) for s in SEEDS})
    return out


def learned_policies() -> dict[str, tuple]:
    out = {}
    for sim in TRAIN_SIMS:
        for s in SEEDS:
            out[f"cmaes_{sim}_s{s}"] = ("weights", str(OUT / "train" / f"cmaes_{sim}_s{s}" / "best_policy.yaml"))
            out[f"ppo_{sim}_s{s}"] = ("subgoal", str(OUT / "train" / f"ppo_{sim}_s{s}" / "best_policy.yaml"))
            out[f"cmaeshard_{sim}_s{s}"] = ("weights", str(OUT / "train" / f"cmaeshard_{sim}_s{s}" / "best_policy.yaml"))
    return out


def all_policies() -> dict[str, tuple]:
    return {**reference_policies(), **learned_policies()}


def build_policy(label: str, controller, optimize: list[str], device):
    """(policy, parameter values) for a policy label."""
    kind, spec = all_policies()[label]
    if kind == "subgoal":
        from simplenavsim.policies.ppo import SubgoalPolicy

        return SubgoalPolicy.load(spec, controller, device), {}
    values = controller.default_parameters()
    if kind == "random":
        values.update(random_weights(controller.parameters, optimize, spec))
    elif spec:
        path = Path(spec)
        values.update(load_policy_file(path if path.is_absolute() else ROOT / path)[1])
    return controller, values


def pool_for(config):
    return recording_pool(config)
