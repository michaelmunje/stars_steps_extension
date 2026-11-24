"""Sampling by model mixtures for the STARS diversity study (branch ``stars-diversity``).

A *mixture* is a set of multi-agent STARS forecasters (deep ensemble, bagged ensemble or per-dataset experts)
and a per-agent distribution over them: uniform (ensembles) or a learnt gate (mixture of experts). One sample
draws, for every agent independently, a member from that distribution and takes the member's (deterministic)
prediction for that agent; ``assign="scene"`` instead draws one member per scene. Every member predicts the
whole scene, so a sample mixes members across agents of a scene (documented in the README).

``MixtureForecaster.predict`` has the forecaster interface (local-frame ``[K, N, P, 2]``), including 4x
oversampling with least-colliding selection (``select_scene_samples``), so open-loop prediction and the
closed-loop simulator use the same code. The gate (``Gate``) reads a fixed feature extractor's per-agent decoder
context (the shared stage-A model, never trained on ETH/UCY) and its scene mean.

    python -m forecast_bench.diversity gate --base <stage-A best.pt> --experts e1.pt,e2.pt,... --out gate.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Gate(nn.Module):
    """Small MLP: [agent context | scene mean context] -> logits over the experts."""

    def __init__(self, features: int, experts: int, hidden: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * features, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, experts))
        self.register_buffer("mean", torch.zeros(2 * features))
        self.register_buffer("std", torch.ones(2 * features))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net((features - self.mean) / self.std)


@torch.no_grad()
def gate_features(base, batch) -> torch.Tensor:
    """Per node ``[context | mean context of its graph]`` from the base forecaster's encoder (float32)."""
    context = base.encode(batch)["context"].float()
    graph = batch.batch if hasattr(batch, "batch") and batch.batch is not None else torch.zeros(
        len(context), dtype=torch.long, device=context.device)
    sums = torch.zeros(int(graph.max()) + 1, context.shape[1], device=context.device).index_add(0, graph, context)
    count = torch.bincount(graph, minlength=len(sums)).clamp(min=1)[:, None]
    return torch.cat([context, (sums / count)[graph]], dim=-1)


class MixtureForecaster(nn.Module):
    """Members + per-agent member distribution, with the forecaster's ``predict``/``stochastic`` interface."""

    def __init__(self, members: list, gate: Gate | None = None, base=None, assign: str = "agent") -> None:
        super().__init__()
        self.members = nn.ModuleList(members)
        self.gate, self.base, self.assign = gate, base, assign
        first = members[0]
        self.prediction_steps, self.dt = first.prediction_steps, first.dt
        self.decoder_recipe = {"oversample": 1, "goal": False}
        self.stochastic = True
        self.latent_dim = 0

    def probs(self, batch) -> torch.Tensor:
        n = batch.node_attr.shape[0]
        if self.gate is None:
            return torch.full((n, len(self.members)), 1.0 / len(self.members), device=batch.node_attr.device)
        return torch.softmax(self.gate(gate_features(self.base, batch)), dim=-1)

    @torch.no_grad()
    def member_predictions(self, batch) -> torch.Tensor:
        """``[M, N, P, 2]`` local-frame predictions (a stochastic member contributes one sample)."""
        return torch.stack([m.predict(batch, samples=1)[0].float() for m in self.members])

    @torch.no_grad()
    def predict(self, batch, samples: int = 1, *, mode: bool = False) -> torch.Tensor:
        from baselines.stars_ma_graph import to_local, to_scene
        from baselines.stars_ma_model import select_scene_samples

        preds = self.member_predictions(batch)                                    # [M, N, P, 2]
        probs = self.probs(batch)                                                 # [N, M]
        N = preds.shape[1]
        if mode:   # most likely: the uniform ensemble's mean, or the gate's most probable expert
            if self.gate is None:
                return preds.mean(0, keepdim=True).expand(samples, -1, -1, -1)
            index = probs.argmax(-1)[None].expand(samples, -1)
        else:
            oversample = int(self.decoder_recipe.get("oversample", 1))
            draws = samples * oversample
            if self.assign == "scene":   # one member per scene and draw (the gate's mean over the scene's agents)
                graph = batch.batch
                scene_probs = torch.zeros(int(graph.max()) + 1, probs.shape[1], device=probs.device).index_add(0, graph, probs)
                index = torch.multinomial(scene_probs / scene_probs.sum(-1, keepdim=True), draws, replacement=True).T[:, graph]
            else:
                index = torch.multinomial(probs, draws, replacement=True).T                  # [D, N]
            if oversample > 1 and hasattr(batch, "to_padded"):
                chosen = preds[index, torch.arange(N, device=preds.device)[None]]            # [D, N, P, 2]
                scene = select_scene_samples(to_scene(chosen, batch.origin, batch.heading), batch, samples, self.dt)
                return to_local(scene.transpose(0, 1).flatten(1, 2), batch.origin, batch.heading).view(
                    N, samples, self.prediction_steps, 2).transpose(0, 1)
            index = index[:samples]
        return preds[index, torch.arange(N, device=preds.device)[None]]


def load_gate(path: Path, device) -> tuple[Gate, object]:
    """A trained gate and its base forecaster (the gate's feature extractor)."""
    from baselines.train_stars_ma import load_forecaster

    payload = torch.load(path, map_location="cpu", weights_only=False)
    base, _ = load_forecaster(Path(payload["base"]), torch.device(device))
    base.eval()
    gate = Gate(payload["features"], payload["experts"], payload["hidden"])
    gate.load_state_dict(payload["state_dict"])
    return gate.to(device).eval(), base


def load_mixture(members: list[Path], device, gate: Path | None = None, assign: str = "agent") -> tuple[MixtureForecaster, dict]:
    from baselines.train_stars_ma import load_forecaster

    models, payloads = [], []
    for path in members:
        model, payload = load_forecaster(Path(path), torch.device(device))
        models.append(model.eval())
        payloads.append(payload)
    graphs = {json.dumps(p["graph"], sort_keys=True) for p in payloads}
    if len(graphs) != 1:
        raise ValueError(f"members use different graphs: {graphs}")
    g, base = load_gate(gate, device) if gate else (None, None)
    return MixtureForecaster(models, g, base, assign).to(device).eval(), payloads[0]


# ----------------------------------------------------------------------------- methods

EXPERTS = ("steps", "ptdpes", "madras", "grand_central")   # gate output order of the mixture of experts
ENSEMBLE = 5


def mixture_members(name: str, r: int, fold: str, root: Path) -> tuple[list[Path], Path | None, str]:
    """Members, gate and assignment of mixture ``name`` (realisation / seed ``r``) for one ETH/UCY fold.

    * ``ens``: deep ensemble, deterministic members ``det_s{5r-4..5r}``; ``ens3``: its first 3 members.
    * ``bag``: bagged ensemble ``bag_s{5r-4..5r}`` (each on its own 65% subset of the training windows).
    * ``moe``: per-dataset experts ``moe<dataset>_s<r>`` with the gate trained on the 4 datasets' val splits
      (``gates/moe_s<r>.pt``); ``moefit``: gate refit on the fold's val split; ``moeuni``: uniform over the experts.
    Suffix ``rft`` (e.g. ``ensrft``): the members after closed-loop rollout fine-tuning; suffix ``scene`` (e.g.
    ``ens_scene``): one member per scene and draw instead of per agent.
    """
    loso = root / "diversity" / "loso"
    assign = "agent"
    if name.endswith("_scene"):
        name, assign = name.removesuffix("_scene"), "scene"
    rft = ""
    if name.endswith("rft"):   # members after closed-loop rollout fine-tuning (runs/stars_diversity/rft.sh)
        name, rft = name.removesuffix("rft"), "rft"
    if name in ("ens", "ens3", "bag"):
        kind = "det" if name.startswith("ens") else "bag"
        members = [loso / f"{kind}{rft}_s{i}" / fold / "best.pt" for i in range(ENSEMBLE * (r - 1) + 1, ENSEMBLE * r + 1)]
        return members[:3] if name == "ens3" else members, None, assign
    if name in ("moe", "moefit", "moeuni"):
        members = [loso / f"moe{e.replace('_', '')}{rft}_s{r}" / fold / "best.pt" for e in EXPERTS]
        gate = {"moe": root / "diversity" / "gates" / f"moe_s{r}.pt",
                "moefit": root / "diversity" / "gates" / f"moe_s{r}_{fold}.pt", "moeuni": None}[name]
        return members, gate, assign
    raise ValueError(f"unknown mixture {name}")


def method_predictor(method: str, fold: str, root: Path, device: str):
    """``div_<run>_s<seed>[_mode|_os4]`` (one LOSO model per fold under ``<root>/diversity/loso``) or
    ``mix_<mixture>_s<r>[_mode|_os4]`` -> ((model, payload), mode, oversample)."""
    import re

    from baselines.train_stars_ma import load_forecaster

    kind, name, seed, suffix = re.fullmatch(r"(div|mix)_(.+?)_s(\d+)(_mode|_os4)?", method).groups()
    mode, oversample = suffix == "_mode", 4 if suffix == "_os4" else 1
    if kind == "div":
        loaded = load_forecaster(root / "diversity" / "loso" / f"{name}_s{seed}" / fold / "best.pt", torch.device(device))
    else:
        members, gate, assign = mixture_members(name, int(seed), fold, root)
        loaded = load_mixture(members, device, gate, assign)
    return loaded, mode, oversample


# ----------------------------------------------------------------------------- gate training


@torch.no_grad()
def gate_data(base, experts: list, store, batches, build) -> tuple[torch.Tensor, torch.Tensor]:
    """Features ``[A, 2C]`` and per-expert ADE ``[A, M]`` of every agent with a complete future."""
    from baselines.stars_ma_graph import to_scene

    feats, errors = [], []
    for windows in batches:
        batch = build(store, windows)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.node_attr.is_cuda):
            f = gate_features(base, batch)
            pred = torch.stack([to_scene(e.predict(batch, samples=1)[0].float(), batch.origin, batch.heading)
                                for e in experts])
        full = batch.future_valid.all(-1) & batch.valid_mask.bool().all(-1)
        err = torch.linalg.norm(pred - batch.future[None], dim=-1).mean(-1)                    # [M, N]
        feats.append(f[full].float().cpu())
        errors.append(err[:, full].T.float().cpu())
    return torch.cat(feats), torch.cat(errors)


def train_gate(features: torch.Tensor, errors: torch.Tensor, *, seed: int = 0, hidden: int = 128, steps: int = 3000,
               lr: float = 1e-3, weight_decay: float = 1e-3, holdout: float = 0.2) -> tuple[Gate, dict]:
    """Cross-entropy of the gate to each agent's best expert (lowest ADE); early stopping on a held-out 20%
    (by the expected ADE under the gate's distribution)."""
    torch.manual_seed(seed)
    n, m = errors.shape
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    cut = int(n * (1 - holdout))
    train, held = order[:cut], order[cut:]
    gate = Gate(features.shape[1] // 2, m, hidden)
    gate.mean.copy_(features[train].mean(0))
    gate.std.copy_(features[train].std(0).clamp(min=1e-4))
    target = errors.argmin(1)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, log = float("inf"), None, []
    generator = torch.Generator().manual_seed(seed)
    for step in range(steps):
        gate.train()
        idx = train[torch.randint(len(train), (min(4096, len(train)),), generator=generator)]
        loss = F.cross_entropy(gate(features[idx]), target[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 99 or step == steps - 1:
            gate.eval()
            with torch.no_grad():
                p = torch.softmax(gate(features[held]), -1)
                expected = float((p * errors[held]).sum(-1).mean())
                accuracy = float((p.argmax(-1) == target[held]).float().mean())
                ce = float(F.cross_entropy(gate(features[held]), target[held]))
            log.append({"step": step + 1, "held_expected_ade": expected, "held_accuracy": accuracy, "held_ce": ce})
            if expected < best:
                best, best_state = expected, {k: v.clone() for k, v in gate.state_dict().items()}
    gate.load_state_dict(best_state)
    stats = {"agents": n, "best_expert_share": torch.bincount(target, minlength=m).float().div(n).tolist(),
             "held_expected_ade": best, "held_uniform_ade": float(errors[held].mean()),
             "held_oracle_ade": float(errors[held].min(1).values.mean()),
             "held_expert_ade": errors[held].mean(0).tolist(), "log": log}
    return gate, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="train a mixture-of-experts gate")
    g.add_argument("--base", type=Path, required=True, help="feature extractor (stage-A forecaster)")
    g.add_argument("--experts", required=True, help="comma-separated expert checkpoints (gate output order)")
    g.add_argument("--data", default="pretrain", help="'pretrain' (the 4 datasets' val splits) or 'fold:<fold>' "
                                                     "(the ETH/UCY fold's val split)")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default="cuda")
    g.add_argument("--config", default="configs/stars_ma/four_no_ethucy.yaml")
    args = parser.parse_args()

    from baselines.stars_ma_batch import build_batch, node_budget_batches
    from baselines.train_stars_ma import load_forecaster
    from data import CANONICAL_DT

    device = torch.device(args.device)
    base, payload = load_forecaster(args.base, device)
    base.eval()
    experts = [load_forecaster(Path(p), device)[0].eval() for p in args.experts.split(",")]
    graph = payload["graph"]
    if args.data == "pretrain":
        from baselines.train_stars_ma import _NullRun, load_stores, parse_args
        from baselines.train_stars_ma import DEFAULT_PRESET
        from forecasting_config import resolve_forecasting_config

        targs = parse_args(["--config", args.config, "--phase", "forecast", "--run-dir", str(args.out.parent),
                            "--encoder-mode", "scratch", "--knn", str(graph["knn"]), "--radius", str(graph["radius"])])
        forecasting = resolve_forecasting_config(preset=DEFAULT_PRESET)
        targs.obs, targs.pred = forecasting.window.observation_steps, forecasting.window.prediction_steps
        targs.run, targs.main, targs.world_size, targs.rank = _NullRun(), True, 1, 0
        store = load_stores(targs.val_entries, "val", targs, forecasting).to(device)
    else:
        from forecast_bench.finetune_stars_loo import fold_windows
        from forecast_bench.predict import to_store

        store = to_store(fold_windows(args.data.removeprefix("fold:"), "val"), args.device)
    build = lambda s, w: build_batch(s, w.to(s.device), dt=CANONICAL_DT, knn=graph["knn"], radius=graph["radius"])
    feats, errors = gate_data(base, experts, store, node_budget_batches(store.sizes, 8192, shuffle=False), build)
    gate, stats = train_gate(feats, errors, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": gate.state_dict(), "features": feats.shape[1] // 2, "experts": errors.shape[1],
                "hidden": 128, "base": str(args.base), "expert_checkpoints": args.experts.split(","),
                "data": args.data, "stats": stats}, args.out)
    print(json.dumps({k: v for k, v in stats.items() if k != "log"}, indent=1))


if __name__ == "__main__":
    main()
