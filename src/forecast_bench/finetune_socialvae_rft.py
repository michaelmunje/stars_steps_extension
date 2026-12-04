"""Closed-loop rollout fine-tuning (RFT) of SocialVAE, mirroring STREAM's RFT (``train_stars_ma --rft-*`` /
``finetune_stars_loo --rft-steps``) as closely as SocialVAE allows.

Init and data (no test leakage):

* ``--init official:<fold>``: the official leave-one-scene-out checkpoint of ``<fold>``
  (``references/social-vae/models``), fine-tuned on that fold's Social-GAN ``train`` files and selected on its
  ``val`` files (both: the other four scenes; ``references/moflow/data/eth_ucy/original/<fold>``). The held-out
  scene is never read.
* ``--init steps``: the STEPS-trained checkpoint (``experiments/pretrained/socialvae_transfer_v1_steps_0``),
  fine-tuned on windows of the STEPS ``train`` recordings and selected on the ``val`` recordings
  (``datasets/steps/split_manifests/grouped-seed42.csv``; the 20 test recordings are never read).

Windows: every 20-step window (8 observed + 12 future at 0.4 s), nodes = pedestrians visible at the last observed
step with >= 2 observed points, >= 1 fully observed (``forecast_bench.windows`` rule).

Loss per batch (``baselines.social_vae_rft``):
    rollout = masked mean_{agent, step <= K} || p_k - g_k ||_2         (closed loop, all agents of each scene)
    progress = masked mean | ||p_k - p_0|| - ||g_k - p_0|| |           (displacement matching, weight 1)
    open_loop = SocialVAE.loss(SocialVAE.learn(x, y, neighbour))     (official rec + KL, weight 1)
    loss = rollout + progress + open_loop
with the rollout re-planning every ``--stride`` steps (predict 12, execute ``stride``; 4 = the benchmark's
SocialVAE row, 1 = STREAM's schedule), gradients through every executed position into later re-plans' inputs
(full BPTT), reparameterised prior latents. Curriculum K = ``--rft-start-steps`` -> ``--rft-steps`` over
``--rft-ramp-epochs``. AdamW, linear warmup + cosine decay to 0, grad-norm clip 1.0, ``--batches`` random
batches per epoch (batches of <= ``--max-nodes`` agents from windows of similar size; a small ETH/UCY fold is
passed over several times per epoch). Selection: the ``--rft-steps``-step closed-loop ADE on the val windows (one sample, the
run's stride, fixed noise), epoch 0 (the init) included. Resumable (``latest.pt`` every epoch).

    python -m forecast_bench.finetune_socialvae_rft --init official:eth --stride 4 --seed 1 \
        --out experiments/socialvae_rft/x4_s1/eth
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from baselines.social_vae_rft import budget_batches, learn_inputs, rollout, scene_batch
from forecast_bench.windows import OBS, SEQ, ROOT, _pack, sgan_windows

SGAN_SPLITS = ROOT / "references/moflow/data/eth_ucy/original"
CACHE = ROOT / "experiments/socialvae_rft/data"


def grid_windows(data: np.ndarray, key: str, stride: int = 1) -> list[dict]:
    """``sgan_windows`` on an in-memory (frame, id, x, y) array (frames on a regular grid), every ``stride``
    starts."""
    frames = np.unique(data[:, 0])
    step = np.diff(frames).min()
    grid = np.arange(frames[0], frames[-1] + step / 2, step)
    ids = np.unique(data[:, 1])
    column = {pid: i for i, pid in enumerate(ids)}
    xy = np.full((len(grid), len(ids), 2), np.nan, dtype=np.float64)
    rows = np.rint((data[:, 0] - frames[0]) / step).astype(int)
    xy[rows, [column[p] for p in data[:, 1]]] = data[:, 2:4]
    valid = ~np.isnan(xy[..., 0])
    windows = []
    for t0 in range(0, len(grid) - SEQ + 1, stride):
        v = valid[t0:t0 + SEQ]
        obs_v = v[:OBS]
        nodes = np.flatnonzero(obs_v[-1] & (obs_v.sum(0) >= 2))
        full = v[:, nodes].all(0)
        if not full.any():
            continue
        nodes = np.r_[nodes[full], nodes[~full]]
        w = np.nan_to_num(xy[t0:t0 + SEQ, nodes]).transpose(1, 0, 2).astype(np.float32)
        wv = v[:, nodes].T
        windows.append(dict(obs=w[:, :OBS], obs_valid=wv[:, :OBS], fut=w[:, OBS:], fut_valid=wv[:, OBS:],
                            goal=np.zeros((len(nodes), 4), np.float32), key=f"{key}:{int(grid[t0])}"))
    return windows


def steps_windows(split: str, stride: int) -> dict:
    import pandas as pd

    path = CACHE / f"steps_{split}_stride{stride}.npz"
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    m = pd.read_csv(ROOT / "datasets/steps/split_manifests/grouped-seed42.csv")
    names = sorted(m[(m.dataset == "steps") & (m.split == split)].recording)
    assert split in ("train", "val") and names
    windows = []
    for name in names:
        f = pd.read_parquet(ROOT / "datasets/steps/converted" / f"{name}.traj.parquet")
        data = f[["step", "track_id", "x", "y"]].to_numpy(np.float64)
        windows += grid_windows(data, name, stride)
    out = _pack(windows)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".tmp.npz"), **out)
    path.with_suffix(".tmp.npz").replace(path)
    return out


def fold_windows(fold: str, split: str) -> dict:
    assert split in ("train", "val")
    test = {p.stem for p in (SGAN_SPLITS / fold / "test").glob("*.txt")}
    windows = []
    for path in sorted((SGAN_SPLITS / fold / split).glob("*.txt")):
        assert path.stem.rsplit("_", 1)[0] not in test, path   # never the held-out scene
        windows += sgan_windows(path)
    return _pack(windows)


def subset(windows: dict, keep: np.ndarray) -> dict:
    ptr = windows["ptr"]
    nodes = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in keep])
    out = {k: windows[k][nodes] for k in ("obs", "obs_valid", "fut", "fut_valid", "goal")}
    out["ptr"] = np.r_[0, np.cumsum(np.diff(ptr)[keep])].astype(np.int64)
    out["window_key"] = windows["window_key"][keep]
    return out


def load_init(init: str, device):
    """(model, architecture) of ``official:<fold>`` / ``steps`` / a checkpoint path written by this script."""
    from baselines.social_vae import build
    from forecast_bench.predict_socialvae import load_model

    if init.startswith("official:") or init == "steps":
        model = load_model(init, str(device))
        arch = {"prediction_steps": model.horizon, "neighborhood_radius": model.ob_radius,
                "hidden_dim": model.rnn_fx.hidden_size}
        return model, arch
    payload = torch.load(init, map_location="cpu", weights_only=False)
    arch = payload["architecture"]
    model = build(torch.device(device), prediction_steps=arch["prediction_steps"],
                  neighborhood_radius=arch["neighborhood_radius"], hidden_dim=arch["hidden_dim"])
    model.load_state_dict(payload["model"])
    return model, arch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="official:<fold> | steps")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stride", type=int, default=4, help="executed steps per re-plan (benchmark: 4)")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batches", type=int, default=300, help="random training batches per epoch")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-epochs", type=float, default=0.2)
    p.add_argument("--rft-steps", type=int, default=12)
    p.add_argument("--rft-start-steps", type=int, default=4)
    p.add_argument("--rft-ramp-epochs", type=int, default=3)
    p.add_argument("--progress-weight", type=float, default=1.0)
    p.add_argument("--open-loop-weight", type=float, default=1.0)
    p.add_argument("--detach-features", action="store_true",
                   help="upstream no_grad feature block (gradients reach executed positions only via the anchor)")
    p.add_argument("--max-nodes", type=int, default=512)
    p.add_argument("--max-pairs", type=int, default=32768)
    p.add_argument("--val-windows", type=int, default=3000, help="fixed random subset of val windows (0: all)")
    p.add_argument("--steps-train-stride", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "summary.json").exists():
        print(f"{args.out} already complete")
        return
    device = torch.device(args.device)
    model, arch = load_init(args.init, device)
    if args.init == "steps":
        data = {"train": steps_windows("train", args.steps_train_stride), "val": steps_windows("val", 5)}
    else:
        fold = args.init.split(":")[1]
        data = {s: fold_windows(fold, s) for s in ("train", "val")}
    sizes = {s: np.diff(d["ptr"]) for s, d in data.items()}
    if args.val_windows and len(sizes["val"]) > args.val_windows:
        keep = np.sort(np.random.default_rng(0).choice(len(sizes["val"]), args.val_windows, replace=False))
        data["val"], sizes["val"] = subset(data["val"], keep), sizes["val"][keep]
    print({s: (len(v), int(v.sum())) for s, v in sizes.items()}, flush=True)
    val_batches = budget_batches(sizes["val"], 2048, 4 * args.max_pairs, None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup, total = max(1, int(args.warmup_epochs * args.batches)), max(1, args.epochs * args.batches)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    meta = {"architecture": arch, "init": args.init, "args": {k: str(v) for k, v in vars(args).items()}}

    def losses(batch, steps: int, generator=None) -> dict:
        sim = rollout(model, batch, steps, args.stride, generator=generator, detach_features=args.detach_features)
        fut, fv = batch["fut"][:, :, :steps], (batch["fut_valid"][:, :, :steps] & batch["agent"][..., None]).float()
        err = torch.linalg.norm(sim - fut, dim=-1)
        start = batch["obs"][:, :, -1:]
        reach = lambda path: torch.linalg.norm(path - start + 1e-9, dim=-1)
        gap = (reach(sim) - reach(fut)).abs()
        n = fv.sum().clamp(min=1)
        last = fv[:, :, -1]
        return {"rollout": (err * fv).sum() / n, "progress": (gap * fv).sum() / n, "n": fv.sum(),
                "fde_sum": (err[:, :, -1] * last).sum(), "fde_n": last.sum(), "err_sum": (err * fv).sum()}

    @torch.no_grad()
    def validate() -> dict:
        model.eval()
        g = torch.Generator().manual_seed(12345)
        tot = torch.zeros(5, dtype=torch.float64)
        for idx in val_batches:
            b = scene_batch(data["val"], idx, device)
            out = losses(b, args.rft_steps, g)
            tot += torch.tensor([float(out["err_sum"]), float(out["n"]), float(out["fde_sum"]), float(out["fde_n"]),
                                 float(out["progress"] * out["n"])], dtype=torch.float64)
        return {"val_cl_ade": float(tot[0] / tot[1]), "val_cl_fde": float(tot[2] / tot[3]),
                "val_cl_progress": float(tot[4] / tot[1])}

    def save(path: Path, epoch: int, val: dict) -> None:
        torch.save({**meta, "model": model.state_dict(), "epoch": epoch, **val}, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    latest = args.out / "latest.pt"
    if latest.exists():
        st = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start, best, best_epoch = st["epoch"] + 1, st["best"], st["best_epoch"]
    else:
        t0 = time.time()
        val = validate()
        best, best_epoch, start = val["val_cl_ade"], 0, 1
        with open(args.out / "log.jsonl", "w") as log:
            print(json.dumps({"epoch": 0, **val, "seconds": time.time() - t0}), file=log, flush=True)
        save(args.out / "best.pt", 0, val)
        print(json.dumps({"epoch": 0, **val}), flush=True)
    for epoch in range(start, args.epochs + 1):
        ramp = min(1.0, (epoch - 1) / args.rft_ramp_epochs) if args.rft_ramp_epochs else 1.0
        steps = int(round(args.rft_start_steps + (args.rft_steps - args.rft_start_steps) * ramp))
        rng = np.random.default_rng([args.seed, epoch])
        torch.manual_seed(args.seed * 1000 + epoch)
        batches = []   # fresh shuffled passes over the training windows until --batches (small ETH/UCY folds: several)
        while len(batches) < args.batches:
            batches += budget_batches(sizes["train"], args.max_nodes, args.max_pairs, rng)
        batches = batches[:args.batches]
        model.train()
        t0, rec = time.time(), []
        for idx in batches:
            b = scene_batch(data["train"], idx, device)
            out = losses(b, steps)
            x, y, nb = learn_inputs(b)
            if x.size(1):
                ol = model.loss(*model.learn(x, y, nb))
            else:
                ol = {"loss": out["rollout"] * 0, "rec": out["rollout"] * 0, "kl": out["rollout"] * 0}
            loss = out["rollout"] + args.progress_weight * out["progress"] + args.open_loop_weight * ol["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                optimizer.zero_grad(set_to_none=True)
                print("non-finite gradient, batch skipped", flush=True)
                scheduler.step()
                continue
            optimizer.step()
            scheduler.step()
            rec.append([float(loss), float(out["rollout"]), float(out["progress"]), float(ol["rec"]), float(ol["kl"]),
                        float(gn)])
        r = np.mean(rec, 0) if rec else np.full(6, np.nan)
        train_s = time.time() - t0
        val = validate()
        row = {"epoch": epoch, "rft_steps": steps, "train_loss": r[0], "train_rollout": r[1], "train_progress": r[2],
               "train_ol_rec": r[3], "train_ol_kl": r[4], "grad_norm": r[5], "batches": len(rec), **val,
               "lr": scheduler.get_last_lr()[-1], "train_seconds": train_s, "seconds": time.time() - t0}
        with open(args.out / "log.jsonl", "a") as log:
            print(json.dumps(row), file=log, flush=True)
        print(json.dumps(row), flush=True)
        if val["val_cl_ade"] < best:
            best, best_epoch = val["val_cl_ade"], epoch
            save(args.out / "best.pt", epoch, val)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "best": best, "best_epoch": best_epoch}, latest.with_suffix(".tmp"))
        latest.with_suffix(".tmp").replace(latest)
    (args.out / "summary.json").write_text(json.dumps({"best_val_cl_ade": best, "best_epoch": best_epoch,
                                                       **meta["args"]}, indent=1))
    latest.unlink(missing_ok=True)
    print(f"{args.init}: best val closed-loop ADE {best:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
