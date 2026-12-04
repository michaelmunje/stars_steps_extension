"""The batched differentiable SocialVAE rollout (baselines.social_vae_rft) reproduces the evaluation predictor
(forecast_bench.predict_socialvae + closed_loop.receding) with the deterministic latent (z = prior mean)."""
import numpy as np
import pytest
import torch

from forecast_bench.windows import ROOT


@pytest.mark.skipif(not (ROOT / "references/social-vae/models/eth/ckpt-best").exists(), reason="official checkpoints")
def test_rollout_matches_predictor():
    from baselines.social_vae_rft import encode, model_inputs, rollout, scene_batch
    from forecast_bench.finetune_socialvae_rft import fold_windows, subset
    from forecast_bench.predict_socialvae import load_model, scene_inputs

    model = load_model("official:eth", "cpu")
    w = fold_windows("eth", "val")
    sizes = np.diff(w["ptr"])
    node_window = np.repeat(np.arange(len(sizes)), sizes)
    partial = np.unique(node_window[~w["obs_valid"].all(1)])            # windows with partially observed agents
    keep = np.r_[np.flatnonzero(sizes == sizes.max())[:1], partial[:3],
                 np.random.default_rng(0).choice(len(sizes), 6, replace=False)]
    keep = np.unique(keep)
    assert not w["obs_valid"][np.concatenate([np.arange(w["ptr"][i], w["ptr"][i + 1]) for i in keep])].all()
    w = subset(w, keep)
    b = scene_batch(w, np.arange(len(keep)), "cpu")
    with torch.no_grad():
        ours = rollout(model, b, 8, 4, deterministic=True)                    # [S, N, 8, 2]
        x, nb = model_inputs(b["own"], b["obs"], b["obs_valid"], b["agent"])
        h_ours = encode(model, x, nb)
    for s, i in enumerate(keep):
        a, e = w["ptr"][s], w["ptr"][s + 1]
        obs, valid = np.nan_to_num(w["obs"][a:e]), w["obs_valid"][a:e].astype(bool)
        done = []
        for _ in range(2):
            items = list(scene_inputs(obs, valid, np.arange(len(obs))))
            nn = max(n.shape[1] for _, n in items)
            xx = torch.as_tensor(np.stack([h for h, _ in items], 1))
            neigh = np.full((8, len(items), nn, 6), 1e9, np.float32)
            for j, (_, n) in enumerate(items):
                neigh[:, j, :n.shape[1]] = n
            with torch.no_grad():
                pred = model(xx, torch.as_tensor(neigh), n_predictions=0).numpy()   # [12, n, 2]
            step = pred[:4].transpose(1, 0, 2)
            done.append(step)
            obs = np.concatenate([obs, step], 1)[:, -8:]
            valid = np.concatenate([valid, np.ones(step.shape[:2], bool)], 1)[:, -8:]
        ref = np.concatenate(done, 1)
        np.testing.assert_allclose(ours[s, :e - a].numpy(), ref, atol=2e-4)
    # differentiable path: finite gradients w.r.t. parameters and executed positions
    b2 = {k: v.clone() for k, v in b.items()}
    b2["own"].requires_grad_(True)
    sim = rollout(model, b2, 12, 4)
    sim.sum().backward()
    assert torch.isfinite(b2["own"].grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
