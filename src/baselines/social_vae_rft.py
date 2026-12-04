"""Differentiable closed-loop rollouts of the pinned official SocialVAE (rollout fine-tuning, RFT).

The upstream model (``references/social-vae/social_vae.py``) is not modified. Its ``enc`` computes the social /
kinematic features (velocities, accelerations, neighbour offsets, distance, bearing, minimum predicted distance)
under ``torch.no_grad``, so a rollout through ``model.forward`` would not let gradients reach earlier executed
positions through the re-encoded history, and ``forward`` samples ``z = p_z.sample()`` (no reparameterisation).
``encode`` below is a line-by-line copy of ``SocialVAE.enc`` (inference branch) *without* the ``no_grad`` block and
with NaN-safe divisions (``bearing``: 0 where ``dist * |v| = 0``; ``tau``: 0 where ``|dv| = 0``: the values the
upstream ``nan_to_num`` produces, without NaN gradients), and ``decode`` is ``SocialVAE.forward``'s decoder with
the reparameterised prior sample ``z = mu + sigma * eps`` (``eps`` from an optional generator).

Inputs are built exactly as the evaluation predictor (``forecast_bench.predict_socialvae.scene_inputs``) builds
them, but batched over scenes and in torch: every target's own 8-step history (gaps of the initial observation
interpolated / held, ``fill_history``) as (pos, vel, acc) with per-step differences (first step of a segment:
forward difference), and every other agent of its scene as a neighbour with the same state, ``1e9`` where not
observed, agents without two consecutive observed steps dropped. ``rollout`` re-plans every ``stride`` steps from
the agents' own executed positions (all agents of a scene jointly), rebuilding the neighbour inputs from the
simulated positions, as ``forecast_bench.closed_loop.receding`` does at evaluation (predict 12, execute
``stride``).
"""
from __future__ import annotations

import numpy as np
import torch

PAD = 1e9


# ----------------------------------------------------------------------------- batches


def fill_history_np(obs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """``predict_socialvae.fill_history`` for [n, T, 2] (gaps interpolated, ends held)."""
    out = np.array(obs, dtype=np.float32, copy=True)
    t = np.arange(obs.shape[1])
    for i in np.flatnonzero(~valid.all(1) & valid.any(1)):
        for d in range(2):
            out[i, :, d] = np.interp(t, t[valid[i]], obs[i, valid[i], d])
    return out


def scene_batch(windows: dict, index, device) -> dict:
    """Pad the windows ``index`` of a packed window dict (``forecast_bench.windows._pack`` format) to
    [S, N, ...] tensors. ``own`` = filled history (the target's own input), ``nb`` / ``nb_valid`` = raw
    history (the neighbour input)."""
    ptr = windows["ptr"]
    sizes = [int(ptr[i + 1] - ptr[i]) for i in index]
    S, N = len(index), max(sizes)
    obs = np.zeros((S, N, 8, 2), np.float32)
    own = np.zeros((S, N, 8, 2), np.float32)
    ov = np.zeros((S, N, 8), bool)
    fut = np.zeros((S, N, 12, 2), np.float32)
    fv = np.zeros((S, N, 12), bool)
    agent = np.zeros((S, N), bool)
    for s, i in enumerate(index):
        a, b = ptr[i], ptr[i + 1]
        o, v = np.nan_to_num(windows["obs"][a:b]), np.asarray(windows["obs_valid"][a:b], bool)
        obs[s, :b - a], ov[s, :b - a] = np.where(v[..., None], o, 0.0), v
        own[s, :b - a] = fill_history_np(o, v)
        fut[s, :b - a] = np.nan_to_num(windows["fut"][a:b])
        fv[s, :b - a] = windows["fut_valid"][a:b]
        agent[s, :b - a] = True
    t = lambda x: torch.as_tensor(x, device=device)
    return {"obs": t(obs), "own": t(own), "obs_valid": t(ov), "fut": t(fut), "fut_valid": t(fv), "agent": t(agent)}


def budget_batches(sizes: np.ndarray, max_nodes: int, max_pairs: int, rng: np.random.Generator | None):
    """Lists of window indices, windows of similar size together, each batch <= max_nodes agents and
    <= max_pairs (agents x the batch's largest scene). Shuffled (sizes jittered, batch order random) when
    ``rng`` is given."""
    # random order within equal sizes when shuffling
    order = np.argsort(sizes + (rng.random(len(sizes)) * 0.999 if rng is not None else 0), kind="stable")
    out, cur, nodes, big = [], [], 0, 0
    for i in order:
        n = int(sizes[i])
        nb, nn = max(big, n), nodes + n
        if cur and (nn > max_nodes or nn * nb > max_pairs):
            out.append(cur)
            cur, nodes, big = [], 0, 0
            nb, nn = n, n
        cur.append(int(i))
        nodes, big = nn, nb
    if cur:
        out.append(cur)
    if rng is not None:
        out = [out[j] for j in rng.permutation(len(out))]
    return out


# ----------------------------------------------------------------------------- inputs


def _derivative(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``forecasting_representation._derivatives`` (per-step difference) along dim -2 of [..., T, 2]: inside
    each contiguous valid segment the first step takes the forward difference, the others the backward one;
    single-step segments 0. Invalid steps: 0 (masked by the caller)."""
    back = torch.zeros_like(values)
    back[..., 1:, :] = values[..., 1:, :] - values[..., :-1, :]
    fwd = torch.zeros_like(values)
    fwd[..., :-1, :] = values[..., 1:, :] - values[..., :-1, :]
    prev_ok = torch.zeros_like(valid)
    prev_ok[..., 1:] = valid[..., 1:] & valid[..., :-1]
    next_ok = torch.zeros_like(valid)
    next_ok[..., :-1] = valid[..., :-1] & valid[..., 1:]
    out = torch.where(prev_ok[..., None], back, torch.where(next_ok[..., None], fwd, torch.zeros_like(values)))
    return out * valid[..., None]


def state(pos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[..., T, 2] positions -> (x, y, vx, vy, ax, ay) [..., T, 6], PAD where not valid."""
    vel = _derivative(pos, valid)
    acc = _derivative(vel, valid)
    out = torch.cat([pos, vel, acc], -1)
    return torch.where(valid[..., None], out, torch.full_like(out, PAD))


def model_inputs(own: torch.Tensor, nb: torch.Tensor, nb_valid: torch.Tensor, agent: torch.Tensor):
    """``own`` [S, N, T, 2] (complete), ``nb`` / ``nb_valid`` [S, N, T(, 2)], ``agent`` [S, N] ->
    (x [T, B, 6], neighbour [T, B, N, 6]) for the B = agent.sum() real agents (row-major order), as
    ``predict_socialvae.scene_inputs``: self, padding and agents without two consecutive observed steps are
    PAD neighbours (equivalent to dropping them: PAD columns are outside every radius)."""
    S, N, T, _ = own.shape
    nb_valid = nb_valid & agent[..., None]
    usable = (nb_valid[..., 1:] & nb_valid[..., :-1]).any(-1)                       # [S, N]
    x = state(own, torch.ones_like(nb_valid))[agent]                                  # [B, T, 6]
    nstate = state(nb, nb_valid & usable[..., None])                                  # [S, N, T, 6]
    scene = torch.arange(S, device=own.device)[:, None].expand(S, N)[agent]           # [B]
    slot = torch.arange(N, device=own.device)[None].expand(S, N)[agent]               # [B]
    neighbour = nstate[scene]                                                         # [B, N, T, 6]
    self_mask = torch.arange(N, device=own.device)[None] == slot[:, None]             # [B, N]
    neighbour = torch.where(self_mask[..., None, None], torch.full_like(neighbour, PAD), neighbour)
    return x.transpose(0, 1).contiguous(), neighbour.permute(2, 0, 1, 3).contiguous()


# ----------------------------------------------------------------------------- model


def encode(model, x: torch.Tensor, neighbor: torch.Tensor, detach_features: bool = False) -> torch.Tensor:
    """``SocialVAE.enc`` (no future), differentiable w.r.t. ``x`` and ``neighbor``. ``detach_features``
    reproduces the upstream ``no_grad`` feature block (gradients reach the parameters only)."""
    with torch.set_grad_enabled(torch.is_grad_enabled() and not detach_features):
        L1 = x.size(0) - 1
        N, Nn = neighbor.size(1), neighbor.size(2)
        state_ = x
        xp = state_[..., :2]
        v = xp[1:] - xp[:-1]
        a = v[1:] - v[:-1]
        a = torch.cat((state_[1:2, ..., 4:6], a))
        neighbor_x = neighbor[..., :2]
        neighbor_v = neighbor[1:, ..., 2:4]
        dp = neighbor_x - xp.unsqueeze(-2)
        dv = neighbor_v - v.unsqueeze(-2)
        dist = dp.norm(dim=-1)
        mask = (dist <= model.ob_radius).detach()
        dp0, mask0 = dp[0], mask[0]
        dp, mask = dp[1:], mask[1:]
        dist = dist[1:]
        dot_dp_v = (dp @ v.unsqueeze(-1)).squeeze(-1)
        denom = dist * v.norm(dim=-1).unsqueeze(-1)
        ok = denom > 0
        bearing = torch.where(ok, dot_dp_v / torch.where(ok, denom, torch.ones_like(denom)), torch.zeros_like(denom))
        dot_dp_dv = (dp.unsqueeze(-2) @ dv.unsqueeze(-1)).view(dp.size(0), N, Nn)
        dvn = dv.norm(dim=-1)
        ok = dvn > 0
        tau = torch.where(ok, -dot_dp_dv / torch.where(ok, dvn, torch.ones_like(dvn)), torch.zeros_like(dvn))
        tau = tau.clip(0, 7)
        mpd = (dp + tau.unsqueeze(-1) * dv).norm(dim=-1)
        features = torch.stack((dist, bearing, mpd), -1)
        if detach_features:
            features, v, a, dp, dv, dp0 = (t.detach() for t in (features, v, a, dp, dv, dp0))
    k = model.embed_k(features)
    s = model.embed_s(torch.cat((v, a), -1))
    n = model.embed_n(torch.cat((dp, dv), -1))
    h = model.rnn_fx_init(dp0)
    h = (mask0.unsqueeze(-1) * h).sum(-2)
    h = h.view(N, -1, model.rnn_fx.num_layers)
    h = h.permute(2, 0, 1).contiguous()
    for t in range(L1):
        q = model.embed_q(h[-1])
        att = model.attention(q, k[t], mask[t])
        x_t = (att.unsqueeze(-2) @ n[t]).squeeze(-2)
        x_t = torch.cat((x_t, s[t]), -1).unsqueeze(0)
        _, h = model.rnn_fx(x_t, h)
    return h[-1]


def decode(model, h: torch.Tensor, last: torch.Tensor, steps: int, generator: torch.Generator | None = None,
           deterministic: bool = False) -> torch.Tensor:
    """``SocialVAE.forward`` decoder for one sample per agent, first ``steps`` steps (later steps do not change
    earlier ones: autoregressive), ``z = mu + sigma * eps`` (reparameterised). Returns [steps, B, 2] absolute."""
    N = h.size(0)
    h = model.rnn_fy_init(h)
    h = h.view(N, -1, model.rnn_fy.num_layers).permute(2, 0, 1).contiguous()
    D = []
    for t in range(steps):
        p_z = model.p_z(h[-1])
        if deterministic:
            z = p_z.mean
        else:
            shape = p_z.loc.shape
            eps = (torch.randn(shape, generator=generator).to(h.device) if generator is not None
                   else torch.randn(shape, device=h.device))
            z = p_z.loc + p_z.scale * eps
        d = model.dec(z, h[-1])
        D.append(d)
        if t == steps - 1:
            break
        zd = model.embed_zd(z, d)
        _, h = model.rnn_fy(zd.unsqueeze(0), h)
    return torch.cumsum(torch.stack(D), 0) + last


def rollout(model, batch: dict, steps: int, stride: int, *, generator: torch.Generator | None = None,
            detach_features: bool = False, deterministic: bool = False) -> torch.Tensor:
    """Closed loop of every agent of every scene for ``steps`` steps: predict, execute ``stride`` steps, append
    them to both history windows (own and neighbour, valid), re-plan. Returns [S, N, steps, 2] (0 at padding)."""
    own, nb, nbv, agent = batch["own"], batch["obs"], batch["obs_valid"], batch["agent"]
    S, N = agent.shape
    out = []
    done = 0
    while done < steps:
        k = min(stride, steps - done)
        x, neighbour = model_inputs(own, nb, nbv, agent)
        h = encode(model, x, neighbour, detach_features)
        pred = decode(model, h, x[-1, :, :2], k, generator, deterministic)        # [k, B, 2]
        full = own.new_zeros(S, N, k, 2)
        full = full.masked_scatter(agent[..., None, None].expand(S, N, k, 2), pred.transpose(0, 1).contiguous())
        out.append(full)
        own = torch.cat([own[:, :, k:], full], 2)
        nb = torch.cat([nb[:, :, k:], full], 2)
        nbv = torch.cat([nbv[:, :, k:], agent[..., None].expand(S, N, k)], 2)
        done += k
    return torch.cat(out, 2)


def learn_inputs(batch: dict):
    """Open-loop SocialVAE training tensors (``SocialVAE.learn``): targets = agents observed over all 8 + 12
    steps; x [8, B, 6], y [12, B, 2], neighbour [20, B, N, 6] (the other agents over the whole window)."""
    pos = torch.cat([batch["obs"], batch["fut"]], 2)
    valid = torch.cat([batch["obs_valid"], batch["fut_valid"]], 2) & batch["agent"][..., None]
    full = valid.all(-1)
    S, N = full.shape
    usable = (valid[..., 1:] & valid[..., :-1]).any(-1)
    nstate = state(pos, valid & usable[..., None])
    scene = torch.arange(S, device=pos.device)[:, None].expand(S, N)[full]
    slot = torch.arange(N, device=pos.device)[None].expand(S, N)[full]
    neighbour = nstate[scene]
    self_mask = torch.arange(N, device=pos.device)[None] == slot[:, None]
    neighbour = torch.where(self_mask[..., None, None], torch.full_like(neighbour, PAD), neighbour)
    x = state(batch["obs"], torch.ones_like(batch["obs_valid"]))[full]
    return x.transpose(0, 1).contiguous(), batch["fut"][full].transpose(0, 1).contiguous(), \
        neighbour.permute(2, 0, 1, 3).contiguous()
