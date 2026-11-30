"""SocialVAE crowd: the official SocialVAE model (STEPS-trained checkpoint), rolled out iteratively.

The pinned upstream model (``baselines.social_vae.build``) with the STEPS checkpoint used for the STEPS
closed loop of the paper (``forecast_bench.predict_socialvae.load_model("steps")``, ``paper_bench.py``
row ``socialvae``). Scheme as there (``forecast_bench.closed_loop.receding``): predict 12 steps at 0.4 s,
execute the first 4 (1.6 s), re-predict from the simulated history. Each executed 0.4 s step is spread
evenly over the four 0.1 s simulation steps (each step covers 1 / (steps left) of the remaining way to the
forecast position, so a pedestrian handed over from its reference mid-step does not jump).

Inputs follow ``predict_socialvae.scene_inputs`` (the official loader): the target's 8 observed steps as
(position, velocity, acceleration) per-step differences (first step of a segment: forward difference),
its own history back-filled; every other pedestrian present at the last observed step as a neighbour
(``1e9`` where not observed; neighbours seen only at isolated single steps dropped). **The robot is one
more neighbour** with its true history, so pedestrians react to it as to another person.

As in ``stars_crowd``: pedestrians follow their reference for their first 3.2 s (the history; the hand-over to
the model happens at the first re-prediction after that, so it always starts from a fresh forecast), moves
that would cross a wall slide along it, nobody overlaps the robot, and a pedestrian leaves when its
reference ends (SocialVAE has no goal input). Latent draws ``z = loc + std * eps`` use per-scene noise
(``scene_noise``) instead of the global RNG, so the robot-absent counterfactual sees the same draws.
"""
from __future__ import annotations

import torch

from simplenavsim.core.geometry import block_wall_crossings
from simplenavsim.core.state import PedestrianState
from simplenavsim.pedestrians.base import PedestrianModel, reference_velocity
from simplenavsim.pedestrians.scene_noise import SceneNoise
from simplenavsim.pedestrians.social_force import resolve_robot_contact

PAD = 1e9
SLOTS = 64
Z_DIM = 32


class _FixedNoiseNormal:
    def __init__(self, dist, eps):
        self.mean, self._std, self._eps = dist.mean, dist.stddev, eps

    def sample(self):
        return self.mean + self._std * self._eps


class _PZ(torch.nn.Module):
    """Wraps the model's prior ``p_z`` so that ``sample()`` uses supplied noise ``eps [N, horizon, z]``."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.eps, self.t = inner, None, 0

    def forward(self, h):
        dist = self.inner(h)
        eps = self.eps[:, self.t].to(dist.mean.dtype)
        self.t += 1
        return _FixedNoiseNormal(dist, eps)


def _derivative(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-step difference along dim -2 (``[..., T, 2]``); a segment's first step takes the forward
    difference, isolated steps 0 (``forecasting_representation._derivatives``, per_step_difference)."""
    back = torch.zeros_like(values)
    back[..., 1:, :] = values[..., 1:, :] - values[..., :-1, :]
    has_back = torch.zeros_like(valid)
    has_back[..., 1:] = valid[..., 1:] & valid[..., :-1]
    fwd = torch.zeros_like(values)
    fwd[..., :-1, :] = values[..., 1:, :] - values[..., :-1, :]
    has_fwd = torch.zeros_like(valid)
    has_fwd[..., :-1] = valid[..., :-1] & valid[..., 1:]
    out = torch.where(has_back[..., None], back, torch.where(has_fwd[..., None], fwd, torch.zeros_like(values)))
    return torch.where(valid[..., None], out, torch.zeros_like(values))


def official_state(xy: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``[..., T, 2]`` -> ``[..., T, 6]`` (x, y, vx, vy, ax, ay), ``1e9`` where not observed."""
    vel = _derivative(xy, valid)
    acc = _derivative(vel, valid)
    out = torch.cat([xy, vel, acc], -1)
    return torch.where(valid[..., None], out, torch.full_like(out, PAD))


class SocialVaeCrowdModel(PedestrianModel):
    name = "socialvae_crowd"

    def __init__(self, checkpoint: str = "steps", *, device: str = "cpu", include_robot: bool = True, seed: int = 0,
                 history: int = 8, dt_model: float = 0.4, execute: int = 4, chunk: int = 16384) -> None:
        from forecast_bench.predict_socialvae import load_model

        self.device = torch.device(device)
        self.model = load_model(checkpoint, str(self.device))
        self.model.p_z = _PZ(self.model.p_z)
        self.horizon = int(self.model.horizon)
        self.include_robot, self.seed, self.history, self.dt_model = include_robot, int(seed), int(history), float(dt_model)
        self.execute, self.chunk = int(execute), int(chunk)

    def reset(self, batch):
        state = super().reset(batch)
        B, P = batch.ped_mask.shape
        if P > SLOTS:
            raise ValueError(f"{P} pedestrians exceed the noise bank ({SLOTS})")
        self.stride = int(round(self.dt_model / batch.dt))
        self.replan_every = self.stride * self.execute
        rounds = batch.steps // self.replan_every + 2
        self.noise = SceneNoise(rounds, SLOTS, (self.horizon, Z_DIM), salt=self.seed)
        table, rows = self.noise.bank(batch.names, batch.ped_ref.device)
        self.innovations = table[:, :, :P][rows]                                       # [B, R, P, H, Z]
        self.round = -1
        self.buffer = [(state.pos.clone(), state.active.clone())]
        self.robot_buffer = []
        self.forecast = None                                                          # [B, P, H, 2]
        self.have = torch.zeros(B, P, dtype=torch.bool, device=batch.ped_ref.device)
        self.plan = torch.zeros_like(state.pos)
        self.age = torch.zeros(B, P, dtype=torch.long, device=batch.ped_ref.device)
        self.eligible = torch.zeros(B, P, dtype=torch.bool, device=batch.ped_ref.device)
        return state

    def _frames(self, buffer):
        idx = [len(buffer) - 1 - self.stride * (self.history - 1 - i) for i in range(self.history)]
        return [buffer[max(0, j)] for j in idx], [j >= 0 for j in idx]

    def _predict(self, batch, robot, robot_present):
        """Forecast ``[B, P, H, 2]`` for every pedestrian valid at the last observed step (``have``)."""
        B, P = batch.ped_mask.shape
        frames, avail = self._frames(self.buffer)
        xy = torch.stack([f[0] for f in frames], 2)                                  # [B, P, T, 2]
        valid = torch.stack([f[1] & a for f, a in zip(frames, avail)], 2)
        if self.include_robot:
            rframes = self._frames(self.robot_buffer)[0] if self.robot_buffer else [robot.pos] * self.history
            rxy = torch.stack(rframes, 1)[:, None]                                   # [B, 1, T, 2]
            rvalid = robot_present[:, None, None].expand(B, 1, self.history).clone()
            xy, valid = torch.cat([xy, rxy], 1), torch.cat([valid, rvalid], 1)
        N = xy.shape[1]
        dev = self.device
        xy, valid = xy.to(dev).float(), valid.to(dev)
        target = valid[:, :P, -1] & batch.ped_mask.to(dev)                            # [B, P]
        forecast = torch.zeros(B, P, self.horizon, 2, device=dev)
        if not bool(target.any()):
            return forecast.to(batch.ped_ref.device), target.to(batch.ped_ref.device)
        # own history: back-fill before the first observed step (agents valid at the last step)
        first = valid.float().argmax(-1)                                              # [B, N]
        start = torch.gather(xy, 2, first[..., None, None].expand(B, N, 1, 2))
        own = official_state(torch.where(valid[..., None], xy, start), torch.ones_like(valid))   # [B, N, T, 6]
        usable = (valid[..., 1:] & valid[..., :-1]).any(-1) & valid[..., -1]          # neighbour present now
        neigh = official_state(xy, valid)
        neigh = torch.where(usable[..., None, None], neigh, torch.full_like(neigh, PAD))
        b_idx, p_idx = target.nonzero(as_tuple=True)
        eps_all = self.innovations[:, self.round].to(dev)                            # [B, P, H, Z]
        eye = torch.eye(N, dtype=torch.bool, device=dev)
        out = []
        with torch.no_grad():
            for a in range(0, len(b_idx), self.chunk):
                b, p = b_idx[a:a + self.chunk], p_idx[a:a + self.chunk]
                x = own[b, p].transpose(0, 1)                                         # [T, n, 6]
                nb = neigh[b]                                                         # [n, N, T, 6]
                nb = torch.where(eye[p][..., None, None], torch.full_like(nb, PAD), nb)
                nb = nb.permute(2, 0, 1, 3).contiguous()                              # [T, n, N, 6]
                self.model.p_z.eps, self.model.p_z.t = eps_all[b, p], 0
                pred = self.model(x, nb, n_predictions=1)[0]                         # [H, n, 2]
                out.append(pred.transpose(0, 1).float())
        forecast[b_idx, p_idx] = torch.nan_to_num(torch.cat(out), nan=0.0)
        forecast = torch.where(target[..., None, None], forecast, xy[:, :P, -1:, :].expand_as(forecast))
        return forecast.to(batch.ped_ref.device), target.to(batch.ped_ref.device)

    def step(self, state, batch, k, robot, robot_radius, robot_present) -> PedestrianState:
        K = batch.steps
        kk = min(k, K - 1)
        spawn = (self.first == k) & batch.ped_mask & ~state.active & ~state.done
        leave = state.active & (k > self.last)
        active = (state.active & ~leave) | spawn
        self.age = torch.where(spawn, torch.zeros_like(self.age), self.age + state.active.long())
        warm = self.age < self.history * self.stride
        if (k - 1) % self.replan_every == 0:
            self.round += 1
            self.forecast, self.have = self._predict(batch, robot, robot_present)
            # hand-over from the reference happens only here, from a forecast of the current history
            self.eligible = state.active & ~warm
        if (k - 1) % self.stride == 0:
            j = ((k - 1) % self.replan_every) // self.stride                         # model step within the plan
            self.target = self.forecast[:, :, j]
        # walk the rest of the way to this model step's target in equal steps (a pedestrian handed over from its
        # reference mid-step starts from where it is, so it does not jump)
        remaining = self.stride - (k - 1) % self.stride
        self.plan = torch.where(self.have[..., None], (self.target - state.pos) / remaining, torch.zeros_like(state.pos))
        driven = self.eligible & ~spawn & self.have
        pos = torch.where(driven[..., None], state.pos + self.plan, batch.ped_ref[:, :, kk])
        blocked = block_wall_crossings(state.pos, pos, batch.segments, batch.segment_mask & batch.ped_walls[:, None])
        pos = torch.where(driven[..., None], blocked, pos)
        pos = torch.where(active[..., None], pos, state.pos)
        vel = (pos - state.pos) / batch.dt
        vel = torch.where(spawn[..., None], reference_velocity(batch, kk), vel)
        pos, vel = resolve_robot_contact(pos, vel, batch, robot, robot_radius, robot_present)
        vel = torch.where(active[..., None], vel, 0.0)
        self.buffer.append((pos.clone(), active.clone()))
        self.robot_buffer.append(robot.pos.clone())
        keep = (self.history - 1) * self.stride + 1
        self.buffer, self.robot_buffer = self.buffer[-keep:], self.robot_buffer[-keep:]
        return PedestrianState(pos, vel, active, state.done | leave)
