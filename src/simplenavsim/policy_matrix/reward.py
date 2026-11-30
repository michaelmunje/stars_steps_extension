"""The reward shared by every training simulator (identical weights in every row of the matrix).

Distances to people are surface to surface (robot disc to pedestrian disc), per simulation step
(0.1 s), over the robot's live steps (start to the end of its episode). ``T_MAX`` = 30 s time limit.

Episode-level objective (CMA-ES; also validation selection for every learner):

    J = SPL - 2 C - 1.0 I - 0.2 Pz - 0.3 T - 1.0 D

* ``SPL``: success x straight-line distance to the goal circle / max(that, path driven) (Francis et al.);
* ``C``: 1 if the episode ended in a collision (pedestrian or static obstacle);
* ``I``: intimate-zone rate, share of live steps with a pedestrian closer than 0.45 m;
* ``Pz``: personal-zone rate, share of live steps with a pedestrian closer than 1.2 m;
* ``T``: episode time / 30 s (1 on failure);
* ``D``: counterfactual disruption ``disruption_local`` (``core.metrics``): for every pedestrian that came
  within 3 m of the robot, its mean displacement between the run with the robot and the run without it
  (same scene, same simulator, same per-scene noise) over the steps it is within 3 m, averaged over those
  pedestrians (metres). It is 0 by construction in Replay, where pedestrians never react.

Per-step reward (PPO), summed over each 1 s decision:

    r_k = 1.0 progress_k - (1.0 i_k + 0.2 p_k + 0.3 + 1.0 d_k) dt / T_MAX
          + [success at k] SPL - 2 [collision at k]

* ``progress_k = (dist_{k-1} - dist_k) / route``, route = max(1 m, straight-line distance to the goal circle);
* ``i_k`` / ``p_k``: 1 if the nearest pedestrian is closer than 0.45 m / 1.2 m at step k;
* ``d_k``: mean over pedestrians within 3 m of the robot at step k (and present in both runs) of the
  with-vs-without-robot displacement (m); the per-step form of ``D``;
* the penalties are the episode rates integrated over time and normalised by the 30 s limit, so an
  episode's per-step penalties sum to (time spent in the condition) / 30 s.
"""
from __future__ import annotations

import torch

from simplenavsim.core.metrics import INTIMATE_DISTANCE

PERSONAL_DISTANCE = 1.2          # SEAN 2.0 personal zone (m)
LOCAL_RADIUS = 3.0               # disruption_local's neighbourhood (m)
T_MAX = 30.0
EPISODE_WEIGHTS = {"SPL": 1.0, "C": -2.0, "intimate_violation_rate": -1.0, "personal_violation_rate": -0.2,
                   "normalized_time": -0.3, "disruption_local": -1.0}
STEP_WEIGHTS = {"progress": 1.0, "success_spl": 1.0, "collision": -2.0, "intimate": -1.0, "personal": -0.2,
                "time": -0.3, "disruption": -1.0}


def _nearest_gap(run, batch, robot_radius):
    B, K = run.robot_v.shape
    live = torch.arange(K, device=run.robot_v.device)[None] <= run.end_step[:, None]
    rel = run.robot_pose[:, None, :, :2] - run.ped_pos
    gap = torch.linalg.norm(rel, dim=-1) - batch.ped_radius[..., None] - robot_radius
    gap = torch.where(run.ped_active & live[:, None], gap, torch.full_like(gap, float("inf")))
    return gap.min(dim=1).values, live                                              # [B, K]


def extra_metrics(run, batch, robot_radius: float) -> dict[str, torch.Tensor]:
    """``personal_violation_rate``: share of the robot's live steps with a pedestrian closer than 1.2 m."""
    nearest, live = _nearest_gap(run, batch, robot_radius)
    count = live.float().sum(-1).clamp(min=1)
    return {"personal_violation_rate": ((nearest < PERSONAL_DISTANCE) & live).float().sum(-1) / count}


def episode_objective(metrics: dict[str, torch.Tensor]) -> torch.Tensor:
    return sum(w * torch.nan_to_num(metrics[k]) for k, w in EPISODE_WEIGHTS.items())


def step_disruption(run, cf, local_radius: float = LOCAL_RADIUS) -> torch.Tensor:
    """``[B, K]`` mean with-vs-without-robot displacement of the pedestrians near the robot (0 if none)."""
    both = run.ped_active & cf.ped_active
    disp = torch.linalg.norm(run.ped_pos - cf.ped_pos, dim=-1)
    near = torch.linalg.norm(run.ped_pos - run.robot_pose[:, None, :, :2], dim=-1) < local_radius
    m = (both & near).float()
    return (disp * m).sum(1) / m.sum(1).clamp(min=1)


def step_rewards(run, cf, batch, robot_radius: float, goal_tolerance: float, spl: torch.Tensor) -> torch.Tensor:
    """Per-step reward ``[B, K]``: entry k is the reward of the transition into step k (0 for k = 0 and
    after the episode ended)."""
    B, K = run.robot_v.shape
    dt = run.dt
    nearest, live = _nearest_gap(run, batch, robot_radius)
    goal = batch.robot_goal
    dist = torch.linalg.norm(run.robot_pose[..., :2] - goal[:, None], dim=-1)          # [B, K]
    route = (torch.linalg.norm(goal - batch.robot_start[:, :2], dim=-1) - goal_tolerance).clamp(min=1.0)
    progress = torch.zeros_like(dist)
    progress[:, 1:] = (dist[:, :-1] - dist[:, 1:]) / route[:, None]
    w = STEP_WEIGHTS
    penalty = (-w["intimate"] * (nearest < INTIMATE_DISTANCE).float() - w["personal"] * (nearest < PERSONAL_DISTANCE).float()
               - w["time"] - w["disruption"] * step_disruption(run, cf)) * dt / T_MAX
    r = w["progress"] * progress - penalty
    rows = torch.arange(B, device=r.device)
    terminal = torch.zeros(B, device=r.device)
    terminal = terminal + w["success_spl"] * spl * run.success.float()
    terminal = terminal + w["collision"] * (run.ped_collision | run.obstacle_collision).float()
    r[rows, run.end_step] += terminal
    live_tr = live.clone()
    live_tr[:, 0] = False
    return r * live_tr
