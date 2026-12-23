# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms for the XBot-L task (ported from Humanoid-Gym)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from .common import get_base_body_id

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def finalize_xbot_randomization(
    env: ManagerBasedEnv,
    env_ids,
    friction_range: tuple[float, float] = (0.1, 2.0),
):
    """Record per-env friction/mass values used by privileged observations.

    Called as a startup event after the built-in material/mass randomizers.
    """
    num_envs = env.num_envs
    env.xbot_frictions = math_utils.sample_uniform(
        friction_range[0], friction_range[1], (num_envs, 1), env.device
    )
    asset = env.scene["robot"]
    # Ensure the mass buffer reflects the randomization applied earlier in startup.
    masses = asset.data.body_mass.torch
    base_id = get_base_body_id(env)
    env.xbot_body_mass = masses[:, base_id : base_id + 1].clone()


def push_xbot_robots(
    env: ManagerBasedEnv,
    env_ids,
    max_push_vel_xy: float = 0.2,
    max_push_ang_vel: float = 0.4,
):
    """Global push event matching Humanoid-Gym's _push_robots()."""
    asset = env.scene["robot"]
    num_envs = env.num_envs
    device = env.device

    rand_xy = math_utils.sample_uniform(-max_push_vel_xy, max_push_vel_xy, (num_envs, 2), device)
    rand_ang = math_utils.sample_uniform(-max_push_ang_vel, max_push_ang_vel, (num_envs, 3), device)

    # Preserve world z linear velocity, overwrite x/y linear and xyz angular velocities.
    lin_vel_w = asset.data.root_lin_vel_w.torch.clone()
    lin_vel_w[:, :2] = rand_xy
    root_vel_w = torch.cat((lin_vel_w, rand_ang), dim=-1)
    asset.write_root_velocity_to_sim_index(root_velocity=root_vel_w, env_ids=slice(None))

    env.rand_push_force[:, :2] = rand_xy
    env.rand_push_force[:, 2] = 0.0
    env.rand_push_torque[:] = rand_ang
