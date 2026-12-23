# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms for the XBot-L task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .common import BASE_BODY_NAME, get_contact_forces_for_bodies

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def xbot_time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Match legacy timeout condition (episode_length_buf > max_episode_length)."""
    return env.episode_length_buf > env.max_episode_length


def xbot_base_contact(env: ManagerBasedRLEnv, threshold: float = 1.0) -> torch.Tensor:
    """Terminate when the norm of contact force on base_link exceeds threshold."""
    forces = get_contact_forces_for_bodies(env, [BASE_BODY_NAME])
    return torch.any(torch.norm(forces, dim=-1) > threshold, dim=1)
