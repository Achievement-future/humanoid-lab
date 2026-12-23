# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for the XBot-L task (single-step; history/noise handled by wrapper)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .common import (
    compute_ref_dof_pos,
    get_base_ang_vel_b,
    get_base_euler_xyz,
    get_base_lin_vel_b,
    get_command_input,
    get_contact_mask,
    get_default_joint_pos,
    get_gait_phase,
    get_joint_pos,
    get_joint_vel,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def xbot_policy_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Single-step policy observation (47D, unscaled by clip/noise)."""
    # Keep the legacy timing: rewards on the next step see the reference state computed here.
    ref = compute_ref_dof_pos(env)
    env._xbot_ref_dof_pos = ref

    command_input = get_command_input(env)
    q = (get_joint_pos(env) - get_default_joint_pos(env)) * env.cfg.obs_dof_pos_scale
    dq = get_joint_vel(env) * env.cfg.obs_dof_vel_scale
    actions = env.action_manager.action
    ang_vel = get_base_ang_vel_b(env) * env.cfg.obs_ang_vel_scale
    euler = get_base_euler_xyz(env) * env.cfg.obs_quat_scale
    return torch.cat((command_input, q, dq, actions, ang_vel, euler), dim=-1)


def xbot_critic_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Single-step privileged observation (73D)."""
    ref = compute_ref_dof_pos(env)
    command_input = get_command_input(env)
    joint_pos = get_joint_pos(env)
    default_pos = get_default_joint_pos(env)
    q = (joint_pos - default_pos) * env.cfg.obs_dof_pos_scale
    dq = get_joint_vel(env) * env.cfg.obs_dof_vel_scale
    actions = env.action_manager.action
    diff = joint_pos - ref
    base_lin_vel = get_base_lin_vel_b(env) * env.cfg.obs_lin_vel_scale
    base_ang_vel = get_base_ang_vel_b(env) * env.cfg.obs_ang_vel_scale
    euler = get_base_euler_xyz(env) * env.cfg.obs_quat_scale
    stance_mask = get_gait_phase(env)
    contact_mask = get_contact_mask(env)
    return torch.cat(
        (
            command_input,
            q,
            dq,
            actions,
            diff,
            base_lin_vel,
            base_ang_vel,
            euler,
            env.rand_push_force[:, :2],
            env.rand_push_torque,
            env.xbot_frictions,
            env.xbot_body_mass / 30.0,
            stance_mask,
            contact_mask,
        ),
        dim=-1,
    )
