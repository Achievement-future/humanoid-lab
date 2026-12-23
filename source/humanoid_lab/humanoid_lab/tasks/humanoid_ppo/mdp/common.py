# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared helpers for the XBot-L MDP terms (ported from Humanoid-Gym)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from humanoid_lab.assets.xbot import XBOT_JOINT_NAMES

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.sensors import ContactSensor
    from isaaclab.envs import ManagerBasedRLEnv


FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
KNEE_BODY_NAMES = ["left_knee_link", "right_knee_link"]
BASE_BODY_NAME = "base_link"


def _ordered_body_ids(all_names: list[str], wanted: list[str]) -> torch.Tensor:
    """Resolve ordered body ids, allowing exact name or unique substring fallback."""
    ids = []
    for name in wanted:
        if name in all_names:
            ids.append(all_names.index(name))
            continue
        matches = [i for i, n in enumerate(all_names) if name in n]
        if len(matches) != 1:
            raise ValueError(
                f"Could not uniquely resolve body '{name}' from {all_names}. Matches: {matches}"
            )
        ids.append(matches[0])
    return torch.tensor(ids, dtype=torch.long)


def get_joint_ids(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Joint ids ordered like the original Humanoid-Gym joint list."""
    ids = getattr(env, "_xbot_joint_ids", None)
    if ids is None:
        asset: Articulation = env.scene["robot"]
        ids, _ = asset.find_joints(XBOT_JOINT_NAMES, preserve_order=True)
        ids = torch.tensor(ids, dtype=torch.long, device=env.device)
        env._xbot_joint_ids = ids
    return ids


def get_feet_body_ids(env: ManagerBasedRLEnv) -> torch.Tensor:
    ids = getattr(env, "_xbot_feet_body_ids", None)
    if ids is None:
        asset: Articulation = env.scene["robot"]
        ids = _ordered_body_ids(list(asset.body_names), FOOT_BODY_NAMES).to(env.device)
        env._xbot_feet_body_ids = ids
    return ids


def get_knee_body_ids(env: ManagerBasedRLEnv) -> torch.Tensor:
    ids = getattr(env, "_xbot_knee_body_ids", None)
    if ids is None:
        asset: Articulation = env.scene["robot"]
        ids = _ordered_body_ids(list(asset.body_names), KNEE_BODY_NAMES).to(env.device)
        env._xbot_knee_body_ids = ids
    return ids


def get_base_body_id(env: ManagerBasedRLEnv) -> int:
    id_ = getattr(env, "_xbot_base_body_id", None)
    if id_ is None:
        asset: Articulation = env.scene["robot"]
        id_ = _ordered_body_ids(list(asset.body_names), [BASE_BODY_NAME]).to(env.device)
        env._xbot_base_body_id = id_
    return int(id_.item())


def get_contact_body_ids(env: ManagerBasedRLEnv, wanted: list[str]) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors["contact_forces"]
    return _ordered_body_ids(list(sensor.body_names), wanted).to(env.device)


def get_feet_contact_ids(env: ManagerBasedRLEnv) -> torch.Tensor:
    ids = getattr(env, "_xbot_feet_contact_ids", None)
    if ids is None:
        ids = get_contact_body_ids(env, FOOT_BODY_NAMES)
        env._xbot_feet_contact_ids = ids
    return ids


def get_feet_contact_forces(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Net contact forces on feet, shape (N, 2, 3), in world frame."""
    sensor: ContactSensor = env.scene.sensors["contact_forces"]
    return sensor.data.net_normal_forces_w.torch[:, get_feet_contact_ids(env), :]


def get_contact_forces_for_bodies(env: ManagerBasedRLEnv, wanted: list[str]) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors["contact_forces"]
    ids = get_contact_body_ids(env, wanted)
    return sensor.data.net_normal_forces_w.torch[:, ids, :]


def get_joint_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset: Articulation = env.scene["robot"]
    return asset.data.joint_pos.torch[:, get_joint_ids(env)]


def get_joint_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset: Articulation = env.scene["robot"]
    return asset.data.joint_vel.torch[:, get_joint_ids(env)]


def get_default_joint_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset: Articulation = env.scene["robot"]
    return asset.data.default_joint_pos.torch[:, get_joint_ids(env)]


def get_base_lin_vel_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset: Articulation = env.scene["robot"]
    return asset.data.root_lin_vel_b.torch


def get_base_ang_vel_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset: Articulation = env.scene["robot"]
    return asset.data.root_ang_vel_b.torch


def get_projected_gravity_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset: Articulation = env.scene["robot"]
    return asset.data.projected_gravity_b.torch


def get_base_euler_xyz(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset: Articulation = env.scene["robot"]
    quat = asset.data.root_quat_w.torch
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(quat)
    euler = torch.stack((roll, pitch, yaw), dim=1)
    euler = torch.where(euler > torch.pi, euler - 2.0 * torch.pi, euler)
    return euler


def get_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    cycle_time = env.cfg.cycle_time
    return env.episode_length_buf * env.step_dt / cycle_time


def get_gait_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return stance mask of shape (N, 2): 1 = stance, 0 = swing (left, right)."""
    phase = get_phase(env)
    sin_pos = torch.sin(2.0 * torch.pi * phase)
    stance_mask = torch.zeros((env.num_envs, 2), device=env.device)
    stance_mask[:, 0] = (sin_pos >= 0).float()
    stance_mask[:, 1] = (sin_pos < 0).float()
    stance_mask[torch.abs(sin_pos) < 0.1] = 1.0
    return stance_mask


def compute_ref_dof_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference joint positions used by joint_pos / privileged observations/rewards."""
    phase = get_phase(env)
    sin_pos = torch.sin(2.0 * torch.pi * phase)
    sin_pos_l = sin_pos.clone()
    sin_pos_r = sin_pos.clone()
    ref = torch.zeros((env.num_envs, len(XBOT_JOINT_NAMES)), device=env.device)
    scale_1 = env.cfg.target_joint_pos_scale
    scale_2 = 2.0 * scale_1
    sin_pos_l[sin_pos_l > 0] = 0.0
    ref[:, 2] = sin_pos_l * scale_1  # left_leg_pitch_joint
    ref[:, 3] = sin_pos_l * scale_2  # left_knee_joint
    ref[:, 4] = sin_pos_l * scale_1  # left_ankle_pitch_joint
    sin_pos_r[sin_pos_r < 0] = 0.0
    ref[:, 8] = sin_pos_r * scale_1  # right_leg_pitch_joint
    ref[:, 9] = sin_pos_r * scale_2  # right_knee_joint
    ref[:, 10] = sin_pos_r * scale_1  # right_ankle_pitch_joint
    ref[torch.abs(sin_pos) < 0.1] = 0.0
    return ref


def get_command_input(env: ManagerBasedRLEnv) -> torch.Tensor:
    """5D command input: [sin(phase), cos(phase), vx*2, vy*2, wz*1]."""
    phase = get_phase(env)
    sin_pos = torch.sin(2.0 * torch.pi * phase).unsqueeze(1)
    cos_pos = torch.cos(2.0 * torch.pi * phase).unsqueeze(1)
    command = env.command_manager.get_command("base_velocity")[:, :3]
    command_scaled = command * torch.tensor(
        [env.cfg.obs_lin_vel_scale, env.cfg.obs_lin_vel_scale, env.cfg.obs_ang_vel_scale],
        device=env.device,
        dtype=command.dtype,
    )
    return torch.cat((sin_pos, cos_pos, command_scaled), dim=1)


def get_ref_dof_pos_cached(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference joint positions from the most recent observation computation (legacy timing)."""
    ref = getattr(env, "_xbot_ref_dof_pos", None)
    if ref is None:
        return torch.zeros((env.num_envs, len(XBOT_JOINT_NAMES)), device=env.device)
    return ref


def get_contact_mask(env: ManagerBasedRLEnv) -> torch.Tensor:
    forces = get_feet_contact_forces(env)
    return (forces[:, :, 2] > 5.0).float()
