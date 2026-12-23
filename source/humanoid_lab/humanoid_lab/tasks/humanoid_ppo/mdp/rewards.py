# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for the XBot-L task, ported from Humanoid-Gym's XBotLFreeEnv."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .common import (
    BASE_BODY_NAME,
    get_base_ang_vel_b,
    get_base_euler_xyz,
    get_base_lin_vel_b,
    get_contact_forces_for_bodies,
    get_default_joint_pos,
    get_feet_body_ids,
    get_feet_contact_forces,
    get_gait_phase,
    get_joint_pos,
    get_joint_vel,
    get_knee_body_ids,
    get_projected_gravity_b,
    get_ref_dof_pos_cached,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _feet_contact(env: ManagerBasedRLEnv) -> torch.Tensor:
    return get_feet_contact_forces(env)[:, :, 2] > 5.0


def joint_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    diff = get_joint_pos(env) - get_ref_dof_pos_cached(env)
    return torch.exp(-2.0 * torch.norm(diff, dim=1)) - 0.2 * torch.norm(diff, dim=1).clamp(0.0, 0.5)


def feet_clearance(env: ManagerBasedRLEnv) -> torch.Tensor:
    contact = _feet_contact(env)
    asset = env.scene["robot"]
    feet_z = asset.data.body_pos_w.torch[:, get_feet_body_ids(env), 2] - 0.05
    delta_z = feet_z - env.xbot_last_feet_z
    env.xbot_feet_height += delta_z
    env.xbot_last_feet_z = feet_z

    swing_mask = 1.0 - get_gait_phase(env)
    rew_pos = torch.abs(env.xbot_feet_height - env.cfg.target_feet_height) < 0.01
    rew_pos = torch.sum(rew_pos * swing_mask, dim=1)
    env.xbot_feet_height *= ~contact
    return rew_pos


def feet_contact_number(env: ManagerBasedRLEnv) -> torch.Tensor:
    contact = _feet_contact(env)
    stance_mask = get_gait_phase(env).bool()
    reward = torch.where(contact == stance_mask, torch.ones_like(contact, dtype=torch.float32), -0.3)
    return torch.mean(reward, dim=1)


def feet_air_time(env: ManagerBasedRLEnv) -> torch.Tensor:
    contact = _feet_contact(env)
    stance_mask = get_gait_phase(env).bool()
    contact_filt = contact | stance_mask | env.xbot_last_contacts
    env.xbot_last_contacts = contact
    first_contact = (env.xbot_feet_air_time > 0.0) * contact_filt
    env.xbot_feet_air_time += env.step_dt
    air_time = env.xbot_feet_air_time.clamp(0.0, 0.5) * first_contact.float()
    env.xbot_feet_air_time *= ~contact_filt
    return air_time.sum(dim=1)


def foot_slip(env: ManagerBasedRLEnv) -> torch.Tensor:
    contact = _feet_contact(env)
    asset = env.scene["robot"]
    foot_vel = asset.data.body_lin_vel_w.torch[:, get_feet_body_ids(env), :2]
    foot_speed_norm = torch.norm(foot_vel, dim=2)
    rew = torch.sqrt(foot_speed_norm) * contact.float()
    return torch.sum(rew, dim=1)


def feet_distance(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset = env.scene["robot"]
    foot_pos = asset.data.body_pos_w.torch[:, get_feet_body_ids(env), :2]
    foot_dist = torch.norm(foot_pos[:, 0, :] - foot_pos[:, 1, :], dim=1)
    fd = env.cfg.min_dist
    max_df = env.cfg.max_dist
    d_min = torch.clamp(foot_dist - fd, -0.5, 0.0)
    d_max = torch.clamp(foot_dist - max_df, 0.0, 0.5)
    return (torch.exp(-torch.abs(d_min) * 100.0) + torch.exp(-torch.abs(d_max) * 100.0)) / 2.0


def knee_distance(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset = env.scene["robot"]
    knee_pos = asset.data.body_pos_w.torch[:, get_knee_body_ids(env), :2]
    knee_dist = torch.norm(knee_pos[:, 0, :] - knee_pos[:, 1, :], dim=1)
    fd = env.cfg.min_dist
    max_df = env.cfg.max_dist / 2.0
    d_min = torch.clamp(knee_dist - fd, -0.5, 0.0)
    d_max = torch.clamp(knee_dist - max_df, 0.0, 0.5)
    return (torch.exp(-torch.abs(d_min) * 100.0) + torch.exp(-torch.abs(d_max) * 100.0)) / 2.0


def feet_contact_forces(env: ManagerBasedRLEnv) -> torch.Tensor:
    forces = get_feet_contact_forces(env)
    max_force = env.cfg.max_contact_force
    return torch.sum((torch.norm(forces, dim=-1) - max_force).clip(0.0, 400.0), dim=1)


def tracking_lin_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    commands = env.command_manager.get_command("base_velocity")
    base_lin_vel = get_base_lin_vel_b(env)
    lin_vel_error = torch.sum(torch.square(commands[:, :2] - base_lin_vel[:, :2]), dim=1)
    return torch.exp(-lin_vel_error * env.cfg.tracking_sigma)


def tracking_ang_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    commands = env.command_manager.get_command("base_velocity")
    base_ang_vel = get_base_ang_vel_b(env)
    ang_vel_error = torch.square(commands[:, 2] - base_ang_vel[:, 2])
    return torch.exp(-ang_vel_error * env.cfg.tracking_sigma)


def vel_mismatch_exp(env: ManagerBasedRLEnv) -> torch.Tensor:
    base_lin_vel = get_base_lin_vel_b(env)
    base_ang_vel = get_base_ang_vel_b(env)
    lin_mismatch = torch.exp(-torch.square(base_lin_vel[:, 2]) * 10.0)
    ang_mismatch = torch.exp(-torch.norm(base_ang_vel[:, :2], dim=1) * 5.0)
    return (lin_mismatch + ang_mismatch) / 2.0


def low_speed(env: ManagerBasedRLEnv) -> torch.Tensor:
    commands = env.command_manager.get_command("base_velocity")
    base_lin_vel = get_base_lin_vel_b(env)
    absolute_speed = torch.abs(base_lin_vel[:, 0])
    absolute_command = torch.abs(commands[:, 0])
    speed_too_low = absolute_speed < 0.5 * absolute_command
    speed_too_high = absolute_speed > 1.2 * absolute_command
    speed_desired = ~(speed_too_low | speed_too_high)
    sign_mismatch = torch.sign(base_lin_vel[:, 0]) != torch.sign(commands[:, 0])

    reward = torch.zeros_like(base_lin_vel[:, 0])
    reward[speed_too_low] = -1.0
    reward[speed_too_high] = 0.0
    reward[speed_desired] = 1.2
    reward[sign_mismatch] = -2.0
    return reward * (commands[:, 0].abs() > 0.1)


def track_vel_hard(env: ManagerBasedRLEnv) -> torch.Tensor:
    commands = env.command_manager.get_command("base_velocity")
    base_lin_vel = get_base_lin_vel_b(env)
    base_ang_vel = get_base_ang_vel_b(env)
    lin_vel_error = torch.norm(commands[:, :2] - base_lin_vel[:, :2], dim=1)
    lin_vel_error_exp = torch.exp(-lin_vel_error * 10.0)
    ang_vel_error = torch.abs(commands[:, 2] - base_ang_vel[:, 2])
    ang_vel_error_exp = torch.exp(-ang_vel_error * 10.0)
    linear_error = 0.2 * (lin_vel_error + ang_vel_error)
    return (lin_vel_error_exp + ang_vel_error_exp) / 2.0 - linear_error


def default_joint_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    joint_diff = get_joint_pos(env) - get_default_joint_pos(env)
    left_yaw_roll = joint_diff[:, :2]
    right_yaw_roll = joint_diff[:, 6:8]
    yaw_roll = torch.norm(left_yaw_roll, dim=1) + torch.norm(right_yaw_roll, dim=1)
    yaw_roll = torch.clamp(yaw_roll - 0.1, 0.0, 50.0)
    return torch.exp(-yaw_roll * 100.0) - 0.01 * torch.norm(joint_diff, dim=1)


def orientation(env: ManagerBasedRLEnv) -> torch.Tensor:
    quat_mismatch = torch.exp(-torch.sum(torch.abs(get_base_euler_xyz(env)[:, :2]), dim=1) * 10.0)
    orientation_term = torch.exp(-torch.norm(get_projected_gravity_b(env)[:, :2], dim=1) * 20.0)
    return (quat_mismatch + orientation_term) / 2.0


def base_height(env: ManagerBasedRLEnv) -> torch.Tensor:
    stance_mask = get_gait_phase(env)
    asset = env.scene["robot"]
    feet_z = asset.data.body_pos_w.torch[:, get_feet_body_ids(env), 2]
    measured_heights = torch.sum(feet_z * stance_mask, dim=1) / torch.sum(stance_mask, dim=1)
    base_height_value = asset.data.root_pos_w.torch[:, 2] - (measured_heights - 0.05)
    return torch.exp(-torch.abs(base_height_value - env.cfg.base_height_target) * 100.0)


def base_acc(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset = env.scene["robot"]
    root_vel = torch.cat(
        (asset.data.root_lin_vel_w.torch, asset.data.root_ang_vel_w.torch), dim=-1
    )
    root_acc = env.xbot_last_root_vel - root_vel
    return torch.exp(-torch.norm(root_acc, dim=1) * 3.0)


def action_smoothness(env: ManagerBasedRLEnv) -> torch.Tensor:
    actions = env.action_manager.action
    last_actions = env.action_manager.prev_action
    last_last_actions = env._xbot_pre_prev_action
    term_1 = torch.sum(torch.square(last_actions - actions), dim=1)
    term_2 = torch.sum(torch.square(actions + last_last_actions - 2.0 * last_actions), dim=1)
    term_3 = 0.05 * torch.sum(torch.abs(actions), dim=1)
    return term_1 + term_2 + term_3


def torques(env: ManagerBasedRLEnv) -> torch.Tensor:
    asset = env.scene["robot"]
    from .common import get_joint_ids

    applied_torque = asset.data.applied_torque.torch[:, get_joint_ids(env)]
    return torch.sum(torch.square(applied_torque), dim=1)


def dof_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.sum(torch.square(get_joint_vel(env)), dim=1)


def dof_acc(env: ManagerBasedRLEnv) -> torch.Tensor:
    current = get_joint_vel(env)
    return torch.sum(torch.square((env.xbot_last_dof_vel - current) / env.step_dt), dim=1)


def collision(env: ManagerBasedRLEnv) -> torch.Tensor:
    forces = get_contact_forces_for_bodies(env, [BASE_BODY_NAME])
    return torch.sum((torch.norm(forces, dim=-1) > 0.1).float(), dim=1)
