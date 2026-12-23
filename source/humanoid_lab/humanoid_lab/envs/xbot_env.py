# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""IsaacLab ManagerBasedRLEnv subclass for XBot-L (legacy Humanoid-Gym timing/buffers)."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv

from humanoid_lab.assets.xbot import XBOT_JOINT_NAMES
from humanoid_lab.tasks.humanoid_ppo.mdp.common import get_joint_ids


class XBotLEnv(ManagerBasedRLEnv):
    """Manager-based environment preserving Humanoid-Gym stateful buffers and timing."""

    def load_managers(self):
        self._init_xbot_buffers()
        super().load_managers()

    def _init_xbot_buffers(self):
        num_envs = self.num_envs
        device = self.device
        joint_dim = len(XBOT_JOINT_NAMES)
        self._xbot_pre_prev_action = torch.zeros((num_envs, joint_dim), dtype=torch.float32, device=device)
        self.xbot_last_dof_vel = torch.zeros((num_envs, joint_dim), dtype=torch.float32, device=device)
        self.xbot_last_root_vel = torch.zeros((num_envs, 6), dtype=torch.float32, device=device)
        self.xbot_feet_air_time = torch.zeros((num_envs, 2), dtype=torch.float32, device=device)
        self.xbot_last_contacts = torch.zeros((num_envs, 2), dtype=torch.bool, device=device)
        self.xbot_feet_height = torch.zeros((num_envs, 2), dtype=torch.float32, device=device)
        self.xbot_last_feet_z = torch.full((num_envs, 2), 0.05, dtype=torch.float32, device=device)
        self.rand_push_force = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        self.rand_push_torque = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        # Startup event finalizes these with sampled values; fill safe defaults for obs dim probing.
        self.xbot_frictions = torch.full((num_envs, 1), 0.6, dtype=torch.float32, device=device)
        self.xbot_body_mass = torch.full((num_envs, 1), 10.0, dtype=torch.float32, device=device)
        self._xbot_ref_dof_pos = torch.zeros((num_envs, joint_dim), dtype=torch.float32, device=device)
        self._xbot_joint_ids = None
        self._xbot_feet_body_ids = None
        self._xbot_knee_body_ids = None
        self._xbot_base_body_id = None
        self._xbot_feet_contact_ids = None

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.xbot_feet_air_time[env_ids] = 0.0
        self.xbot_last_dof_vel[env_ids] = 0.0

    def step(self, action: torch.Tensor):
        # Capture action two steps ago (legacy ``last_last_actions``) before ActionManager shifts.
        self._xbot_pre_prev_action = self.action_manager.prev_action.clone()

        obs, reward, terminated, truncated, extras = super().step(action)

        asset = self.scene["robot"]
        joint_ids = get_joint_ids(self)
        self.xbot_last_dof_vel[:] = asset.data.joint_vel.torch[:, joint_ids]
        self.xbot_last_root_vel[:] = torch.cat(
            (asset.data.root_lin_vel_w.torch, asset.data.root_ang_vel_w.torch), dim=-1
        )
        # Envs reset during this step have zero velocity/acceleration history in the legacy env.
        done_ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.xbot_last_dof_vel[done_ids] = 0.0
            self.xbot_last_root_vel[done_ids] = 0.0
        return obs, reward, terminated, truncated, extras
