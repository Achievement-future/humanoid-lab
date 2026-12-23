# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""VecEnv adapter reproducing Humanoid-Gym's observation history, noise and action transforms."""

from __future__ import annotations

from typing import Union

import torch

from ..vec_env import VecEnv


class XBotVecEnvWrapper(VecEnv):
    """Wrap ``XBotLEnv`` with legacy Humanoid-Gym observation/action processing."""

    def __init__(self, env):
        self.env = env
        self.num_envs = env.unwrapped.num_envs
        self.device = env.unwrapped.device
        self.max_episode_length = env.unwrapped.max_episode_length

        cfg = env.unwrapped.cfg
        self.cfg = cfg
        self.frame_stack = cfg.frame_stack
        self.c_frame_stack = cfg.c_frame_stack
        self.num_actions = env.unwrapped.action_manager.total_action_dim

        self.num_one_step_obs = env.unwrapped.observation_manager.group_obs_dim["policy"][0]
        self.num_one_step_privileged_obs = env.unwrapped.observation_manager.group_obs_dim["critic"][0]
        self.num_obs = self.num_one_step_obs * self.frame_stack
        self.num_privileged_obs = self.num_one_step_privileged_obs * self.c_frame_stack

        self.obs_history = torch.zeros(
            (self.num_envs, self.frame_stack, self.num_one_step_obs),
            dtype=torch.float32,
            device=self.device,
        )
        self.critic_history = torch.zeros(
            (self.num_envs, self.c_frame_stack, self.num_one_step_privileged_obs),
            dtype=torch.float32,
            device=self.device,
        )
        self.obs_buf = self.obs_history.reshape(self.num_envs, -1)
        self.privileged_obs_buf = self.critic_history.reshape(self.num_envs, -1)

        # Previous applied actions (clipped raw actions), used for action delay mix.
        self.last_actions = torch.zeros(
            (self.num_envs, self.num_actions), dtype=torch.float32, device=self.device
        )

        # Legacy per-dimension observation noise std.
        noise_vec = torch.zeros(self.num_one_step_obs, device=self.device)
        noise_vec[5:17] = cfg.noise_dof_pos * cfg.obs_dof_pos_scale
        noise_vec[17:29] = cfg.noise_dof_vel * cfg.obs_dof_vel_scale
        noise_vec[41:44] = cfg.noise_ang_vel * cfg.obs_ang_vel_scale
        noise_vec[44:47] = cfg.noise_quat * cfg.obs_quat_scale
        self.noise_scale_vec = noise_vec

        self.reset()

    def __str__(self):
        return f"<{type(self).__name__}{self.env}>"

    def __repr__(self):
        return str(self)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self.unwrapped.episode_length_buf = value

    def get_observations(self) -> torch.Tensor:
        return self.obs_buf

    def get_privileged_observations(self) -> Union[torch.Tensor, None]:
        return self.privileged_obs_buf

    def _process_policy_obs(self, obs_single: torch.Tensor) -> torch.Tensor:
        obs = obs_single
        if self.cfg.add_noise:
            obs = obs + torch.randn_like(obs) * self.noise_scale_vec * self.cfg.noise_level
        return obs.clamp(-self.cfg.clip_observations, self.cfg.clip_observations)

    def _reset_histories(self, obs_single: torch.Tensor, critic_single: torch.Tensor, env_ids=None):
        policy_now = self._process_policy_obs(obs_single)
        critic_now = critic_single.clamp(-self.cfg.clip_observations, self.cfg.clip_observations)
        if env_ids is None:
            env_ids = slice(None)
        self.obs_history[env_ids] = 0.0
        self.critic_history[env_ids] = 0.0
        self.obs_history[env_ids, -1, :] = policy_now[env_ids]
        self.critic_history[env_ids, -1, :] = critic_now[env_ids]
        self.obs_buf = self.obs_history.reshape(self.num_envs, -1)
        self.privileged_obs_buf = self.critic_history.reshape(self.num_envs, -1)

    def reset(self):
        obs_dict, _ = self.env.reset()
        obs_single = obs_dict["policy"]
        critic_single = obs_dict["critic"]
        self.last_actions.zero_()
        self._reset_histories(obs_single, critic_single)
        return self.obs_buf, self.privileged_obs_buf

    def step(self, actions: torch.Tensor):
        device = self.device
        actions = torch.as_tensor(actions, device=device, dtype=torch.float32)
        # Legacy action clipping / delay / multiplicative noise.
        actions = torch.clip(actions, -self.cfg.clip_actions, self.cfg.clip_actions)
        delay = torch.rand((self.num_envs, 1), device=device) * self.cfg.action_delay
        actions = (1.0 - delay) * actions + delay * self.last_actions
        actions = actions + self.cfg.action_noise * torch.randn_like(actions) * actions
        actions = torch.clip(actions, -self.cfg.clip_actions, self.cfg.clip_actions)
        self.last_actions = actions.clone()

        obs_dict, reward, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)

        # Bootstrapping flag consumed by the PPO runner.
        infos = dict(extras)
        infos["time_outs"] = truncated

        # Map reward-manager episode logs to legacy episode keys (rew_<name>).
        log = infos.get("log", {})
        ep_info = {}
        for key, value in log.items():
            if key.startswith("Episode_Reward/"):
                ep_info["rew_" + key.split("/", 1)[1]] = value
        infos["episode"] = ep_info

        # Legacy only_positive_rewards clips total reward (episode sums remain un-clipped).
        if self.cfg.only_positive_rewards:
            reward = reward.clamp(min=0.0)

        obs_single = obs_dict["policy"]
        critic_single = obs_dict["critic"]
        policy_now = self._process_policy_obs(obs_single)
        critic_now = critic_single.clamp(-self.cfg.clip_observations, self.cfg.clip_observations)

        # Shift history and append the newest observation.
        if self.frame_stack > 1:
            self.obs_history[:, :-1, :] = self.obs_history[:, 1:, :].clone()
        self.obs_history[:, -1, :] = policy_now
        if self.c_frame_stack > 1:
            self.critic_history[:, :-1, :] = self.critic_history[:, 1:, :].clone()
        self.critic_history[:, -1, :] = critic_now

        done_mask = (terminated | truncated).bool()
        if done_mask.any():
            done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
            self.obs_history[done_ids] = 0.0
            self.critic_history[done_ids] = 0.0
            self.obs_history[done_ids, -1, :] = policy_now[done_ids]
            self.critic_history[done_ids, -1, :] = critic_now[done_ids]
            self.last_actions[done_ids] = 0.0

        self.obs_buf = self.obs_history.reshape(self.num_envs, -1)
        self.privileged_obs_buf = self.critic_history.reshape(self.num_envs, -1)
        return self.obs_buf, self.privileged_obs_buf, reward, dones, infos

    def close(self):
        return self.env.close()
