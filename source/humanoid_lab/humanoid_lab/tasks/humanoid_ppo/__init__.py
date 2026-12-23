# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

# Register the migrated Humanoid-Gym XBot-L tasks.
gym.register(
    id="Humanoid-XBotL-Velocity",
    entry_point="humanoid_lab.envs:XBotLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_env_cfg:XBotLEnvCfg",
        "humanoid_ppo_cfg": (
            "humanoid_lab.tasks.humanoid_ppo.agents.humanoid_ppo_cfg:XBotLPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Humanoid-XBotL-Velocity-Play",
    entry_point="humanoid_lab.envs:XBotLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_env_cfg:XBotLPlayEnvCfg",
        "humanoid_ppo_cfg": (
            "humanoid_lab.tasks.humanoid_ppo.agents.humanoid_ppo_cfg:XBotLPPORunnerCfg"
        ),
    },
)

# Backwards-compatible aliases for the original Humanoid-Gym task name.
gym.register(
    id="humanoid_ppo",
    entry_point="humanoid_lab.envs:XBotLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_env_cfg:XBotLEnvCfg",
        "humanoid_ppo_cfg": (
            "humanoid_lab.tasks.humanoid_ppo.agents.humanoid_ppo_cfg:XBotLPPORunnerCfg"
        ),
    },
)

gym.register(
    id="humanoid_ppo_play",
    entry_point="humanoid_lab.envs:XBotLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_env_cfg:XBotLPlayEnvCfg",
        "humanoid_ppo_cfg": (
            "humanoid_lab.tasks.humanoid_ppo.agents.humanoid_ppo_cfg:XBotLPPORunnerCfg"
        ),
    },
)
