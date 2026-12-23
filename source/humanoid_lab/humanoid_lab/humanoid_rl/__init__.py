# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import importlib

_LAZY = {
    "OnPolicyRunner": ".ppo.on_policy_runner",
    "ActorCritic": ".ppo.actor_critic",
    "PPO": ".ppo.ppo",
    "RolloutStorage": ".ppo.rollout_storage",
    "XBotVecEnvWrapper": ".wrappers.xbot_vec_env_wrapper",
    "VecEnv": ".vec_env",
    "HumanoidPPORunnerCfg": ".config.ppo_cfg",
    "HumanoidPolicyCfg": ".config.ppo_cfg",
    "HumanoidAlgorithmCfg": ".config.ppo_cfg",
    "HumanoidRunnerParamsCfg": ".config.ppo_cfg",
}


def __getattr__(name: str):
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
