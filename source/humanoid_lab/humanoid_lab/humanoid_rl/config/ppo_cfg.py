# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration classes for Humanoid-Gym's PPO runner (XBot-L defaults)."""

from __future__ import annotations

from isaaclab.utils import configclass


@configclass
class HumanoidPolicyCfg:
    init_noise_std: float = 1.0
    actor_hidden_dims: list[int] = [512, 256, 128]
    critic_hidden_dims: list[int] = [768, 256, 128]


@configclass
class HumanoidAlgorithmCfg:
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.001
    num_learning_epochs: int = 2
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-5
    schedule: str = "adaptive"
    gamma: float = 0.994
    lam: float = 0.9
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0


@configclass
class HumanoidRunnerParamsCfg:
    policy_class_name: str = "ActorCritic"
    algorithm_class_name: str = "PPO"
    num_steps_per_env: int = 60
    max_iterations: int = 3001
    save_interval: int = 100
    experiment_name: str = "XBot_ppo"
    run_name: str = ""
    logger: str = "tensorboard"
    # load / resume
    resume: bool = False
    load_run: int | str = -1
    checkpoint: int | str = -1


@configclass
class HumanoidPPORunnerCfg:
    seed: int = 5
    runner_class_name: str = "OnPolicyRunner"
    policy: HumanoidPolicyCfg = HumanoidPolicyCfg()
    algorithm: HumanoidAlgorithmCfg = HumanoidAlgorithmCfg()
    runner: HumanoidRunnerParamsCfg = HumanoidRunnerParamsCfg()
