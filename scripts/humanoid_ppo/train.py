# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the Humanoid-Gym XBot-L PPO policy with IsaacLab 3.0."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from isaaclab.app import add_launcher_args, launch_simulation

import cli_args  # isort: skip

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from humanoid_lab.humanoid_rl.config import HumanoidPPORunnerCfg

parser = argparse.ArgumentParser(description="Train Humanoid-Gym XBot-L PPO agent with IsaacLab.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Humanoid-XBotL-Velocity", help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="humanoid_ppo_cfg", help="Name of the RL agent config entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--max_iterations", type=int, default=None, help="Maximum training iterations.")
parser.add_argument("--headless", action="store_true", default=False, help=argparse.SUPPRESS)
cli_args.add_humanoid_ppo_args(parser)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

"""Rest everything follows."""

import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import resolve_task_config

import humanoid_lab.tasks  # noqa: F401
from humanoid_lab.humanoid_rl import OnPolicyRunner, XBotVecEnvWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: HumanoidPPORunnerCfg):
    """Train with the migrated Humanoid-Gym PPO runner."""
    agent_cfg = cli_args.update_humanoid_ppo_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.runner.max_iterations = args_cli.max_iterations

    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", agent_cfg.runner.experiment_name))
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    log_dir = datetime.now().strftime("%b%d_%H-%M-%S")
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.runner.run_name:
        log_dir += "_" + agent_cfg.runner.run_name
    log_dir = os.path.join(log_root_path, log_dir)
    env_cfg.log_dir = log_dir

    # create IsaacLab environment and adapt it for Humanoid-Gym PPO.
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = XBotVecEnvWrapper(env)

    print("[INFO] Environment wrapped successfully")
    print(f"[INFO] num_envs: {env.num_envs}")
    print(f"[INFO] num_one_step_obs: {env.num_one_step_obs}")
    print(f"[INFO] frame_stack: {env.frame_stack}")
    print(f"[INFO] num_obs (total): {env.num_obs}")
    print(f"[INFO] num_one_step_privileged_obs: {env.num_one_step_privileged_obs}")
    print(f"[INFO] c_frame_stack: {env.c_frame_stack}")
    print(f"[INFO] num_privileged_obs (total): {env.num_privileged_obs}")
    print(f"[INFO] num_actions: {env.num_actions}")

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=env_cfg.sim.device)

    if agent_cfg.runner.resume:
        resume_path = cli_args.resolve_humanoid_checkpoint(
            log_root_path, agent_cfg.runner.load_run, agent_cfg.runner.checkpoint
        )
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path, load_optimizer=False, map_location=env_cfg.sim.device)

    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    start_time = time.time()
    runner.learn(num_learning_iterations=agent_cfg.runner.max_iterations, init_at_random_ep_len=True)
    print(f"Training time: {round(time.time() - start_time, 2)} seconds")
    env.close()


if __name__ == "__main__":
    import humanoid_lab.tasks  # noqa: F401

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
