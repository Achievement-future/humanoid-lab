# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play/export a trained Humanoid-Gym XBot-L PPO checkpoint in IsaacLab 3.0."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from isaaclab.app import add_launcher_args, launch_simulation

import cli_args  # isort: skip

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from humanoid_lab.humanoid_rl.config import HumanoidPPORunnerCfg

parser = argparse.ArgumentParser(description="Play Humanoid-Gym XBot-L PPO checkpoint with IsaacLab.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument(
    "--task", type=str, default="Humanoid-XBotL-Velocity-Play", help="Name of the play task."
)
parser.add_argument(
    "--agent", type=str, default="humanoid_ppo_cfg", help="Name of the RL agent config entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--max_steps", type=int, default=1200, help="Steps to run before exiting (-1 = unlimited).")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--headless", action="store_true", default=False, help=argparse.SUPPRESS)
cli_args.add_humanoid_ppo_args(parser)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# Play always resolves from a checkpoint.
args_cli.resume = False
sys.argv = [sys.argv[0]] + hydra_args

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import torch
from isaaclab_tasks.utils import resolve_task_config

import humanoid_lab.tasks  # noqa: F401
from humanoid_lab.humanoid_rl import OnPolicyRunner, XBotVecEnvWrapper
from humanoid_lab.utils import export_policy_as_jit

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _resolve_checkpoint(log_root_path: str, load_run, checkpoint) -> str:
    return cli_args.resolve_humanoid_checkpoint(log_root_path, load_run, checkpoint)


def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: HumanoidPPORunnerCfg):
    agent_cfg = cli_args.update_humanoid_ppo_cfg(agent_cfg, args_cli)
    agent_cfg.runner.resume = True
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", agent_cfg.runner.experiment_name))
    resume_path = _resolve_checkpoint(log_root_path, agent_cfg.runner.load_run, agent_cfg.runner.checkpoint)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = XBotVecEnvWrapper(env)

    print("[INFO] Environment wrapped successfully")
    print(f"[INFO] num_envs: {env.num_envs}")
    print(f"[INFO] num_one_step_obs: {env.num_one_step_obs}")
    print(f"[INFO] num_obs (total): {env.num_obs}")
    print(f"[INFO] num_privileged_obs (total): {env.num_privileged_obs}")
    print(f"[INFO] num_actions: {env.num_actions}")

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env_cfg.sim.device)
    runner.load(resume_path, load_optimizer=False, map_location=env_cfg.sim.device)
    policy = runner.get_inference_policy(device=env_cfg.sim.device)

    # Export JIT policy to the legacy Humanoid-Gym path expected by sim2sim/deploy:
    # logs/<experiment_name>/exported/policies/policy_1.pt
    export_dir = os.path.join(log_root_path, "exported", "policies")
    export_policy_as_jit(runner.alg.actor_critic, export_dir)

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    max_steps = args_cli.max_steps
    step = 0
    print("[INFO] Starting playback...")
    while env.unwrapped.sim.is_running():
        start = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, privileged_obs, rewards, dones, infos = env.step(actions)
        step += 1
        if max_steps >= 0 and step >= max_steps:
            break
        sleep_time = dt - (time.time() - start)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)
    env.close()


if __name__ == "__main__":
    import humanoid_lab.tasks  # noqa: F401

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
