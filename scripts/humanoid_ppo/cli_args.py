# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import os
import random
import re


def add_humanoid_ppo_args(parser: argparse.ArgumentParser):
    """Add Humanoid-Gym compatible RL runner/logging arguments."""
    arg_group = parser.add_argument_group("humanoid_ppo", description="Arguments for Humanoid-Gym PPO runner.")
    arg_group.add_argument("--experiment_name", type=str, default=None, help="Experiment folder name under logs/.")
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix for log directory.")
    arg_group.add_argument("--resume", action="store_true", default=False, help="Resume training from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Run folder to resume/play from (-1 = latest).")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path or iteration number.")
    arg_group.add_argument(
        "--logger",
        type=str,
        default=None,
        choices={"tensorboard", "wandb", "neptune"},
        help="Logger type (migrated runner currently logs to TensorBoard).",
    )
    arg_group.add_argument("--log_project_name", type=str, default=None, help="Project name for wandb/neptune.")


def update_humanoid_ppo_cfg(agent_cfg, args_cli: argparse.Namespace):
    """Apply CLI overrides to the nested HumanoidPPORunnerCfg structure."""
    if getattr(args_cli, "seed", None) is not None:
        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg.seed = args_cli.seed
    runner = agent_cfg.runner
    if getattr(args_cli, "resume", False):
        runner.resume = True
    if getattr(args_cli, "load_run", None) is not None:
        runner.load_run = args_cli.load_run
    if getattr(args_cli, "checkpoint", None) is not None:
        runner.checkpoint = args_cli.checkpoint
    if getattr(args_cli, "run_name", None) is not None:
        runner.run_name = args_cli.run_name
    if getattr(args_cli, "experiment_name", None) is not None:
        runner.experiment_name = args_cli.experiment_name
    if getattr(args_cli, "logger", None) is not None:
        runner.logger = args_cli.logger
    return agent_cfg


def checkpoint_pattern(checkpoint) -> str:
    """Convert legacy checkpoint number/path setting to a regex for get_checkpoint_path."""
    if checkpoint in (None, -1, "-1"):
        return r"model_.*\.pt"
    checkpoint_str = str(checkpoint)
    if checkpoint_str.isdigit():
        return rf"model_{checkpoint_str}\.pt"
    return checkpoint_str.split("/")[-1].split("\\")[-1]


def _natural_key(name: str):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def resolve_humanoid_checkpoint(log_root_path: str, load_run=-1, checkpoint=-1) -> str:
    """Resolve a Humanoid-Gym style checkpoint path (ignores the ``exported`` folder)."""
    if checkpoint not in (None, -1, "-1", "") and os.path.isfile(str(checkpoint)):
        return os.path.abspath(str(checkpoint))
    if not os.path.isdir(log_root_path):
        raise ValueError(f"Log directory does not exist: {log_root_path}")
    runs = [
        d
        for d in os.listdir(log_root_path)
        if os.path.isdir(os.path.join(log_root_path, d)) and d != "exported"
    ]
    if not runs:
        raise ValueError(f"No runs found in directory: {log_root_path}")
    runs.sort(key=_natural_key)
    if load_run in (None, -1, "-1", ""):
        run_path = os.path.join(log_root_path, runs[-1])
    else:
        run_str = str(load_run)
        if os.path.isdir(run_str):
            run_path = run_str
        elif os.path.isdir(os.path.join(log_root_path, run_str)):
            run_path = os.path.join(log_root_path, run_str)
        else:
            # allow regex / prefix matching like IsaacLab's get_checkpoint_path
            matches = [r for r in runs if re.match(run_str, r)]
            if not matches:
                raise ValueError(f"No runs in '{log_root_path}' match '{run_str}'.")
            run_path = os.path.join(log_root_path, matches[-1])
    if checkpoint in (None, -1, "-1", ""):
        models = [
            f for f in os.listdir(run_path) if f.startswith("model_") and f.endswith(".pt")
        ]
        if not models:
            raise ValueError(f"No checkpoints found in directory: {run_path}")
        models.sort(key=_natural_key)
        model = models[-1]
    else:
        ckpt = str(checkpoint)
        if ckpt.isdigit():
            model = f"model_{ckpt}.pt"
        else:
            model = os.path.basename(ckpt)
        if not os.path.isfile(os.path.join(run_path, model)):
            raise ValueError(f"Checkpoint '{model}' not found in directory: {run_path}")
    return os.path.join(run_path, model)
