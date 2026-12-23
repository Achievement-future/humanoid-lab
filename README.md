# Humanoid-Lab

Humanoid-Lab is an **IsaacLab 3.0** port of [Humanoid-Gym](https://github.com/roboterax/humanoid-gym), focused on training and evaluating the RobotEra **XBot-L** humanoid locomotion policy with PPO.

This repository is a fork of the original Humanoid-Gym project. The original Isaac Gym Preview 4 code and installation script have been removed from this fork; the migrated implementation lives in the `humanoid_lab` IsaacLab extension package under `source/humanoid_lab/` and uses the existing IsaacLab 3.0 environment. The original project remains available at [roboterax/humanoid-gym](https://github.com/roboterax/humanoid-gym) for the legacy Isaac Gym workflow and MuJoCo sim-to-sim scripts.

## Original Project Reference

- **Original project:** [Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer](https://sites.google.com/view/humanoid-gym/)
- **Original repository:** https://github.com/roboterax/humanoid-gym
- **Paper:** [arXiv:2404.05695](https://arxiv.org/abs/2404.05695)
- **Original authors:** Xinyang Gu*, Yen-Jen Wang*, Jianyu Chen (corresponding author)
- **Organization:** RobotEra Technology

This fork preserves the original XBot-L task design, observation layout, reward definition, PPO configuration, and robot resources, while replacing the Isaac Gym runtime with IsaacLab 3.0 / Isaac Sim.

## What Is Included

- IsaacLab 3.0 task environment for XBot-L velocity tracking:
  - policy observation: 47 dimensions per frame, 15-frame stack = 705 dimensions
  - critic observation: 73 dimensions per frame, 3-frame stack = 219 dimensions
  - 12 actuated leg joints and the original 22 reward terms
  - legacy observation noise, action delay/noise, positive-reward clipping, domain randomization, push perturbations, and timeout handling
- PPO runner and actor-critic architecture matching the original Humanoid-Gym configuration
- Local flat terrain generation (no Nucleus asset download required at runtime)
- Training, playback, resume, and TorchScript policy export scripts

## Requirements

- IsaacLab 3.0 (Isaac Sim 5.x) environment, for example an existing virtual environment at `D:\Isaaclab\IsaacLab\.venv`
- NVIDIA GPU; the default `num_envs=1024` is intended for 8 GB GPUs and can be reduced to 512/256 if needed
- No Isaac Gym installation is required

## Installation

Run from the repository root:

```powershell
..\Isaaclab\.venv\Scripts\activate

# Install this repository's IsaacLab extension in editable mode
python -m pip install -e source\humanoid_lab --no-deps
```

The XBot-L URDF and meshes are stored in `resources/robots/XBot/`. The repository root is located automatically from the package path; set `HUMANOID_GYM_ROOT_DIR` if the repository is moved.

## Usage

```powershell
# Train the XBot-L PPO policy
python scripts\humanoid_ppo\train.py --task Humanoid-XBotL-Velocity --headless --num_envs 1024

# Quick smoke test
python scripts\humanoid_ppo\train.py --task Humanoid-XBotL-Velocity --headless --num_envs 16 --max_iterations 1

# Play a checkpoint and export a TorchScript policy
python scripts\humanoid_ppo\play.py --task Humanoid-XBotL-Velocity-Play --headless --max_steps 1200
```

Exported policies are written to:

```text
logs/<experiment_name>/exported/policies/policy_1.pt
```

Registered tasks:

- `Humanoid-XBotL-Velocity` — training task
- `Humanoid-XBotL-Velocity-Play` — playback task (`num_envs=1`, fixed forward command)
- `humanoid_ppo` / `humanoid_ppo_play` — legacy task-name aliases

See [使用说明和迁移参考.md](使用说明和迁移参考.md) for detailed command-line arguments, checkpoint selection, implementation notes, and validation results.

## Differences from the Original Project

- Uses IsaacLab `ManagerBasedRLEnv` and an XBot-L `ArticulationCfg` instead of Isaac Gym.
- Keeps the original PPO algorithm, actor/critic architecture, and rollout storage unchanged; the runner only removes the hard wandb dependency and updates checkpoint loading for the current PyTorch version.
- Uses locally generated flat terrain to avoid runtime dependency on IsaacLab's Nucleus-hosted ground plane asset.
- Defaults to `num_envs=1024` instead of 4096 for an 8 GB GPU.
- Legacy Isaac Gym source code and scripts (`humanoid/`, root `setup.py`) are not included in this fork. The exported TorchScript policy keeps the legacy output path and format for compatibility with the upstream sim-to-sim workflow.

## Repository Structure

```text
source/humanoid_lab/        IsaacLab extension package
  humanoid_lab/
    assets/                 XBot-L URDF/actuator configuration
    envs/                   XBotLEnv (IsaacLab env with legacy buffers)
    humanoid_rl/            Humanoid-Gym PPO runner and vec-env wrapper
    tasks/humanoid_ppo/     Manager-based task, MDP terms, and PPO config
scripts/humanoid_ppo/       Training/playback entry scripts
resources/robots/XBot/      XBot-L URDF, meshes, and original assets
logs/                       Example exported policy
使用说明和迁移参考.md        Detailed Chinese usage and migration notes
```

## Citation

If you use this project or the original Humanoid-Gym work, please cite:

```bibtex
@article{gu2024humanoid,
  title={Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer},
  author={Gu, Xinyang and Wang, Yen-Jen and Chen, Jianyu},
  journal={arXiv preprint arXiv:2404.05695},
  year={2024}
}

@inproceedings{gu2024advancing,
  title={Advancing Humanoid Locomotion: Mastering Challenging Terrains with Denoising World Model Learning},
  author={Gu, Xinyang and Wang, Yen-Jen and Zhu, Xiang and Shi, Chengming and Guo, Yanjiang and Liu, Yichen and Chen, Jianyu},
  booktitle={Robotics: Science and Systems},
  year={2024},
  url={https://enriquecoronadozu.github.io/rssproceedings2024/rss20/p058.pdf}
}
```

## Acknowledgment

This fork is based on [Humanoid-Gym](https://github.com/roboterax/humanoid-gym). The original implementation relies on resources from the [legged_gym](https://github.com/leggedrobotics/legged_gym) and [rsl_rl](https://github.com/leggedrobotics/rsl_rl) projects, created by the Robotic Systems Lab at ETH Zurich. The port uses IsaacLab 3.0 and Isaac Sim. Original license and copyright notices are preserved in [LICENSE](LICENSE).
