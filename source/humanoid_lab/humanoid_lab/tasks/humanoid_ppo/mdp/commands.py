# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity command term for the XBot-L task."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class XBotVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command with the legacy small-command dead-zone."""

    cfg: "XBotVelocityCommandCfg"

    def _resample_command(self, env_ids: Sequence[int] | slice):
        super()._resample_command(env_ids)
        # Legacy behavior: zero out tiny linear commands (norm <= 0.2 m/s).
        self.vel_command_b[env_ids, :2] *= (
            torch.norm(self.vel_command_b[env_ids, :2], dim=1) > 0.2
        ).unsqueeze(1)


@configclass
class XBotVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = XBotVelocityCommand
