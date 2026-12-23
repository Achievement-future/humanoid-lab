# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from humanoid_lab.humanoid_rl.config import HumanoidPPORunnerCfg


@configclass
class XBotLPPORunnerCfg(HumanoidPPORunnerCfg):
    """XBot-L PPO configuration matching Humanoid-Gym's XBotLCfgPPO."""

    pass
