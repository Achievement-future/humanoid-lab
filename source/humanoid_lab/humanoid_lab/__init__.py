# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""IsaacLab 3.0 port of Humanoid-Gym (XBot-L PPO)."""

import os
from pathlib import Path

# Repository root that contains ``resources/robots/XBot`` etc.
HUMANOID_GYM_ROOT_DIR = os.environ.get(
    "HUMANOID_GYM_ROOT_DIR",
    str(Path(__file__).resolve().parents[3]),
)

# Register Gym environments.
from .tasks import *  # noqa: E402, F401, F403
