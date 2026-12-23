# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Policy export utilities (compatible with Humanoid-Gym's exporter)."""

from __future__ import annotations

import copy
import os

import torch


def export_policy_as_jit(actor_critic, path: str, filename: str = "policy_1.pt"):
    """Export the actor MLP as a TorchScript module."""
    os.makedirs(path, exist_ok=True)
    model = copy.deepcopy(actor_critic.actor).to("cpu")
    traced_script_module = torch.jit.script(model)
    save_path = os.path.join(path, filename)
    traced_script_module.save(save_path)
    print(f"[INFO] Exported policy as JIT script to: {save_path}")
    return save_path
