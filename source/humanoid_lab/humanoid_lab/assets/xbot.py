# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Asset configuration for the ROBOTERA XBot-L humanoid (ported from Humanoid-Gym)."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UrdfConverterCfg
from isaaclab.utils import configclass

from humanoid_lab import HUMANOID_GYM_ROOT_DIR

# Old joint order used by the original Humanoid-Gym policy / observation layout.
XBOT_JOINT_NAMES = [
    "left_leg_roll_joint",
    "left_leg_yaw_joint",
    "left_leg_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_leg_roll_joint",
    "right_leg_yaw_joint",
    "right_leg_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

XBOT_URDF_PATH = os.path.join(
    HUMANOID_GYM_ROOT_DIR, "resources", "robots", "XBot", "urdf", "XBot-L.urdf"
)


@configclass
class XBotArticulationCfg(ArticulationCfg):
    """Articulation config with metadata used by the deploy export utilities."""

    joint_sdk_names: list[str] | None = None
    soft_joint_pos_limit_factor: float = 1.0


@configclass
class XBotUrdfFileCfg(sim_utils.UrdfFileCfg):
    """URDF spawner matching the original Humanoid-Gym import options."""

    fix_base: bool = False
    merge_fixed_joints: bool = True
    replace_cylinders_with_capsules: bool = False
    activate_contact_sensors: bool = True
    joint_drive: UrdfConverterCfg.JointDriveCfg = UrdfConverterCfg.JointDriveCfg(
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
    )
    rigid_props: sim_utils.RigidBodyPropertiesCfg = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        retain_accelerations=False,
        linear_damping=0.0,
        angular_damping=0.0,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
        max_depenetration_velocity=1.0,
    )
    articulation_props: sim_utils.ArticulationRootPropertiesCfg = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=True,
        solver_position_iteration_count=4,
        solver_velocity_iteration_count=1,
    )


XBOT_L_CFG = XBotArticulationCfg(
    spawn=XBotUrdfFileCfg(
        asset_path=XBOT_URDF_PATH,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.95),
        joint_pos={
            "left_leg_roll_joint": 0.0,
            "left_leg_yaw_joint": 0.0,
            "left_leg_pitch_joint": 0.0,
            "left_knee_joint": 0.0,
            "left_ankle_pitch_joint": 0.0,
            "left_ankle_roll_joint": 0.0,
            "right_leg_roll_joint": 0.0,
            "right_leg_yaw_joint": 0.0,
            "right_leg_pitch_joint": 0.0,
            "right_knee_joint": 0.0,
            "right_ankle_pitch_joint": 0.0,
            "right_ankle_roll_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "leg_roll": IdealPDActuatorCfg(
            joint_names_expr=[".*leg_roll_joint"],
            stiffness=200.0,
            damping=10.0,
            actuator_effort_limit=0.85 * 100.0,
        ),
        "leg_yaw": IdealPDActuatorCfg(
            joint_names_expr=[".*leg_yaw_joint"],
            stiffness=200.0,
            damping=10.0,
            actuator_effort_limit=0.85 * 100.0,
        ),
        "leg_pitch": IdealPDActuatorCfg(
            joint_names_expr=[".*leg_pitch_joint"],
            stiffness=350.0,
            damping=10.0,
            actuator_effort_limit=0.85 * 250.0,
        ),
        "knee": IdealPDActuatorCfg(
            joint_names_expr=[".*knee_joint"],
            stiffness=350.0,
            damping=10.0,
            actuator_effort_limit=0.85 * 250.0,
        ),
        "ankle": IdealPDActuatorCfg(
            joint_names_expr=[".*ankle_pitch_joint", ".*ankle_roll_joint"],
            stiffness=15.0,
            damping=10.0,
            actuator_effort_limit=0.85 * 100.0,
        ),
    },
    joint_sdk_names=XBOT_JOINT_NAMES,
)
