# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""IsaacLab environment configuration for the Humanoid-Gym XBot-L PPO task."""

from __future__ import annotations

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysicsCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from isaaclab_physx.physics import PhysxCfg

from humanoid_lab.assets.xbot import XBOT_JOINT_NAMES, XBOT_L_CFG
from humanoid_lab.tasks.humanoid_ppo import mdp


@configclass
class XBotSceneCfg(InteractiveSceneCfg):
    """Scene for the XBot-L humanoid on a flat plane."""

    # Local generated flat terrain (avoids IsaacLab's Nucleus-downloaded default plane asset).
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=terrain_gen.TerrainGeneratorCfg(
            size=(200.0, 200.0),
            num_rows=1,
            num_cols=1,
            curriculum=False,
            use_cache=False,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
            },
        ),
        use_terrain_origins=False,
        env_spacing=3.0,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=0.6,
            dynamic_friction=0.6,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    robot = XBOT_L_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=1,
        track_air_time=False,
        debug_vis=False,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0),
    )


@configclass
class CommandsCfg:
    base_velocity = mdp.XBotVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 8.0),
        heading_command=True,
        heading_control_stiffness=0.5,
        rel_standing_envs=0.0,
        rel_heading_envs=1.0,
        debug_vis=False,
        ranges=mdp.XBotVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.6),
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-1.0, 1.0),
            heading=(-3.14, 3.14),
        ),
    )


@configclass
class ActionsCfg:
    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=XBOT_JOINT_NAMES,
        preserve_order=True,
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        obs = ObsTerm(func=mdp.xbot_policy_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        obs = ObsTerm(func=mdp.xbot_critic_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    joint_pos = RewTerm(func=mdp.joint_pos, weight=1.6)
    feet_clearance = RewTerm(func=mdp.feet_clearance, weight=1.0)
    feet_contact_number = RewTerm(func=mdp.feet_contact_number, weight=1.2)
    feet_air_time = RewTerm(func=mdp.feet_air_time, weight=1.0)
    foot_slip = RewTerm(func=mdp.foot_slip, weight=-0.05)
    feet_distance = RewTerm(func=mdp.feet_distance, weight=0.2)
    knee_distance = RewTerm(func=mdp.knee_distance, weight=0.2)
    feet_contact_forces = RewTerm(func=mdp.feet_contact_forces, weight=-0.01)
    tracking_lin_vel = RewTerm(func=mdp.tracking_lin_vel, weight=1.2)
    tracking_ang_vel = RewTerm(func=mdp.tracking_ang_vel, weight=1.1)
    vel_mismatch_exp = RewTerm(func=mdp.vel_mismatch_exp, weight=0.5)
    low_speed = RewTerm(func=mdp.low_speed, weight=0.2)
    track_vel_hard = RewTerm(func=mdp.track_vel_hard, weight=0.5)
    default_joint_pos = RewTerm(func=mdp.default_joint_pos, weight=0.5)
    orientation = RewTerm(func=mdp.orientation, weight=1.0)
    base_height = RewTerm(func=mdp.base_height, weight=0.2)
    base_acc = RewTerm(func=mdp.base_acc, weight=0.2)
    action_smoothness = RewTerm(func=mdp.action_smoothness, weight=-0.002)
    torques = RewTerm(func=mdp.torques, weight=-1.0e-5)
    dof_vel = RewTerm(func=mdp.dof_vel, weight=-5.0e-4)
    dof_acc = RewTerm(func=mdp.dof_acc, weight=-1.0e-7)
    collision = RewTerm(func=mdp.collision, weight=-1.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.xbot_time_out, time_out=True)
    base_contact = DoneTerm(func=mdp.xbot_base_contact, params={"threshold": 1.0})


@configclass
class CurriculumCfg:
    pass


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.1, 2.0),
            "dynamic_friction_range": (0.1, 2.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-5.0, 5.0),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    finalize_randomization = EventTerm(
        func=mdp.finalize_xbot_randomization,
        mode="startup",
        params={"friction_range": (0.1, 2.0)},
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
        },
    )
    push_robot = EventTerm(
        func=mdp.push_xbot_robots,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        is_global_time=True,
        params={"max_push_vel_xy": 0.2, "max_push_ang_vel": 0.4},
    )


@configclass
class XBotLEnvCfg(ManagerBasedRLEnvCfg):
    """Full environment configuration matching Humanoid-Gym's XBotLCfg."""

    class_type: type = "humanoid_lab.envs.xbot_env:XBotLEnv"

    seed: int = 5

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=0.001,
        render_interval=10,
        physics=PhysxCfg(
            solver_type=1,
            max_position_iteration_count=4,
            max_velocity_iteration_count=1,
            bounce_threshold_velocity=0.1,
            gpu_max_rigid_contact_count=2**22,
            gpu_max_rigid_patch_count=2**20,
        ),
    )

    # scene
    scene: XBotSceneCfg = XBotSceneCfg(num_envs=1024, env_spacing=3.0)

    # MDP
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # ---- Legacy Humanoid-Gym numeric/observation config ----
    frame_stack: int = 15
    c_frame_stack: int = 3
    policy_obs_dim: int = 47
    critic_obs_dim: int = 73

    # normalization / observation scales
    obs_lin_vel_scale: float = 2.0
    obs_ang_vel_scale: float = 1.0
    obs_dof_pos_scale: float = 1.0
    obs_dof_vel_scale: float = 0.05
    obs_quat_scale: float = 1.0
    clip_observations: float = 18.0
    clip_actions: float = 18.0

    # observation noise (Gaussian std = scale * noise_level * value below)
    add_noise: bool = True
    noise_level: float = 0.6
    noise_dof_pos: float = 0.05
    noise_dof_vel: float = 0.5
    noise_ang_vel: float = 0.1
    noise_quat: float = 0.03

    # action delay / noise (applied by the wrapper)
    action_delay: float = 0.5
    action_noise: float = 0.02

    # rewards
    only_positive_rewards: bool = True
    target_joint_pos_scale: float = 0.17
    target_feet_height: float = 0.06
    cycle_time: float = 0.64
    tracking_sigma: float = 5.0
    max_contact_force: float = 700.0
    base_height_target: float = 0.89
    min_dist: float = 0.2
    max_dist: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 10
        self.episode_length_s = 24.0
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = False
        self.sim.physics_material = self.scene.terrain.physics_material
        # Old Humanoid-Gym updates sensors once per policy step (100 Hz).
        self.scene.contact_forces.update_period = self.sim.dt * self.decimation


@configclass
class XBotLPlayEnvCfg(XBotLEnvCfg):
    """Play configuration matching Humanoid-Gym's play.py overrides."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.noise_level = 0.5
        self.events.push_robot = None
        # Legacy play.py used a fixed forward command (0.5 m/s) and no heading control.
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.ranges = mdp.XBotVelocityCommandCfg.Ranges(
            lin_vel_x=(0.5, 0.5),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
            heading=(-3.14, 3.14),
        )
