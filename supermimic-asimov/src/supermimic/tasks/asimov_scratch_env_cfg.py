"""Reference-free velocity locomotion task for the Asimov 12-DoF biped.

The task is built from Asimov-MJLab's native velocity task, but it deliberately
contains no MotionCommand, clip loader, reference trajectory, or motion clock.
"""
from __future__ import annotations

from dataclasses import replace

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.manager_term_config import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg

from mjlab.asset_zoo.robots.asimov.asimov_constants import (
    ASIMOV_ACTION_SCALE,
    KNEES_BENT_KEYFRAME,
    get_asimov_robot_cfg,
)
from supermimic.representations import PROPRIO_NOISE_HALF_WIDTHS
from supermimic.tasks.env_cfgs import (
    joint_pos,
    joint_vel,
    root_ang_vel,
    root_lin_vel,
    root_ori,
    root_pos,
)


def _actor_group() -> ObservationGroupCfg:
    terms = {}
    specs = (
        ("projected_gravity", mdp.projected_gravity, {}),
        ("base_ang_vel", mdp.builtin_sensor, {"sensor_name": "robot/imu_ang_vel"}),
        ("joint_pos", mdp.joint_pos_rel, {}),
        ("joint_vel", mdp.joint_vel_rel, {}),
        ("actions", mdp.last_action, {}),
    )
    for name, func, params in specs:
        half_width = PROPRIO_NOISE_HALF_WIDTHS[name]
        kwargs = {"func": func}
        if params:
            kwargs["params"] = params
        if half_width > 0.0:
            kwargs["noise"] = UniformNoiseCfg(n_min=-half_width, n_max=half_width)
        terms[name] = ObservationTermCfg(**kwargs)
    return ObservationGroupCfg(
        terms=terms, concatenate_terms=True, enable_corruption=False
    )


def asimov_scratch_locomotion_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create a flat-ground, reference-free Asimov velocity task."""
    cfg = make_velocity_env_cfg()

    # Keep the asset's bent-knee pose and use a slightly raised pelvis start.
    # The 0.767 m value is a conservative estimate from the source collision
    # meshes. MuJoCo's compiled mesh transform can affect the final clearance,
    # so the local validation script reports actual site heights and contact
    # sensor readings; do not treat the source-mesh estimate as proof that the
    # robot starts in contact-free static equilibrium.
    robot_cfg = get_asimov_robot_cfg()
    bent = replace(KNEES_BENT_KEYFRAME, pos=(0.0, 0.0, 0.767))
    cfg.scene.entities = {"robot": replace(robot_cfg, init_state=bent)}

    action_cfg = cfg.actions["joint_pos"]
    if not isinstance(action_cfg, JointPositionActionCfg):
        raise TypeError("Asimov task expects JointPositionActionCfg")
    action_cfg.scale = ASIMOV_ACTION_SCALE

    # Flat plane, no terrain curriculum or perturbation pushes in the first
    # reference-free learning baseline.
    if cfg.scene.terrain is not None:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    cfg.curriculum = {}
    cfg.events.pop("push_robot", None)

    # Actual MuJoCo contacts are used for replay labels and evaluation.
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(
                mode="subtree",
                pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
        ),
    )
    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
            "left_ankle_roll_link_collision",
            "right_ankle_roll_link_collision",
        )
        # Keep both feet at the same fixed baseline friction. MJLab's
        # randomize_field samples each geom independently, while the current
        # shared FootFrictionSpec exposes one context value. Do not introduce
        # unobserved left/right friction asymmetry in the scratch baseline.
        cfg.events["foot_friction"].params["ranges"] = (0.6, 0.6)

    # Velocity command is sampled by the simulator and held over the command
    # interval. No command dimension is generated from a motion clip.
    if cfg.commands is None or "twist" not in cfg.commands:
        raise RuntimeError("Native velocity task did not create the 'twist' command")
    twist = cfg.commands["twist"]
    if not isinstance(twist, UniformVelocityCommandCfg):
        raise TypeError("The 'twist' command must be UniformVelocityCommandCfg")
    twist.asset_name = "robot"
    twist.resampling_time_range = (4.0, 6.0)
    twist.rel_standing_envs = 0.15
    twist.rel_heading_envs = 0.0
    twist.heading_command = False
    twist.debug_vis = play
    twist.ranges.lin_vel_x = (0.0, 0.6)
    twist.ranges.lin_vel_y = (-0.10, 0.10)
    twist.ranges.ang_vel_z = (-0.30, 0.30)
    twist.ranges.heading = None

    # Replace generic policy/critic groups with the representation's exact
    # actor sensor and its physical 37-D state. The only goal is the 3-D twist.
    cfg.observations = {
        "actor": _actor_group(),
        "full_state": ObservationGroupCfg(
            terms={
                "root_pos": ObservationTermCfg(func=root_pos),
                "root_ori": ObservationTermCfg(func=root_ori),
                "joint_pos": ObservationTermCfg(func=joint_pos),
                "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
                "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
                "joint_vel": ObservationTermCfg(func=joint_vel),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "goal": ObservationGroupCfg(
            terms={
                "command": ObservationTermCfg(
                    func=velocity_mdp.generated_commands,
                    params={"command_name": "twist"},
                )
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    cfg.viewer.body_name = "pelvis_link"
    # Supply valid pose scales for all 12 independent joints.
    cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
    cfg.rewards["pose"].params["std_walking"] = {
        r".*hip_pitch.*": 0.30,
        r".*hip_roll.*": 0.15,
        r".*hip_yaw.*": 0.15,
        r".*knee.*": 0.35,
        r".*ankle_pitch.*": 0.25,
        r".*ankle_roll.*": 0.10,
    }
    cfg.rewards["pose"].params["std_running"] = {
        r".*hip_pitch.*": 0.45,
        r".*hip_roll.*": 0.20,
        r".*hip_yaw.*": 0.20,
        r".*knee.*": 0.55,
        r".*ankle_pitch.*": 0.35,
        r".*ankle_roll.*": 0.15,
    }
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("pelvis_link",)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("pelvis_link",)
    for name in ("foot_clearance", "foot_swing_height", "foot_slip"):
        cfg.rewards[name].params["asset_cfg"].site_names = ("left_foot", "right_foot")
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.01
    cfg.rewards["air_time"].weight = 0.0

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        twist.debug_vis = True

    return cfg
