"""Runtime audit for the reference-free Asimov SuperMimic task.

This performs a one-environment MJLab reset, validates the 12-DoF action map,
checks the three-dimensional velocity command, and compares the differentiable
leg FK against MuJoCo's two foot sites at the same sampled configuration.
"""
from __future__ import annotations

import argparse

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.scripts.train_utils import setup_device
from supermimic.utils.asimov_fk import ASIMOV_JOINT_NAMES, AsimovLegKinematics


TASK_ID = "SuperMimic-ScratchLocomotion-Asimov-12DOF"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--fk-tolerance", type=float, default=5e-5)
    args = parser.parse_args()

    device = setup_device(args.device)
    cfg = load_env_cfg(TASK_ID, play=True)
    if cfg.commands is None or "twist" not in cfg.commands or "motion" in cfg.commands:
        raise RuntimeError("Scratch task must contain 'twist' and no 'motion' command")
    cfg.scene.num_envs = 1

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    try:
        obs, _ = env.reset()
        robot = env.unwrapped.scene["robot"]
        joint_names = tuple(robot.joint_names)
        if joint_names != ASIMOV_JOINT_NAMES:
            raise RuntimeError(
                f"Joint state order mismatch: expected {ASIMOV_JOINT_NAMES}, "
                f"received {joint_names}"
            )
        if env.num_actions != 12:
            raise RuntimeError(f"Expected 12 independent actions, got {env.num_actions}")

        action_term = env.unwrapped.action_manager.get_term("joint_pos")
        action_joint_names = tuple(getattr(action_term, "_joint_names", ()))
        if (
            len(action_joint_names) != 12
            or len(set(action_joint_names)) != 12
            or set(action_joint_names) != set(ASIMOV_JOINT_NAMES)
        ):
            raise RuntimeError(
                "joint_pos action does not address the 12 distinct Asimov joints: "
                f"{action_joint_names}"
            )

        if obs["full_state"].shape[-1] != 37:
            raise RuntimeError(
                f"Expected 37-D physical state, got {obs['full_state'].shape[-1]}"
            )
        if obs["goal"].shape[-1] != 3:
            raise RuntimeError(
                f"Expected 3-D [vx, vy, wz] command, got {obs['goal'].shape[-1]}"
            )
        command = env.unwrapped.command_manager.get_term("twist").command
        if command.shape != (1, 3):
            raise RuntimeError(f"Expected twist shape (1,3), got {tuple(command.shape)}")

        sensor = env.unwrapped.scene.sensors.get("feet_ground_contact")
        if sensor is None:
            raise RuntimeError("Missing feet_ground_contact sensor")
        found = sensor.data.found
        while found.ndim > 2:
            found = found.any(dim=-1)
        if found.shape != (1, 2):
            raise RuntimeError(
                f"Expected two foot contact channels, got {tuple(found.shape)}"
            )
        contact_channels = tuple(dict.fromkeys(
            slot.primary_name for slot in getattr(sensor, "_slots", ())
        ))
        expected_contact_channels = (
            "left_ankle_roll_link", "right_ankle_roll_link"
        )
        if contact_channels != expected_contact_channels:
            raise RuntimeError(
                "Foot contact channels are not ordered left/right: "
                f"expected {expected_contact_channels}, received {contact_channels}"
            )
        contact_force = sensor.data.force

        site_ids, site_names = robot.find_sites(
            ("left_foot", "right_foot"), preserve_order=True
        )
        if tuple(site_names) != ("left_foot", "right_foot") or len(site_ids) != 2:
            raise RuntimeError(f"Foot site mapping mismatch: {site_names}")

        fk = AsimovLegKinematics(joint_names, device)
        predicted = fk.foot_positions(
            robot.data.root_link_pos_w,
            robot.data.root_link_quat_w,
            robot.data.joint_pos,
        )
        actual = robot.data.site_pos_w[:, site_ids, :]
        max_error = (predicted - actual).abs().max().item()
        if not torch.isfinite(predicted).all() or max_error > args.fk_tolerance:
            raise RuntimeError(
                f"Differentiable FK disagrees with MuJoCo: max_abs_error="
                f"{max_error:.8g} m, tolerance={args.fk_tolerance:.8g} m"
            )

        print("REFERENCE-FREE ASIMOV VALIDATION PASSED")
        print(f"task: {TASK_ID}")
        print(f"device: {device}")
        print(f"joint order: {joint_names}")
        print(f"action joint order: {action_joint_names}")
        print(f"observations: actor={tuple(obs['actor'].shape)}, "
              f"full_state={tuple(obs['full_state'].shape)}, "
              f"goal={tuple(obs['goal'].shape)}")
        print(f"foot contact channels: {contact_channels}")
        print(f"initial contact found: {found[0].detach().cpu().tolist()}")
        if contact_force is not None:
            print(
                "initial net contact force [N]: "
                f"{contact_force[0].norm(dim=-1).detach().cpu().tolist()}"
            )
        print(f"FK vs MuJoCo maximum absolute error: {max_error:.8g} m")
        print(
            "initial foot-site world z [m]: "
            f"{actual[0, :, 2].detach().cpu().tolist()}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
