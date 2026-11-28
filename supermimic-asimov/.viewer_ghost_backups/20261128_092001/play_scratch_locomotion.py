"""Play a reference-free Asimov actor in the native MJLab viewer."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import NativeMujocoViewer
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.scratch_locomotion_runner import (
    ScratchLocomotionRunnerCfg,
    build_scratch_actor,
    build_scratch_world_model,
)
from supermimic.tasks.task_spec import (
    TasksCfg,
    VelocityTaskCfg,
    build_actor_obs_td,
)
from supermimic.scripts.train_utils import setup_device


TASK_IDS = (
    "SuperMimic-ScratchLocomotion-Asimov-12DOF",
    "SuperMimic-GenCoord-Asimov-12DOF",
)


@dataclass
class PlayConfig:
    checkpoint_dir: str
    device: str | None = None
    deterministic: bool = True
    max_steps: int = 1_000_000


def play(task_id: str, args: PlayConfig) -> None:
    configure_torch_backends()
    device = setup_device(args.device)
    checkpoint_dir = Path(args.checkpoint_dir).expanduser()
    required = (checkpoint_dir / "world_model.pt", checkpoint_dir / "actor.pt")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoint file(s): " + ", ".join(missing))

    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = 1
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
    cfg = ScratchLocomotionRunnerCfg()
    cfg.num_envs = 1
    metadata_path = checkpoint_dir / "training_metadata.json"
    if metadata_path.is_file():
        saved = json.loads(metadata_path.read_text())
        saved_cfg = saved.get("runner_cfg", {})
        for name in (
            "representation", "actor_obs", "history_length", "latent_dim",
            "dynamics_hidden_dims", "actor_hidden_dims", "critic_hidden_dims",
            "latent_bc_weight",
        ):
            if name in saved_cfg:
                value = saved_cfg[name]
                if name.endswith("_dims"):
                    value = tuple(value)
                setattr(cfg, name, value)
        velocity_cfg = saved_cfg.get("tasks", {}).get("velocity")
        if velocity_cfg:
            for name in ("lin_vel_x_range", "lin_vel_y_range", "ang_vel_z_range", "command_noise"):
                if name in velocity_cfg:
                    velocity_cfg[name] = tuple(velocity_cfg[name])
            cfg.tasks = TasksCfg(velocity=VelocityTaskCfg(**velocity_cfg))

    try:
        wm = build_scratch_world_model(cfg, env, device)
        wm.load_bundle(torch.load(required[0], map_location=device, weights_only=False))
        actor = build_scratch_actor(cfg, wm, device)
        actor.load_state_dict(
            torch.load(required[1], map_location=device, weights_only=True)
        )
        actor.eval()
        wm.dynamics.eval()

        actor_history = None

        class ScratchPolicy:
            def __call__(self, obs):
                nonlocal actor_history
                full_state = obs["full_state"].to(device)
                sim_actor_obs = obs["actor"].to(device)
                command = env.unwrapped.command_manager.get_term("twist").command.to(device).clone()

                rep_state = wm.representation.represent(full_state)
                aux_state = wm.representation.extract_aux_state(full_state)
                sim_ctx = wm.sim_context.read(env.unwrapped)

                sensor = wm.representation.compute_actor_sensor(
                    rep_state,
                    sim_ctx,
                    aux_state=aux_state,
                    sim_actor_obs=sim_actor_obs if cfg.actor_obs == "proprio" else None,
                    noisy=False,
                )
                if actor_history is None:
                    actor_history = sensor.unsqueeze(1).expand(
                        -1, cfg.history_length, -1
                    ).clone()
                else:
                    actor_history = torch.cat(
                        (actor_history[:, 1:], sensor.unsqueeze(1)), dim=1
                    )
                actor_td = build_actor_obs_td(
                    {"velocity": command}, actor_history
                )
                actions = actor(actor_td)

                if not args.deterministic:
                    actions = actions + torch.randn_like(actions) * 0.02

                return actions

        print("[INFO] Opening native MuJoCo viewer with reference-free scratch policy.")
        viewer = NativeMujocoViewer(
            env=env,
            policy=ScratchPolicy(),
            frame_rate=60.0,
        )
        viewer.run()
    finally:
        env.close()



def main() -> None:
    task_id, remaining = tyro.cli(
        tyro.extras.literal_type_from_choices(TASK_IDS),
        add_help=False,
        return_unknown_args=True,
        config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff),
    )
    args = tyro.cli(
        PlayConfig,
        args=remaining,
        config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff),
    )
    play(task_id, args)


if __name__ == "__main__":
    main()
