"""Train reference-free Asimov locomotion with SuperMimic's learned world model."""
from __future__ import annotations

from dataclasses import dataclass

import mjlab.tasks  # noqa: F401
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.scratch_locomotion_runner import (
    ScratchLocomotionRunner,
    ScratchLocomotionRunnerCfg,
)
from supermimic.scripts.train_utils import create_env, setup_device


TASK_IDS = (
    "SuperMimic-ScratchLocomotion-Asimov-12DOF",
    "SuperMimic-GenCoord-Asimov-12DOF",
)


@dataclass
class TrainConfig:
    env: ManagerBasedRlEnvCfg
    runner: ScratchLocomotionRunnerCfg
    device: str | None = None

    @staticmethod
    def from_task(task_id: str) -> "TrainConfig":
        return TrainConfig(
            env=load_env_cfg(task_id, play=False),
            runner=ScratchLocomotionRunnerCfg(),
        )


def main() -> None:
    task_id, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(TASK_IDS),
        add_help=False,
        return_unknown_args=True,
        config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff),
    )
    args = tyro.cli(
        TrainConfig,
        args=remaining_args,
        default=TrainConfig.from_task(task_id),
        config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff),
    )
    device = setup_device(args.device)
    if args.runner.representation != "gencoord":
        raise ValueError("The Asimov scratch task uses the GenCoord representation.")
    if args.runner.num_envs < 1:
        raise ValueError("runner.num_envs must be positive")

    print(f"[INFO] Loading reference-free task: {task_id}")
    env = create_env(args.env, args.runner.num_envs, device)
    runner = ScratchLocomotionRunner(
        env=env,
        cfg=args.runner,
        task_id=task_id,
        device=device,
    )
    runner.run()


if __name__ == "__main__":
    main()
