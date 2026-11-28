"""Play a reference-free Asimov actor in the native MJLab viewer."""
from __future__ import annotations

import copy
import json
import numpy as np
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
            """Real-sim policy plus two OG-style MuJoCo ghost trajectories."""

            def __init__(self):
                self.one_step_qpos = None
                self.imagined_qpos = None
                self.imagined_aux = None
                self.imagined_rep = None
                self.imagined_last_action = None
                self.last_real_root = None
                self.actor_history = None
                self.imagined_actor_history = None
                self.mj_model = env.unwrapped.sim.mj_model

                free_ids = [
                    jid for jid in range(self.mj_model.njnt)
                    if int(self.mj_model.joint(jid).type.item()) == 0
                ]
                if len(free_ids) != 1:
                    raise RuntimeError(
                        f"Expected one free root joint, found {len(free_ids)}"
                    )
                self.free_qpos_adr = int(
                    self.mj_model.joint(free_ids[0]).qposadr[0]
                )
                joint_names = tuple(env.unwrapped.scene["robot"].joint_names)
                self.joint_qpos_adr = np.asarray(
                    [
                int(self.mj_model.joint(
                    f"robot/{name}"
                ).qposadr[0])
                for name in joint_names
            ],
                    dtype=np.int32,
                )
                if len(self.joint_qpos_adr) != 12:
                    raise RuntimeError(
                        f"Expected 12 Asimov joints, got {len(self.joint_qpos_adr)}"
                    )

            def _qpos(self, aux_state, rep_state):
                qpos = np.zeros(self.mj_model.nq, dtype=np.float64)
                aux = aux_state[0].detach().cpu().numpy()
                joints = rep_state[0, 10:22].detach().cpu().numpy()
                adr = self.free_qpos_adr
                qpos[adr : adr + 3] = aux[:3]
                qpos[adr + 3 : adr + 7] = aux[3:7]
                qpos[self.joint_qpos_adr] = joints
                return qpos

            def __call__(self, obs):
                with torch.no_grad():
                    full_state = obs["full_state"].to(device)
                    sim_actor_obs = obs["actor"].to(device)
                    command = (
                        env.unwrapped.command_manager.get_term("twist")
                        .command.to(device).clone()
                    )

                    rep_state = wm.representation.represent(full_state)
                    aux_state = wm.representation.extract_aux_state(full_state)
                    sim_ctx = wm.sim_context.read(env.unwrapped)
                    sensor = wm.representation.compute_actor_sensor(
                        rep_state,
                        sim_ctx,
                        aux_state=aux_state,
                        sim_actor_obs=(
                            sim_actor_obs if cfg.actor_obs == "proprio" else None
                        ),
                        noisy=False,
                    )
                    current_sensor = sensor.unsqueeze(1)
                    if self.actor_history is None:
                        self.actor_history = current_sensor.expand(-1, 6, -1).clone()
                    else:
                        self.actor_history = torch.cat(
                            (self.actor_history[:, 1:, :], current_sensor), dim=1
                        )
                    actor_td = build_actor_obs_td(
                        {"velocity": command}, self.actor_history
                    )
                    actions = actor(actor_td)
                    if not args.deterministic:
                        actions = actions + torch.randn_like(actions) * 0.02

                    # BLUE: one-step WM prediction from this exact real state/action.
                    blue_aux, blue_rep = wm.dynamics(
                        rep_state, actions, aux_state, sim_ctx
                    )
                    self.one_step_qpos = self._qpos(blue_aux, blue_rep)

                    # GREEN: continue a separate actor-in-the-WM rollout. Re-seed
                    # only when the real simulator visibly resets/teleports.
                    root_now = aux_state[:, :3].detach()
                    reset_imagination = self.imagined_aux is None
                    if self.last_real_root is not None:
                        root_jump = torch.linalg.vector_norm(
                            root_now - self.last_real_root, dim=-1
                        ).max()
                        reset_imagination = reset_imagination or bool(
                            root_jump.item() > 0.30
                        )
                    if reset_imagination:
                        self.imagined_aux = aux_state.detach().clone()
                        self.imagined_rep = rep_state.detach().clone()
                        self.imagined_last_action = torch.zeros_like(actions)

                    imagined_joint_state = wm.representation.joint_state(
                        self.imagined_rep
                    )
                    imagined_sensor = wm.representation.compute_actor_sensor(
                        self.imagined_rep,
                        sim_ctx,
                        aux_state=self.imagined_aux,
                        joint_state=imagined_joint_state,
                        last_action=self.imagined_last_action,
                        noisy=False,
                    )
                    imagined_current_sensor = imagined_sensor.unsqueeze(1)
                    if reset_imagination or self.imagined_actor_history is None:
                        self.imagined_actor_history = (
                            imagined_current_sensor.expand(-1, 6, -1).clone()
                        )
                    else:
                        self.imagined_actor_history = torch.cat(
                            (
                                self.imagined_actor_history[:, 1:, :],
                                imagined_current_sensor,
                            ),
                            dim=1,
                        )
                    imagined_td = build_actor_obs_td(
                        {"velocity": command}, self.imagined_actor_history
                    )
                    imagined_actions = actor(imagined_td)
                    green_aux, green_rep = wm.dynamics(
                        self.imagined_rep,
                        imagined_actions,
                        self.imagined_aux,
                        sim_ctx,
                    )
                    self.imagined_aux = green_aux.detach()
                    self.imagined_rep = green_rep.detach()
                    self.imagined_last_action = imagined_actions.detach()
                    self.imagined_qpos = self._qpos(
                        self.imagined_aux, self.imagined_rep
                    )
                    self.last_real_root = root_now.clone()
                    return actions

        policy = ScratchPolicy()

        # Separate model copies let MJLab render two translucent overlays while
        # the original model remains the opaque ground-truth simulation.
        base_model = env.unwrapped.sim.mj_model
        one_step_model = copy.deepcopy(base_model)
        imagined_model = copy.deepcopy(base_model)
        for model, rgb in (
            (one_step_model, (0.18, 0.42, 0.98)),
            (imagined_model, (0.12, 0.82, 0.30)),
        ):
            for geom_id in range(model.ngeom):
                # Do not duplicate the world/ground geoms; ghost only robot bodies.
                if int(model.geom_bodyid[geom_id]) == 0:
                    model.geom_rgba[geom_id, 3] = 0.0
                else:
                    model.geom_rgba[geom_id, :3] = rgb
                    model.geom_rgba[geom_id, 3] = 0.42

        print(
            "[INFO] Opening native MuJoCo viewer: real robot + "
            "blue one-step WM ghost + green closed-loop imagination ghost."
        )
        viewer = NativeMujocoViewer(
            env=env,
            policy=policy,
            frame_rate=60.0,
        )

        # Same callback-based ghost rendering used by the original SuperMimic
        # viewer; stable labels update the same translucent entities each frame.
        base_env = env.unwrapped
        original_update_visualizers = base_env.update_visualizers

        def update_visualizers_with_ghosts(viz):
            original_update_visualizers(viz)
            if policy.one_step_qpos is not None:
                viz.add_ghost_mesh(
                    policy.one_step_qpos,
                    model=one_step_model,
                    label="wm_prediction",
                )
            if policy.imagined_qpos is not None:
                viz.add_ghost_mesh(
                    policy.imagined_qpos,
                    model=imagined_model,
                    label="imagined_rollout",
                )

        base_env.update_visualizers = update_visualizers_with_ghosts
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
