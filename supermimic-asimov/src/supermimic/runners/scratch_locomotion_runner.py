"""Reference-free SuperMimic training runner for Asimov locomotion.

This reuses SuperMimic's learned GenCoord dynamics, replay training, actor
architecture, and differentiable BPTT/actor-critic learner. Only the task
interface and imagined reward differ from motion imitation.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import wandb
from tensordict import TensorDict

from supermimic.envs.scratch_locomotion_env import ScratchLocomotionWorldModelEnv
from supermimic.learners.policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import create_representation
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import (
    TasksCfg,
    VelocityTaskCfg,
    build_actor_obs_td,
    make_scratch_velocity_task,
)
from supermimic.utils.asimov_fk import ASIMOV_JOINT_NAMES
from supermimic.utils.helpers import extract_action_scale_offset, unpack_obs_dims
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import log_model_artifact


@dataclass
class ScratchLocomotionRunnerCfg:
    """Moderate initial model sizes for local scratch locomotion training."""

    wandb_project: str = "supermimic-asimov-scratch"
    run_name: str | None = None
    warm_start_from: str | None = None
    headless: bool = True
    use_wandb: bool = False
    max_iterations: int = 1_000_000
    num_envs: int = 64
    buffer_size: int = 2000
    actor_warmup_steps: int = 1000
    warmup_settle_steps: int = 50
    warmup_action_noise: float = 0.22
    warmup_action_hold_steps: int = 4
    representation: str = "gencoord"
    actor_obs: str = "proprio"
    history_length: int = 6
    termination_softness: float = 0.05
    latent_dim: int = 32
    dynamics_hidden_dims: tuple[int, ...] = (512, 512, 512)
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (256, 128)
    latent_bc_weight: float = 0.0
    log_interval: int = 10
    save_interval: int = 500
    replay_ratio: int = 8
    tasks: TasksCfg = field(
        default_factory=lambda: TasksCfg(
            velocity=VelocityTaskCfg(
                lin_vel_x_range=(0.20, 0.35),
                lin_vel_y_range=(0.0, 0.0),
                ang_vel_z_range=(0.0, 0.0),
                window_frames=1,
                command_noise=(0.0, 0.0, 0.0),
            )
        )
    )
    slot_mix: dict[str, float] = field(default_factory=lambda: {"velocity": 1.0})
    wm: WorldModelLearnerCfg = field(
        default_factory=lambda: WorldModelLearnerCfg(
            lr=2e-4, num_batches=1, batch_size=32, horizon=8
        )
    )
    # ActorCriticPolicyLearner is SuperMimic's direct-BPTT actor update with
    # a value bootstrap/GAE critic; it is not PPO. A concrete dataclass keeps
    # the training CLI straightforward (no nested Tyro union subcommand).
    policy: ActorCriticPolicyLearnerCfg = field(
        default_factory=lambda: ActorCriticPolicyLearnerCfg(
            lr=2e-4,
            num_batches=1,
            batch_size=32,
            noise=0.30,
            horizon=32,
            gamma=0.99,
            lam=0.95,
        )
    )


@dataclass
class ScratchWorldModel:
    representation: object
    dynamics: Dynamics
    sim_context: SimContext
    num_goals: int
    num_actions: int

    def bundle(self) -> dict:
        return {
            "dynamics": self.dynamics.state_dict(),
            "sim_context": self.sim_context.state_dict(),
        }

    def load_bundle(self, bundle: dict) -> None:
        self.dynamics.load_state_dict(bundle["dynamics"])
        self.sim_context.load_state_dict(bundle["sim_context"])


def validate_scratch_env_mapping(env) -> tuple[str, ...]:
    """Fail early if the task is not the expected reference-free 12-DoF robot."""
    if env.num_actions != 12:
        raise RuntimeError(f"Expected 12 Asimov actions, got {env.num_actions}")
    robot = env.unwrapped.scene["robot"]
    joint_names = tuple(robot.joint_names)
    if joint_names != ASIMOV_JOINT_NAMES:
        raise RuntimeError(
            "Asimov joint order mismatch. Expected "
            f"{ASIMOV_JOINT_NAMES}, received {joint_names}"
        )
    active_commands = tuple(env.unwrapped.command_manager.active_terms)
    if "motion" in active_commands or "twist" not in active_commands:
        raise RuntimeError(
            "Scratch locomotion requires the 'twist' command and must not "
            f"activate a motion command; got {active_commands}"
        )
    action_term = env.unwrapped.action_manager.get_term("joint_pos")
    action_joint_names = tuple(getattr(action_term, "_joint_names", ()))
    if (
        len(action_joint_names) != 12
        or len(set(action_joint_names)) != 12
        or set(action_joint_names) != set(ASIMOV_JOINT_NAMES)
    ):
        raise RuntimeError(
            "The joint_pos action must independently target all 12 Asimov "
            f"joints; received {action_joint_names}"
        )

    sensor = env.unwrapped.scene.sensors.get("feet_ground_contact")
    if sensor is None:
        raise RuntimeError("Missing required feet_ground_contact sensor")
    contact_channels = tuple(dict.fromkeys(
        slot.primary_name for slot in getattr(sensor, "_slots", ())
    ))
    expected_channels = ("left_ankle_roll_link", "right_ankle_roll_link")
    if contact_channels != expected_channels:
        raise RuntimeError(
            "Foot-contact sensor must provide left/right channels in that order; "
            f"expected {expected_channels}, received {contact_channels}"
        )
    return action_joint_names


def build_scratch_world_model(
    cfg: ScratchLocomotionRunnerCfg, env, device: str
) -> ScratchWorldModel:
    """Build GenCoord dynamics directly from the scratch env, with no motion hooks."""
    if cfg.history_length > 1 and cfg.actor_obs != "proprio":
        raise RuntimeError(
            "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
        )
    validate_scratch_env_mapping(env)
    observations, _ = env.reset()
    full_state_dim, goal_dim = unpack_obs_dims(observations)
    sim_context = SimContext.from_env(env.unwrapped)
    default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
    representation = create_representation(
        cfg.representation,
        full_state_dim,
        env.num_actions,
        env.unwrapped.step_dt,
        env.unwrapped.cfg.decimation,
        default_joint_pos,
        actor_obs_mode=cfg.actor_obs,
    ).to(device)
    representation.bind(env.unwrapped, sim_context)
    scale, offset = extract_action_scale_offset(env)
    dynamics = Dynamics(
        representation,
        env.num_actions,
        sim_context.output_dim,
        scale,
        offset,
        hidden_dims=cfg.dynamics_hidden_dims,
    ).to(device)
    return ScratchWorldModel(
        representation=representation,
        dynamics=dynamics,
        sim_context=sim_context,
        num_goals=goal_dim,
        num_actions=env.num_actions,
    )


class _Ratio:
    """Fractional update scheduler matching SuperMimic's replay-ratio logic."""

    def __init__(self, ratio: float) -> None:
        self.ratio = float(ratio)
        self.previous: int | None = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self.ratio <= 0.0:
            return int(self.ratio < 0.0)
        if self.previous is None:
            self.previous = step
            return 1
        repeats = int((step - self.previous) * self.ratio)
        self.previous += repeats / self.ratio
        return repeats


class ScratchActor(MultiEncoderAE):
    """SuperMimic multi-encoder actor with normalized, bounded joint actions."""

    def forward(self, obs_td: TensorDict) -> torch.Tensor:
        return torch.tanh(super().forward(obs_td))


def build_scratch_actor(
    cfg: ScratchLocomotionRunnerCfg, wm: ScratchWorldModel, device: str
):
    """Construct the single command encoder used by the scratch task."""
    task = make_scratch_velocity_task(
        cfg.tasks.velocity.lin_vel_x_range,
        cfg.tasks.velocity.lin_vel_y_range,
        cfg.tasks.velocity.ang_vel_z_range,
    )
    obs_dim = (
        wm.representation.rep_state_dim
        if cfg.actor_obs == "rep_state"
        else wm.representation.proprio_obs_dim(wm.num_actions)
    )
    return ScratchActor(
        obs_dim=obs_dim,
        action_dim=wm.num_actions,
        task_specs=[task],
        slot_mix=cfg.slot_mix,
        latent_dim=cfg.latent_dim,
        hidden_dims=cfg.actor_hidden_dims,
        latent_bc_weight=cfg.latent_bc_weight,
        history_length=cfg.history_length,
    ).to(device)


class ScratchLocomotionRunner:
    """Collects real simulator data and trains the SuperMimic WM + BPTT actor."""

    def __init__(self, env, cfg: ScratchLocomotionRunnerCfg, task_id: str, device: str = "cuda:0"):
        self.env = env
        self.cfg = cfg
        self.task_id = task_id
        self.device = device
        self._init_common()
        self._init_policy()
        self._load_warm_start()
        self.logger = Logger(
            run_name=cfg.run_name,
            num_envs=env.num_envs,
            max_episode_length=env.max_episode_length,
            device=device,
        )

    def _load_warm_start(self) -> None:
        """Restore learned weights from a prior scratch checkpoint directory."""
        if not self.cfg.warm_start_from:
            return
        checkpoint_dir = Path(self.cfg.warm_start_from).expanduser()
        world_model_path = checkpoint_dir / "world_model.pt"
        actor_path = checkpoint_dir / "actor.pt"
        critic_path = checkpoint_dir / "critic.pt"
        missing = [str(p) for p in (world_model_path, actor_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Warm-start checkpoint is incomplete; missing: " + ", ".join(missing)
            )

        try:
            world_model_bundle = torch.load(
                world_model_path, map_location=self.device, weights_only=True
            )
            actor_state = torch.load(
                actor_path, map_location=self.device, weights_only=True
            )
        except TypeError:  # compatibility with older PyTorch releases
            world_model_bundle = torch.load(world_model_path, map_location=self.device)
            actor_state = torch.load(actor_path, map_location=self.device)

        self._wm.load_bundle(world_model_bundle)
        self.policy_learner.actor.load_state_dict(actor_state, strict=True)

        critic = getattr(self.policy_learner, "critic", None)
        if critic_path.is_file() and critic is not None:
            try:
                critic_state = torch.load(
                    critic_path, map_location=self.device, weights_only=True
                )
            except TypeError:
                critic_state = torch.load(critic_path, map_location=self.device)
            critic.load_state_dict(critic_state, strict=True)
            critic_status = "and critic"
        else:
            critic_status = "(critic initialized fresh)"

        print(
            f"[INFO] Warm-started actor and world model from {checkpoint_dir} "
            f"{critic_status}. Replay buffer and optimizers start fresh."
        )

    def _init_common(self) -> None:
        if self.cfg.representation != "gencoord":
            raise ValueError("Scratch Asimov locomotion currently requires GenCoord")
        if self.cfg.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.cfg.num_envs < 1:
            raise ValueError("num_envs must be positive")
        if self.env.num_envs != self.cfg.num_envs:
            raise ValueError(
                f"runner.num_envs={self.cfg.num_envs} but environment has "
                f"{self.env.num_envs} envs"
            )
        if self.cfg.history_length < 1:
            raise ValueError("history_length must be positive")
        if self.cfg.actor_warmup_steps < 1:
            raise ValueError("actor_warmup_steps must be positive")
        if not 0 <= self.cfg.warmup_settle_steps < self.cfg.actor_warmup_steps:
            raise ValueError(
                "warmup_settle_steps must be non-negative and shorter than actor_warmup_steps"
            )
        if not 0.0 <= self.cfg.warmup_action_noise <= 0.25:
            raise ValueError("warmup_action_noise must be in [0, 0.25]")
        if self.cfg.warmup_action_hold_steps < 1:
            raise ValueError("warmup_action_hold_steps must be positive")
        if self.cfg.buffer_size < max(self.cfg.wm.horizon, self.cfg.history_length):
            raise ValueError(
                "buffer_size must cover both the world-model horizon and actor history"
            )
        if min(self.cfg.log_interval, self.cfg.save_interval) < 1:
            raise ValueError("log_interval and save_interval must be positive")
        if min(
            self.cfg.wm.num_batches,
            self.cfg.wm.batch_size,
            self.cfg.wm.horizon,
            self.cfg.policy.num_batches,
            self.cfg.policy.batch_size,
            self.cfg.policy.horizon,
        ) < 1:
            raise ValueError("World-model and policy batch sizes/horizons must be positive")
        if set(self.cfg.slot_mix) != {"velocity"} or abs(
            self.cfg.slot_mix.get("velocity", 0.0) - 1.0
        ) > 1e-6:
            raise ValueError("Scratch locomotion requires slot_mix={'velocity': 1.0}")
        wm = build_scratch_world_model(self.cfg, self.env, self.device)
        self._wm = wm
        self._representation = wm.representation
        self._dynamics = wm.dynamics
        self._sim_context = wm.sim_context
        self._num_goals = wm.num_goals
        self._num_actions = wm.num_actions
        self.contact_predictor = build_mlp(
            self._representation.rep_state_dim, (128, 128), output_dim=2
        ).to(self.device)
        self.contact_optimizer = torch.optim.Adam(
            self.contact_predictor.parameters(), lr=3e-4
        )
        for parameter in self.contact_predictor.parameters():
            parameter.requires_grad_(False)
        self.contact_predictor.eval()
        if self._num_actions != 12:
            raise RuntimeError(f"Expected 12 Asimov actions, got {self._num_actions}")

        if self._num_goals != 3:
            raise RuntimeError(f"Expected a 3-D twist command, got {self._num_goals}")

        self.action_manager = self.env.unwrapped.action_manager
        self._action_joint_names = validate_scratch_env_mapping(self.env)
        schema = {
            "state": FieldSpec(self._representation.full_state_dim),
            "action": FieldSpec(self._num_actions),
            "prev_action": FieldSpec(self._num_actions),
            "command": FieldSpec(3),
            "feet_contact": FieldSpec(2),
            "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool),
            "sim_ctx": FieldSpec(self._sim_context.output_dim),
        }
        if self._stores_actor_obs:
            schema["actor_obs"] = FieldSpec(
                self._representation.proprio_obs_dim(self._num_actions)
            )
        self.replay_buffer = ReplayBuffer(
            schema=schema,
            buffer_size=self.cfg.buffer_size,
            num_envs=self.env.num_envs,
            device=self.device,
        )
        self.world_model_learner = WorldModelLearner(
            self._dynamics, self._representation, self.cfg.wm, device=self.device
        )
        self._pending_norm_updates = []
        self._sim_history = None
        self._step_count = 0
        self._warmup_probe: torch.Tensor | None = None

    @property
    def _stores_actor_obs(self) -> bool:
        return self.cfg.actor_obs == "proprio" and self.cfg.history_length > 1

    def _seed_sim_history(self) -> None:
        if self.cfg.history_length == 1:
            return
        seed = self._representation.add_proprio_noise(
            self.env.get_observations()["actor"].to(self.device)
        )
        self._sim_history = seed.unsqueeze(1).repeat(
            1, self.cfg.history_length, 1
        )

    def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
        if self.cfg.history_length == 1:
            return sensor.unsqueeze(1)
        if self._sim_history is None:
            raise RuntimeError("Simulation history was not seeded")
        return self._sim_history

    def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
        if self.cfg.history_length == 1:
            return
        if self._sim_history is None:
            raise RuntimeError("Simulation history was not seeded")
        next_sensor = self._representation.add_proprio_noise(next_actor)
        shifted = torch.cat((self._sim_history[:, 1:], next_sensor.unsqueeze(1)), dim=1)
        reset = dones.bool().view(-1, 1, 1)
        self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

    def _flush_normalization(self) -> None:
        if not self._pending_norm_updates:
            return
        states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
        self.world_model_learner.update_normalization(
            torch.cat(states), torch.cat(actions)
        )
        self._update_actor_normalization(actor_inputs)
        self._pending_norm_updates.clear()

    def _create_log_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = Path("logs", self.task_id, "scratch", timestamp)
        path.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Logging to {path}")
        return path

    def _init_wandb(self, log_dir: Path) -> None:
        wandb.init(
            project=self.cfg.wandb_project,
            name=self.cfg.run_name or f"{self.task_id}-scratch-{log_dir.name}",
            config={
                "runner_cfg": asdict(self.cfg),
                "task": self.task_id,
                "reference_free": True,
            },
        )

    def _cleanup(self) -> None:
        self.env.close()
        wandb.finish()

    def _policy_input_dims(self) -> tuple[int, int]:
        sensor_dim = (
            self._representation.rep_state_dim
            if self.cfg.actor_obs == "rep_state"
            else self._representation.proprio_obs_dim(self._num_actions)
        )
        actor_dim = self.cfg.history_length * sensor_dim + 3
        critic_dim = (
            self._representation.rep_state_dim
            + 3
            + self._sim_context.output_dim
        )
        return actor_dim, critic_dim

    def _build_actor(self) -> MultiEncoderAE:
        return build_scratch_actor(self.cfg, self._wm, self.device)

    def _init_policy(self) -> None:
        self.actor = self._build_actor()
        _, critic_input_dim = self._policy_input_dims()
        critic = build_mlp(
            critic_input_dim, self.cfg.critic_hidden_dims, output_dim=1
        ).to(self.device)
        policy_cfg = self.cfg.policy
        self.wm_env = ScratchLocomotionWorldModelEnv(
            dynamics=self._dynamics,
            representation=self._representation,
            env=self.env,
            batch_size=policy_cfg.batch_size,
            replay_buffer=self.replay_buffer,
            contact_predictor=self.contact_predictor,
            history_length=self.cfg.history_length,
            termination_softness=self.cfg.termination_softness,
            device=self.device,
        )
        self.policy_learner = ActorCriticPolicyLearner(
            self.actor, critic, self.wm_env, policy_cfg, device=self.device
        )

    def _update_contact_predictor(self, batches) -> dict[str, torch.Tensor]:
        # Replay stores a MuJoCo contact label alongside each matching state.
        states = torch.cat(
            [td["state"].reshape(-1, td["state"].shape[-1]) for td in batches], dim=0
        )
        labels = torch.cat(
            [td["feet_contact"].reshape(-1, 2) for td in batches], dim=0
        ).to(dtype=torch.float32).clamp_(0.0, 1.0)
        rep_states = self._representation.represent(states).detach()

        self.contact_predictor.train()
        for parameter in self.contact_predictor.parameters():
            parameter.requires_grad_(True)
        self.contact_optimizer.zero_grad(set_to_none=True)
        logits = self.contact_predictor(rep_states)
        positives = labels.sum(dim=0)
        negatives = labels.shape[0] - positives
        pos_weight = (negatives / positives.clamp_min(1.0)).clamp(0.25, 4.0)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=pos_weight
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.contact_predictor.parameters(), 1.0)
        self.contact_optimizer.step()

        prediction = logits.detach().sigmoid() >= 0.5
        target = labels >= 0.5
        true_positive = (prediction & target).sum(dim=0).float()
        precision = true_positive / prediction.sum(dim=0).clamp_min(1)
        recall = true_positive / target.sum(dim=0).clamp_min(1)
        predicted_rate = prediction.float().mean(dim=0)
        actual_rate = target.float().mean(dim=0)

        for parameter in self.contact_predictor.parameters():
            parameter.requires_grad_(False)
        self.contact_predictor.eval()
        return {
            "Loss/foot_contact": loss.detach(),
            "Contact/precision_left": precision[0].detach(),
            "Contact/precision_right": precision[1].detach(),
            "Contact/recall_left": recall[0].detach(),
            "Contact/recall_right": recall[1].detach(),
            "Contact/predicted_rate_left": predicted_rate[0].detach(),
            "Contact/predicted_rate_right": predicted_rate[1].detach(),
            "Contact/actual_rate_left": actual_rate[0].detach(),
            "Contact/actual_rate_right": actual_rate[1].detach(),
        }

    def _current_command(self) -> torch.Tensor:
        command = self.env.unwrapped.command_manager.get_term("twist").command
        if command.shape[-1] != 3:
            raise RuntimeError(f"Expected twist command (N,3), got {tuple(command.shape)}")
        return command.to(self.device).clone()

    def _current_feet_contact(self) -> torch.Tensor:
        try:
            found = self.env.unwrapped.scene.sensors["feet_ground_contact"].data.found
        except (AttributeError, KeyError) as exc:
            raise RuntimeError(
                "Asimov scratch task requires the feet_ground_contact sensor"
            ) from exc
        while found.ndim > 2:
            found = found.any(dim=-1)
        if found.ndim != 2 or found.shape[1] != 2:
            raise RuntimeError(
                "Expected one contact bit per foot (N,2), got "
                f"{tuple(found.shape)}"
            )
        return found.to(self.device, dtype=torch.float32)

    def _build_actor_td(
        self,
        rep_state: torch.Tensor,
        aux_state: torch.Tensor,
        sim_actor_obs: torch.Tensor,
        command: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> TensorDict:
        proprio = self.cfg.actor_obs == "proprio"
        sensor = self._representation.compute_actor_sensor(
            rep_state,
            sim_ctx,
            aux_state=aux_state,
            sim_actor_obs=sim_actor_obs if proprio else None,
            noisy=proprio,
        )
        return build_actor_obs_td(
            {"velocity": command},
            self._collection_history(sensor),
        )

    def _step_and_store_scratch(
        self,
        actions: torch.Tensor,
        curr_states: torch.Tensor,
        command: torch.Tensor,
        sim_ctx: torch.Tensor,
        feet_contact: torch.Tensor,
        actor_obs: torch.Tensor,
        actor_td: TensorDict,
    ):
        raw_actions = actions.detach().clone()
        prev_action = self.action_manager.action.clone()
        next_obs, rewards, dones, extras = self.env.step(actions)
        truncated = extras.get(
            "time_outs",
            torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
        ).to(self.device, dtype=torch.bool)
        terminated = dones.to(self.device, dtype=torch.bool) & ~truncated
        fields = {
            "state": curr_states,
            "action": raw_actions,
            "prev_action": prev_action,
            "command": command,
            "feet_contact": feet_contact,
            "terminated": terminated,
            "truncated": truncated,
            "sim_ctx": sim_ctx,
        }
        if self._stores_actor_obs:
            fields["actor_obs"] = actor_obs
        self.replay_buffer.insert(
            TensorDict(fields, batch_size=[self.env.num_envs], device=self.device)
        )
        self._pending_norm_updates.append(
            (curr_states.clone(), raw_actions.clone(), actor_td.detach().clone())
        )
        return next_obs, rewards, dones, extras, terminated

    def step(self) -> int:
        with torch.inference_mode():
            obs = self.env.get_observations()
            curr_states = obs["full_state"].to(self.device)
            sim_actor_obs = obs["actor"].to(self.device)
            command = self._current_command()
            rep_state = self._representation.represent(curr_states)
            aux_state = self._representation.extract_aux_state(curr_states)
            sim_ctx = self._sim_context.read(self.env.unwrapped)
            contacts = self._current_feet_contact()
            actor_td = self._build_actor_td(
                rep_state, aux_state, sim_actor_obs, command, sim_ctx
            )
            # First let the configured bent-knee pose settle. Then apply small,
            # independently sampled and briefly held joint probes. Pure zero
            # actions would make the replay almost action-constant, leaving the
            # learned dynamics model unable to predict actuator effects.
            if self.replay_buffer.num_transitions < self.cfg.actor_warmup_steps:
                if self._step_count < self.cfg.warmup_settle_steps:
                    actions = torch.zeros(
                        self.env.num_envs,
                        self._num_actions,
                        device=self.device,
                        dtype=curr_states.dtype,
                    )
                    self._warmup_probe = None
                else:
                    probe_step = self._step_count - self.cfg.warmup_settle_steps
                    if (
                        self._warmup_probe is None
                        or probe_step % self.cfg.warmup_action_hold_steps == 0
                    ):
                        self._warmup_probe = torch.empty(
                            self.env.num_envs,
                            self._num_actions,
                            device=self.device,
                            dtype=curr_states.dtype,
                        ).uniform_(
                            -self.cfg.warmup_action_noise,
                            self.cfg.warmup_action_noise,
                        )
                    actions = self._warmup_probe
            else:
                actions = self.policy_learner.actor(actor_td)
                actions = (
                    actions + torch.randn_like(actions) * self.policy_learner.cfg.noise
                ).clamp(-1.0, 1.0)
            next_obs, rewards, dones, extras, terminated = self._step_and_store_scratch(
                actions,
                curr_states,
                command,
                sim_ctx,
                contacts,
                sim_actor_obs,
                actor_td,
            )
            self._advance_sim_history(next_obs["actor"].to(self.device), dones)
            self.logger.process_env_step(rewards, terminated, extras)
            self._step_count += 1
        # Empirical normalizers update their buffers outside inference_mode().
        self._flush_normalization()
        return self.env.num_envs

    def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
        self.policy_learner.actor.train()
        for actor_td in actor_inputs:
            self.policy_learner.actor.update_normalization(actor_td)

    def run(self) -> None:
        log_dir = self._create_log_dir()
        if self.cfg.use_wandb:
            self._init_wandb(log_dir)
        else:
            wandb.init(project=self.cfg.wandb_project, mode="disabled", name=self.cfg.run_name)
        self.env.reset()
        self._seed_sim_history()

        print(
            f"[INFO] Reference-free SuperMimic training: {self.cfg.max_iterations} "
            f"iterations, {self.env.num_envs} envs, command=[vx, vy, wz], "
            f"warm-up={self.cfg.actor_warmup_steps} steps/env "
            f"({self.cfg.warmup_settle_steps} settle + small joint probes)"
        )
        print("[INFO] No motion loader, NPZ, motion command, or motion_time is used.")
        print(f"[INFO] 12 action channels map to: {self._action_joint_names}")

        should_train = _Ratio(
            self.env.num_envs
            / self.cfg.wm.num_batches
            / self.cfg.wm.batch_size
            / self.cfg.wm.horizon
            * self.cfg.replay_ratio
        )
        collected = 0
        start_time = time.time()
        wm_time = 0.0
        policy_time = 0.0
        loss_dict: dict[str, torch.Tensor] = {}
        log_count = 0
        uploader = ThreadPoolExecutor(max_workers=1)
        upload: Future | None = None
        try:
            for iteration in range(self.cfg.max_iterations):
                collected += self.step()
                for _ in range(should_train(iteration)):
                    if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
                        continue
                    try:
                        batches = [
                            self.replay_buffer.sample(
                                self.cfg.wm.horizon, self.cfg.wm.batch_size
                            )
                            for _ in range(self.cfg.wm.num_batches)
                        ]
                    except RuntimeError as exc:
                        # Early in training, repeated falls can leave no
                        # non-terminal sequence long enough for the WM horizon.
                        # Keep collecting until a valid window exists.
                        if "no valid sequences" in str(exc):
                            continue
                        raise
                    t0 = time.time()
                    wm_logs = self.world_model_learner.update(batches)
                    contact_logs = self._update_contact_predictor(batches)
                    wm_time += time.time() - t0

                    t0 = time.time()
                    loss_dict.update(wm_logs)
                    loss_dict.update(contact_logs)
                    if self.replay_buffer.num_transitions >= self.cfg.actor_warmup_steps:
                        t0 = time.time()
                        policy_logs = self.policy_learner.update()
                        policy_time += time.time() - t0
                        loss_dict.update(policy_logs)

                if iteration % self.cfg.log_interval == 0:
                    elapsed = time.time() - start_time
                    self.logger.log(
                        it=log_count,
                        total_it=max(1, self.cfg.max_iterations // self.cfg.log_interval),
                        collect_time=max(0.0, elapsed - wm_time - policy_time),
                        wm_learn_time=wm_time,
                        policy_learn_time=policy_time,
                        loss_dict=loss_dict,
                        num_collected_steps=collected,
                    )
                    log_count += 1
                    start_time = time.time()
                    wm_time = 0.0
                    policy_time = 0.0
                    collected = 0
                    loss_dict = {}

                if (
                    (iteration + 1) % self.cfg.save_interval == 0
                    or iteration == self.cfg.max_iterations - 1
                ):
                    if upload is not None:
                        upload.result()
                    world_model_path = log_dir / "world_model.pt"
                    actor_path = log_dir / "actor.pt"
                    torch.save(self._wm.bundle(), world_model_path)
                    torch.save(self.policy_learner.actor.state_dict(), actor_path)
                    contact_path = log_dir / "foot_contact.pt"
                    torch.save(self.contact_predictor.state_dict(), contact_path)
                    checkpoint_files = [str(world_model_path), str(actor_path), str(contact_path)]
                    critic = getattr(self.policy_learner, "critic", None)
                    if critic is not None:
                        critic_path = log_dir / "critic.pt"
                        torch.save(critic.state_dict(), critic_path)
                        checkpoint_files.append(str(critic_path))
                    metadata = {
                        "task": self.task_id,
                        "reference_free": True,
                        "representation": self.cfg.representation,
                        "actor_obs": self.cfg.actor_obs,
                        "joint_names": list(ASIMOV_JOINT_NAMES),
                        "action_joint_order": list(self._action_joint_names),
                        "command": ["forward_velocity", "lateral_velocity", "yaw_rate"],
                        "iteration": iteration,
                        "runner_cfg": asdict(self.cfg),
                    }
                    (log_dir / "training_metadata.json").write_text(
                        json.dumps(metadata, indent=2, default=str)
                    )
                    if self.cfg.use_wandb:
                        upload = uploader.submit(log_model_artifact, checkpoint_files)
                    print(
                        f"[INFO] Saved scratch checkpoint after iteration "
                        f"{iteration + 1}: {log_dir}"
                    )
        finally:
            if upload is not None:
                upload.result()
            uploader.shutdown(wait=True)
            self._cleanup()
