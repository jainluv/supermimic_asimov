"""Reference-free differentiable locomotion environment for SuperMimic.

The dynamics model is trained from real MJLab transitions. This class is only
the imagined environment used for actor BPTT; it contains no motion loader,
clip index, reference pose, or motion-time state.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from supermimic.utils.asimov_fk import AsimovLegKinematics


class ScratchLocomotionWorldModelEnv:
    """A command-conditioned imagined rollout over the learned Asimov dynamics."""

    def __init__(
        self,
        dynamics,
        representation,
        env,
        batch_size: int,
        replay_buffer,
        history_length: int,
        termination_softness: float,
        device: str = "cpu",
    ) -> None:
        if representation.num_joints != 12:
            raise ValueError(
                f"Scratch Asimov locomotion requires 12 joints, got {representation.num_joints}"
            )
        if termination_softness <= 0.0:
            raise ValueError("termination_softness must be positive")
        self.device = torch.device(device)
        self.dynamics = dynamics
        self.representation = representation
        self.num_envs = int(batch_size)
        self.replay_buffer = replay_buffer
        self.history_length = int(history_length)
        self._num_actions = int(env.num_actions)
        self.dt = float(env.unwrapped.step_dt)
        self._termination_softness = float(termination_softness)
        self.fk = AsimovLegKinematics(
            tuple(env.unwrapped.scene["robot"].joint_names), self.device
        )
        if self._num_actions != 12:
            raise ValueError(f"Expected 12 action channels, got {self._num_actions}")
        if not hasattr(representation, "_soft_joint_pos_limits"):
            raise RuntimeError("Representation must be bound to the real Asimov env")
        self._joint_limits = representation._soft_joint_pos_limits.to(self.device)
        if self._joint_limits.shape[-2:] != (12, 2):
            raise ValueError(
                f"Expected joint limits shape (12, 2), got {tuple(self._joint_limits.shape)}"
            )
        self.max_step_reward = self.dt * 10.0
        self.aux_state = torch.empty(0, device=self.device)
        self.rep_state = torch.empty(0, device=self.device)
        self.joint_state = torch.empty(0, device=self.device)
        self.last_actions = torch.empty(0, device=self.device)
        self.sim_ctx = torch.empty(0, device=self.device)
        self.command = torch.empty(0, device=self.device)
        self._latest_sensor = torch.empty(0, device=self.device)
        self._past_sensors = None

    @property
    def num_actions(self) -> int:
        return self._num_actions

    def sample_initial_states(self) -> TensorDict:
        if self.replay_buffer.num_transitions < 1:
            raise RuntimeError("Cannot sample imagined starts before replay has data")
        if self.history_length == 1:
            batch = self.replay_buffer.sample(1, self.num_envs).squeeze(1)
        else:
            window, padded = self.replay_buffer.sample_causal(
                self.history_length, self.num_envs
            )
            batch = window[:, -1]
            batch["sensor_window"] = window["actor_obs"]
            batch["pad_mask"] = padded
        return batch

    def reset(self, batch: TensorDict | None = None) -> TensorDict:
        if batch is None:
            batch = self.sample_initial_states()
        full_state = batch["state"]
        self.aux_state = self.representation.extract_aux_state(full_state).detach()
        self.rep_state = self.representation.represent(full_state).detach()
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_actions = batch["prev_action"].detach()
        self.sim_ctx = batch["sim_ctx"].detach()
        self.command = batch["command"].detach()

        if self.history_length > 1:
            if "sensor_window" not in batch or "pad_mask" not in batch:
                raise RuntimeError(
                    "history_length > 1 requires causal replay actor_obs windows"
                )
            noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
            pad = batch["pad_mask"][:, :-1].bool()
            first_real = (~pad).int().argmax(dim=1)
            shared = noisy[
                torch.arange(self.num_envs, device=self.device), first_real
            ]
            self._past_sensors = torch.where(
                pad.unsqueeze(-1), shared.unsqueeze(1), noisy
            )
        self._latest_sensor = self._synth_sensor()
        return self.get_observations()

    def _synth_sensor(self) -> torch.Tensor:
        return self.representation.compute_actor_sensor(
            self.rep_state,
            self.sim_ctx,
            aux_state=self.aux_state,
            joint_state=self.joint_state,
            last_action=self.last_actions,
            noisy=True,
        )

    def _sensor_history(self) -> torch.Tensor:
        latest = self._latest_sensor.unsqueeze(1)
        if self.history_length == 1:
            return latest
        assert self._past_sensors is not None
        return torch.cat((self._past_sensors, latest), dim=1)

    def _critic_obs(self) -> torch.Tensor:
        return torch.cat((self.rep_state, self.command, self.sim_ctx), dim=-1)

    def get_observations(self) -> TensorDict:
        history = self._sensor_history()
        return TensorDict(
            {
                "history": history,
                "goal_velocity": self.command,
                "critic": self._critic_obs(),
            },
            batch_size=[self.num_envs],
            device=self.device,
        )

    def _imagined_reward(
        self,
        next_aux: torch.Tensor,
        next_rep: torch.Tensor,
        action: torch.Tensor,
        current_feet: torch.Tensor,
        next_feet: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # GenCoord layout: z, projected gravity, body linear/angular velocity,
        # joint position, joint velocity.
        gravity_b = next_rep[:, 1:4]
        linear_b = next_rep[:, 4:7]
        angular_b = next_rep[:, 7:10]
        qj = next_rep[:, 10:22]

        velocity_error = linear_b[:, :2] - self.command[:, :2]
        yaw_error = angular_b[:, 2] - self.command[:, 2]
        track_linear = torch.exp(-velocity_error.square().sum(-1) / 0.25)
        track_yaw = torch.exp(-yaw_error.square() / 0.20)
        upright = torch.exp(-gravity_b[:, :2].square().sum(-1) / 0.12)
        height = torch.exp(-((next_aux[:, 2] - 0.767) / 0.08).square())

        # Differentiable contact proxy. Real contact bits are retained in replay;
        # the imagined dynamics has no MuJoCo contact solver to query.
        foot_z = next_feet[..., 2]
        soft_contact = torch.sigmoid((0.028 - foot_z) / 0.008)
        swing = 1.0 - soft_contact
        foot_delta = (next_feet[..., :2] - current_feet[..., :2]) / self.dt
        slip = (soft_contact * foot_delta.square().sum(-1)).mean(-1)
        clearance = (swing * (foot_z - 0.075).square()).mean(-1)
        penetration = F.softplus(-foot_z / 0.01).square().mean(-1)
        # At least one foot should normally support the body. This avoids the
        # degenerate "fly above the floor" solution while still allowing one
        # foot to swing during a step.
        support_deficit = F.relu(0.65 - soft_contact.sum(-1)).square()

        lower = self._joint_limits[:, 0]
        upper = self._joint_limits[:, 1]
        lower_violation = F.relu(lower + 0.04 - qj)
        upper_violation = F.relu(qj - upper + 0.04)
        joint_limit_cost = (lower_violation.square() + upper_violation.square()).mean(-1)
        action_rate = (action - self.last_actions).square().mean(-1)
        angular_cost = angular_b[:, :2].square().sum(-1)
        vertical_speed_cost = linear_b[:, 2].square()

        reward_rate = (
            5.0 * track_linear
            + 1.5 * track_yaw
            + 1.5 * upright
            + 0.8 * height
            - 0.06 * angular_cost
            - 0.04 * vertical_speed_cost
            - 0.12 * slip
            - 20.0 * clearance
            - 2.0 * penetration
            - 1.5 * support_deficit
            - 0.5 * joint_limit_cost
            - 0.08 * action_rate
        )
        reward = self.dt * reward_rate

        # Smooth fall termination aligned with the simulator's upright/height
        # failure modes. It remains probabilistic so BPTT sees useful gradients.
        height_failure = torch.sigmoid((0.46 - next_aux[:, 2]) / self._termination_softness)
        tilt_failure = torch.sigmoid(
            (gravity_b[:, 2] + 0.342) / self._termination_softness
        )
        term_prob = 1.0 - (1.0 - height_failure) * (1.0 - tilt_failure)
        reward = reward - self.dt * 5.0 * term_prob
        return reward, term_prob.clamp(0.0, 1.0)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
        current_feet = self.fk.foot_positions(
            self.aux_state[:, :3], self.aux_state[:, 3:7], self.rep_state[:, 10:22]
        )
        next_aux, next_rep = self.dynamics(
            self.rep_state, actions, self.aux_state, self.sim_ctx
        )
        next_joint = self.representation.joint_state(next_rep)
        next_feet = self.fk.foot_positions(
            next_aux[:, :3], next_aux[:, 3:7], next_rep[:, 10:22]
        )
        reward, term_prob = self._imagined_reward(
            next_aux, next_rep, actions, current_feet, next_feet
        )

        self.aux_state = next_aux
        self.rep_state = next_rep
        self.joint_state = next_joint
        self.last_actions = actions
        if self.history_length > 1:
            assert self._past_sensors is not None
            self._past_sensors = torch.cat(
                (self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)), dim=1
            )
        self._latest_sensor = self._synth_sensor()
        return self.get_observations(), reward, term_prob, {}
