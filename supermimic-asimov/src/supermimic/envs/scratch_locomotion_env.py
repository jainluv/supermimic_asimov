"""Reference-free differentiable locomotion environment for SuperMimic.

The dynamics model is trained from real MJLab transitions. This class is only
the imagined environment used for actor BPTT; it contains no motion loader,
clip index, reference pose, or motion-time state.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import quat_apply_inverse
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
        contact_predictor,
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
        self.contact_predictor = contact_predictor
        self.contact_predictor.eval()
        for parameter in self.contact_predictor.parameters():
            parameter.requires_grad_(False)
        self.history_length = int(history_length)
        self._num_actions = int(env.num_actions)
        self.dt = float(env.unwrapped.step_dt)
        self._termination_softness = float(termination_softness)
        robot_joint_names = tuple(env.unwrapped.scene["robot"].joint_names)
        self.fk = AsimovLegKinematics(robot_joint_names, self.device)
        self._knee_indices = torch.tensor(
            [robot_joint_names.index("left_knee_joint"),
             robot_joint_names.index("right_knee_joint")],
            dtype=torch.long, device=self.device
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
        self._initial_yaw = torch.empty(0, device=self.device)
        self._initial_root_xy = torch.empty(0, 2, device=self.device)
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
        qw, qx, qy, qz = self.aux_state[:, 3:7].unbind(-1)
        self._initial_yaw = torch.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy.square() + qz.square()),
        ).detach()
        self._initial_root_xy = self.aux_state[:, :2].detach()
        initial_feet = self.fk.foot_positions(
            self.aux_state[:, :3], self.aux_state[:, 3:7], self.rep_state[:, 10:22]
        )
        initial_root_quat = self.aux_state[:, 3:7].unsqueeze(1).expand(-1, 2, -1)
        initial_foot_rel = quat_apply_inverse(
            initial_root_quat, initial_feet - self.aux_state[:, :3].unsqueeze(1)
        )
        # Seed contact-transition memory from the supervised contact estimator.
        self._last_contact = self.contact_predictor(self.rep_state).sigmoid().detach()
        self._air_time = torch.zeros_like(self._last_contact)
        self._swing_ema = torch.zeros_like(self._last_contact)
        self._peak_swing_z = initial_feet[..., 2].detach()
        self._swing_start_rel_x = initial_foot_rel[..., 0].detach()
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
        track_linear = torch.exp(-velocity_error.square().sum(-1) / 0.09)
        track_yaw = torch.exp(-yaw_error.square() / 0.20)
        upright = torch.exp(-gravity_b[:, :2].square().sum(-1) / 0.12)
        forward_pitch = torch.atan2(gravity_b[:, 0], -gravity_b[:, 2].clamp_max(-1.0e-6))
        backward_lean_cost = (F.relu(-forward_pitch - 0.035) / 0.15).square()
        height = torch.exp(-((next_aux[:, 2] - 0.767) / 0.08).square())
        qw, qx, qy, qz = next_aux[:, 3:7].unbind(-1)
        next_yaw = torch.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy.square() + qz.square()),
        )
        # 1-cos is a smooth, wrap-safe heading error.
        heading_drift_cost = 1.0 - torch.cos(next_yaw - self._initial_yaw)
        lateral_axis = torch.stack(
            (-torch.sin(self._initial_yaw), torch.cos(self._initial_yaw)), dim=-1
        )
        root_delta_xy = next_aux[:, :2] - self._initial_root_xy
        cross_track = (root_delta_xy * lateral_axis).sum(-1)
        cross_track_cost = (cross_track / 0.15).square()

        # Predict contact from real MuJoCo contact labels stored in replay.
        # Unlike a toe-height threshold, this estimator learns the actual
        # ankle-roll/toe collision state and remains differentiable w.r.t. state.
        foot_z = next_feet[..., 2]
        contact = self.contact_predictor(next_rep).sigmoid().clamp(0.01, 0.99)
        swing = 1.0 - contact
        foot_rot_w = self.fk.foot_orientations(
            next_aux[:, 3:7], next_rep[:, 10:22]
        )
        sole_normal_w = foot_rot_w[..., :, 2]
        sole_up_alignment = sole_normal_w[..., 2].clamp(-1.0, 1.0)
        flat_foot_cost = (
            contact * (1.0 - sole_up_alignment)
        ).sum(-1) / contact.sum(-1).clamp_min(0.25)

        current_sole_points = self.fk.sole_contact_points(
            self.aux_state[:, :3], self.aux_state[:, 3:7], self.rep_state[:, 10:22]
        )
        next_sole_points = self.fk.sole_contact_points(
            next_aux[:, :3], next_aux[:, 3:7], next_rep[:, 10:22]
        )
        sole_z = next_sole_points[..., 2]
        sole_high = sole_z.max(dim=-1).values
        sole_low = sole_z.min(dim=-1).values
        sole_span = sole_high - sole_low
        sole_height_cost = (F.relu(sole_high - 0.008) / 0.020).square()
        sole_span_cost = (F.relu(sole_span - 0.010) / 0.025).square()
        whole_sole_cost = (
            contact * (sole_height_cost + 0.5 * sole_span_cost)
        ).sum(-1) / contact.sum(-1).clamp_min(0.25)

        root_quat = next_aux[:, 3:7].unsqueeze(1).expand(-1, 2, -1)
        foot_velocity_w = (next_feet - current_feet) / self.dt
        root_velocity_w = (next_aux[:, :3] - self.aux_state[:, :3]) / self.dt
        foot_velocity_rel_b = quat_apply_inverse(
            root_quat, foot_velocity_w - root_velocity_w.unsqueeze(1)
        )
        foot_rel_b = quat_apply_inverse(
            root_quat, next_feet - next_aux[:, :3].unsqueeze(1)
        )

        # A swing earns reward only while the opposite foot is predicted to
        # support the body. This discourages two-foot hopping.
        opposite_support = contact.flip(-1)
        supported_swing = swing * (0.25 + 0.75 * opposite_support)
        # Asimov knee signs are mirrored: left positive, right negative.
        # Absolute angle gives both legs the same flexion target.
        knee_abs = qj.index_select(-1, self._knee_indices).abs()

        # Flex the swing knee clearly after takeoff, then extend before landing.
        swing_phase = ((self._air_time + self.dt) / 0.34).clamp(0.0, 1.0)
        swing_envelope = torch.sin(torch.pi * swing_phase).clamp_min(0.0).pow(0.65)
        knee_target = 0.10 + 0.85 * swing_envelope  # Peak: 0.95 rad (~54 degrees).

        knee_flex_quality = torch.exp(
            -((knee_abs - knee_target) / 0.22).square()
        )

        # Keep the supporting leg relatively extended under the body.
        stance_extension_quality = torch.exp(
            -((knee_abs - 0.08) / 0.16).square()
        )

        knee_bend_reward = (
            supported_swing * knee_flex_quality
            + 0.25 * contact * stance_extension_quality
        ).sum(-1)
        lift_quality = torch.exp(-((foot_z - 0.085) / 0.025).square())
        lift_reward = (supported_swing * lift_quality).sum(-1)
        lift_gate = torch.sigmoid((foot_z - 0.035) / 0.008)
        forward_swing_reward = (
            supported_swing
            * lift_gate
            * torch.tanh(F.relu(foot_velocity_rel_b[..., 0]) / 0.35)
        ).sum(-1)

        # Reward a completed step only after a real predicted contact transition:
        # takeoff -> useful airtime/clearance -> forward placement -> touchdown.
        air_time_candidate = self._air_time + self.dt
        takeoff_event = (self._last_contact > 0.5) & (contact < 0.5)
        landing_event = (self._last_contact < 0.5) & (contact > 0.5)
        landing = ((1.0 - self._last_contact) * contact).clamp(0.0, 1.0)
        self._swing_start_rel_x = torch.where(
            takeoff_event, foot_rel_b[..., 0].detach(), self._swing_start_rel_x
        )
        forward_progress = foot_rel_b[..., 0] - self._swing_start_rel_x
        air_time_quality = (
            torch.sigmoid((air_time_candidate - 0.10) / 0.025)
            * torch.sigmoid((0.42 - air_time_candidate) / 0.06)
        )
        peak_base = torch.where(takeoff_event, foot_z, self._peak_swing_z)
        peak_candidate = torch.maximum(peak_base, foot_z)
        peak_height_quality = torch.exp(-((peak_candidate - 0.085) / 0.030).square())
        placement_quality = torch.sigmoid((forward_progress - 0.040) / 0.020)
        touchdown_reward = (
            landing * air_time_quality * peak_height_quality * placement_quality
        ).sum(-1)
        self._air_time = (1.0 - contact) * air_time_candidate
        self._peak_swing_z = torch.where(landing_event, foot_z, peak_candidate)
        self._last_contact = contact
        swing_ema = 0.98 * self._swing_ema + 0.02 * swing
        swing_balance_cost = (swing_ema[:, 0] - swing_ema[:, 1]).square()
        self._swing_ema = swing_ema

        sole_point_velocity = (next_sole_points - current_sole_points) / self.dt
        sole_point_speed_sq = sole_point_velocity[..., :2].square().sum(-1).mean(-1)
        slip = (contact * sole_point_speed_sq).sum(-1) / contact.sum(-1).clamp_min(0.25)
        clearance = (swing * (foot_z - 0.085).square()).mean(-1)
        penetration = F.softplus(-foot_z / 0.01).square().mean(-1)
        # At least one foot should normally support the body.
        support_deficit = F.relu(0.65 - contact.sum(-1)).square()

        lower = self._joint_limits[:, 0]
        upper = self._joint_limits[:, 1]
        lower_violation = F.relu(lower + 0.04 - qj)
        upper_violation = F.relu(qj - upper + 0.04)
        joint_limit_cost = (lower_violation.square() + upper_violation.square()).mean(-1)
        action_rate = (action - self.last_actions).square().mean(-1)
        angular_cost = angular_b[:, :2].square().sum(-1)
        vertical_speed_cost = linear_b[:, 2].square()

        reward_rate = (
            4.0 * track_linear
            + 1.5 * track_yaw
            - 4.0 * heading_drift_cost
            - 1.5 * cross_track_cost
            + 2.0 * upright
            + 0.8 * height
            + 1.8 * lift_reward
            + 2.0 * knee_bend_reward
            + 0.8 * forward_swing_reward
            + 8.0 * touchdown_reward
            - 0.10 * swing_balance_cost
            - 0.06 * angular_cost
            - 0.04 * vertical_speed_cost
            - 0.16 * slip
            - 4.0 * flat_foot_cost
            - 3.0 * whole_sole_cost
            - 2.0 * backward_lean_cost
            - 40.0 * clearance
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
