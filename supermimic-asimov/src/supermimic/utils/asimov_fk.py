"""Differentiable forward kinematics for the Asimov 12-DoF legs.

The chain transforms and hinge axes below mirror the checked-in Asimov MJCF.
The FK is used only inside imagined rollouts; real MuJoCo contacts remain the
source of contact labels in replay.
"""

from __future__ import annotations

import torch


ASIMOV_JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
)


def _quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
  """Convert MuJoCo-order (w, x, y, z) quaternions to rotation matrices."""
  q = torch.nn.functional.normalize(quat, dim=-1, eps=1e-8)
  w, x, y, z = q.unbind(-1)
  return torch.stack(
    [
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ],
    dim=-1,
  ).reshape(*quat.shape[:-1], 3, 3)


def _axis_angle_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  """Rodrigues rotation with an axis constant in the current link frame."""
  x, y, z = axis.unbind(-1)
  zero = torch.zeros_like(x)
  skew = torch.stack(
    [zero, -z, y, z, zero, -x, -y, x, zero], dim=-1
  ).reshape(3, 3)
  eye = torch.eye(3, dtype=angle.dtype, device=angle.device)
  sin_a = torch.sin(angle)[..., None, None]
  cos_a = torch.cos(angle)[..., None, None]
  return eye + sin_a * skew + (1.0 - cos_a) * (skew @ skew)


class AsimovLegKinematics:
  """Torch FK for the left/right ankle-foot sites.

  Joint positions passed to :meth:`foot_positions` use the robot entity's
  joint order. The class maps those columns by exact joint name, so an
  actuator-order change cannot silently mirror or swap one leg.
  """

  _CHAINS = (
    {
      "side": "left",
      "offsets": (
        (0.0, 0.056569, -0.10543),
        (0.0, 0.051265, -0.051265),
        (0.0, 0.0, -0.09275),
        (0.0, 0.0, -0.15489),
        (0.0, 0.0, -0.29466),
        (-0.0015, 0.0, -0.01),
        (0.10253 + 0.04, -0.0043664, -0.0067324 - 0.025),
      ),
      "axes": (
        (0.0, 0.70711, -0.70711),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
      ),
    },
    {
      "side": "right",
      "offsets": (
        (0.0, -0.056569, -0.10543),
        (0.0, -0.051265, -0.051265),
        (0.0, 0.0, -0.09275),
        (0.0, 0.0, -0.15489),
        (0.0, 0.0, -0.29466),
        (-0.0015, 0.0, -0.01),
        (0.10247 + 0.04, 0.0042796, -0.0067324 - 0.025),
      ),
      "axes": (
        (0.0, -0.70711, -0.70711),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, -1.0, 0.0),
        (0.0, -1.0, 0.0),
        (-1.0, 0.0, 0.0),
      ),
    },
  )

  def __init__(
    self,
    joint_names: tuple[str, ...] | list[str],
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
  ) -> None:
    names = tuple(joint_names)
    if len(names) != 12 or set(names) != set(ASIMOV_JOINT_NAMES):
      raise ValueError(
        "Asimov FK requires exactly the 12 named leg joints; "
        f"received {names!r}"
      )
    self.device = torch.device(device)
    self.dtype = dtype
    self._indices = torch.tensor(
      [names.index(name) for name in ASIMOV_JOINT_NAMES],
      dtype=torch.long,
      device=self.device,
    )
    self._chains = []
    for chain in self._CHAINS:
      offsets = torch.tensor(chain["offsets"], dtype=dtype, device=self.device)
      axes = torch.nn.functional.normalize(
        torch.tensor(chain["axes"], dtype=dtype, device=self.device), dim=-1
      )
      self._chains.append((offsets, axes))

  def foot_positions(
    self,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    joint_pos: torch.Tensor,
  ) -> torch.Tensor:
    """Return left/right toe-site world positions with shape ``(..., 2, 3)``."""
    if joint_pos.shape[-1] != 12:
      raise ValueError(f"Expected 12 joint positions, got {joint_pos.shape[-1]}")
    q = joint_pos.index_select(-1, self._indices)
    root_rot = _quat_to_matrix(root_quat_w)
    feet = []

    for leg, (offsets, axes) in enumerate(self._chains):
      p = root_pos_w
      rot = root_rot
      q_offset = leg * 6
      for joint_index in range(6):
        offset = offsets[joint_index]
        p = p + torch.matmul(
          rot, offset.expand(*rot.shape[:-2], 3).unsqueeze(-1)
        ).squeeze(-1)
        joint_rot = _axis_angle_matrix(
          axes[joint_index], q[..., q_offset + joint_index]
        )
        rot = torch.matmul(rot, joint_rot)
      site_offset = offsets[6]
      p = p + torch.matmul(
        rot, site_offset.expand(*rot.shape[:-2], 3).unsqueeze(-1)
      ).squeeze(-1)
      feet.append(p)

    return torch.stack(feet, dim=-2)


  def foot_orientations(
    self,
    root_quat_w: torch.Tensor,
    joint_pos: torch.Tensor,
  ) -> torch.Tensor:
    """Return left/right toe-link world rotation matrices (..., 2, 3, 3).

    The toe-link frame is fixed to the ankle-roll frame in the Asimov MJCF.
    Its local +Z axis is the sole-up normal used by the stance flat-foot term.
    """
    if joint_pos.shape[-1] != 12:
      raise ValueError(f"Expected 12 joint positions, got {joint_pos.shape[-1]}")
    q = joint_pos.index_select(-1, self._indices)
    root_rot = _quat_to_matrix(root_quat_w)
    rotations = []
    for leg, (_offsets, axes) in enumerate(self._chains):
      rot = root_rot
      q_offset = leg * 6
      for joint_index in range(6):
        joint_rot = _axis_angle_matrix(
          axes[joint_index], q[..., q_offset + joint_index]
        )
        rot = torch.matmul(rot, joint_rot)
      rotations.append(rot)
    return torch.stack(rotations, dim=-3)


  def sole_contact_points(
    self,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    joint_pos: torch.Tensor,
  ) -> torch.Tensor:
    """Return heel-to-toe points on both sole bottoms, shape (..., 2, 4, 3).

    Points are expressed in the ankle-roll frame and transformed with the
    exact same six-joint chain used by foot_positions. They sample the actual
    Asimov ankle-roll and fixed-toe mesh bottom plane.
    """
    if joint_pos.shape[-1] != 12:
      raise ValueError(f"Expected 12 joint positions, got {joint_pos.shape[-1]}")
    q = joint_pos.index_select(-1, self._indices)
    root_rot = _quat_to_matrix(root_quat_w)
    # CUDA-graph-safe construction: avoid CPU-to-CUDA tensor copies.
    zero = joint_pos.reshape(-1)[0] * 0.0
    sole_local = torch.stack((
      torch.stack((zero - 0.040, zero, zero - 0.034)),
      torch.stack((zero + 0.045, zero, zero - 0.034)),
      torch.stack((zero + 0.115, zero, zero - 0.034)),
      torch.stack((zero + 0.170, zero, zero - 0.034)),
    ))
    soles = []
    for leg, (offsets, axes) in enumerate(self._chains):
      p = root_pos_w
      rot = root_rot
      q_offset = leg * 6
      for joint_index in range(6):
        offset = offsets[joint_index]
        p = p + torch.matmul(
          rot, offset.expand(*rot.shape[:-2], 3).unsqueeze(-1)
        ).squeeze(-1)
        joint_rot = _axis_angle_matrix(
          axes[joint_index], q[..., q_offset + joint_index]
        )
        rot = torch.matmul(rot, joint_rot)
      local = sole_local.expand(*rot.shape[:-2], *sole_local.shape)
      world = p.unsqueeze(-2) + torch.matmul(
        rot.unsqueeze(-3), local.unsqueeze(-1)
      ).squeeze(-1)
      soles.append(world)
    return torch.stack(soles, dim=-3)
