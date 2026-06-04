# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reusable Neural Robot Dynamics tools for Newton simulations.

The Newton-specific part of a learned dynamics model is not the neural network.
It is the state representation and the simulation lifecycle:

* which Newton fields form one model state,
* how relative dynamics are encoded and integrated,
* how a particular application resets and advances one learned frame, and
* how a prediction is written back into live Newton state.

This module makes those boundaries explicit and reusable:

* :class:`NeRDStateCodec` implementations cover generalized joints, rigid
  bodies, particles, and composites of those representations.
* :class:`NeRDProblem` adapts either :class:`NewtonEnv` or an arbitrary existing
  Newton run to the small reset/state/advance interface needed for collection.
* :func:`fit_nerd` performs distributed teacher collection and training.
* :meth:`TrainedNeRDModel.as_step_model` deploys the trained model through the
  same :class:`~physicsnemo.experimental.integrations.newton.NewtonStepModel`
  contract used by :class:`NewtonEnv`.

The library can infer state layouts, model dimensions, normalization, causal
windows, distributed sharding, and deployment. It intentionally does not try to
infer application-defined domain randomization, controllers, or scene-specific
step logic; users provide those through the problem runner.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from physicsnemo.core import ModelRegistry
from physicsnemo.experimental.integrations.newton.data import (
    field_to_torch,
    torch_warp_stream,
)
from physicsnemo.experimental.integrations.newton.distributed import (
    _all_reduce,
    _distribute_model,
    _rank_world_size,
    resolve_device,
)

if TYPE_CHECKING:
    from physicsnemo.experimental.integrations.newton.env import NewtonEnv
    from physicsnemo.experimental.integrations.newton.step_model import NewtonStepModel

_BODY_STATE_DIM = 13
_BODY_DELTA_DIM = 12
_TWO_PI = 2.0 * math.pi

# Newton JointType integer codes. Keeping these local preserves the optional
# dependency boundary: PhysicsNeMo does not import Newton at module load time.
_JOINT_PRISMATIC = 0
_JOINT_REVOLUTE = 1
_JOINT_FREE = 4
_CHECKPOINT_VERSION = 1

__all__ = [
    "JointLayout",
    "NeRDBodyStateCodec",
    "NeRDCompositeStateCodec",
    "NeRDDataset",
    "NeRDJointStateCodec",
    "NeRDModelSpec",
    "NeRDNormalizers",
    "NeRDParticleStateCodec",
    "NeRDProblem",
    "NeRDRolloutEvaluation",
    "NeRDStateCodec",
    "NeRDTrainingConfig",
    "TrainedNeRDModel",
    "collect_nerd_trajectories",
    "evaluate_nerd",
    "fit_nerd",
    "nerd_state_codec",
    "train_nerd",
]


def _wrap_to_pi(angles: torch.Tensor) -> torch.Tensor:
    """Map angles into ``[-pi, pi)``."""
    return angles - torch.floor((angles + math.pi) / _TWO_PI) * _TWO_PI


def _quat_inverse(quat: torch.Tensor) -> torch.Tensor:
    out = quat.clone()
    out[..., :3] = -out[..., :3]
    return out


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(dim=-1)
    bx, by, bz, bw = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        dim=-1,
    )


def _quat_rotate_inverse(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    q_vector = quat[..., :3]
    q_scalar = quat[..., 3:4]
    cross = 2.0 * torch.linalg.cross(q_vector, vector, dim=-1)
    return vector - q_scalar * cross + torch.linalg.cross(q_vector, cross, dim=-1)


def _normalize_quat(quat: torch.Tensor) -> torch.Tensor:
    return quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1.0e-8)


def _canonicalize_quat(quat: torch.Tensor) -> torch.Tensor:
    quat = _normalize_quat(quat)
    return quat * torch.where(quat[..., 3:4] < 0.0, -1.0, 1.0)


def _quat_to_rotvec(quat: torch.Tensor) -> torch.Tensor:
    quat = _canonicalize_quat(quat)
    vector = quat[..., :3]
    vector_norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(vector_norm, quat[..., 3:4].clamp_min(0.0))
    scale = torch.where(
        vector_norm > 1.0e-7,
        angle / vector_norm.clamp_min(1.0e-8),
        torch.full_like(vector_norm, 2.0),
    )
    return vector * scale


def _rotvec_to_quat(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(
        angle > 1.0e-7,
        torch.sin(half) / angle.clamp_min(1.0e-8),
        0.5 - angle.square() / 48.0,
    )
    return _normalize_quat(torch.cat((rotvec * scale, torch.cos(half)), dim=-1))


def _base_frame_transform(
    position: torch.Tensor,
    quaternion: torch.Tensor,
    linear_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    frame_position: torch.Tensor,
    frame_quaternion: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Express a free-body pose and velocity in an anchor frame."""
    position_local = _quat_rotate_inverse(frame_quaternion, position - frame_position)
    quaternion_local = _quat_mul(_quat_inverse(frame_quaternion), quaternion)
    linear_local = _quat_rotate_inverse(frame_quaternion, linear_velocity)
    angular_local = _quat_rotate_inverse(frame_quaternion, angular_velocity)
    return position_local, quaternion_local, linear_local, angular_local


def _world_frame_transform(
    position: torch.Tensor,
    quaternion: torch.Tensor,
    linear_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    frame_position: torch.Tensor,
    frame_quaternion: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform a free-body pose and velocity from an anchor frame to world."""

    def rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        q_vector = quat[..., :3]
        q_scalar = quat[..., 3:4]
        cross = 2.0 * torch.linalg.cross(q_vector, vector, dim=-1)
        return vector + q_scalar * cross + torch.linalg.cross(q_vector, cross, dim=-1)

    position_world = rotate(frame_quaternion, position) + frame_position
    quaternion_world = _quat_mul(frame_quaternion, quaternion)
    angular_world = rotate(frame_quaternion, angular_velocity)
    linear_world = rotate(frame_quaternion, linear_velocity)
    return position_world, quaternion_world, linear_world, angular_world


@dataclass(frozen=True)
class JointLayout:
    """Uniform per-world generalized-coordinate layout from a Newton model."""

    world_count: int
    dof_q: int
    dof_qd: int
    continuous_q_mask: torch.Tensor
    base_translation_mask: torch.Tensor
    root_is_free: bool
    up_axis_index: int
    q_indices: torch.Tensor | None = None
    qd_indices: torch.Tensor | None = None

    @property
    def state_dim(self) -> int:
        """Width of the concatenated ``[joint_q, joint_qd]`` state."""
        return self.dof_q + self.dof_qd

    @property
    def prediction_dim(self) -> int:
        """Width of a generalized-coordinate relative-dynamics target."""
        return self.state_dim


def _joint_layout(model: Any) -> JointLayout:
    """Infer the uniform per-world generalized-coordinate layout."""
    if int(model.articulation_count) <= 0:
        raise ValueError("joint state requires at least one articulation")
    joint_groups = _uniform_world_indices(model, "joint").cpu().numpy()
    q_start = np.asarray(model.joint_q_start.numpy())
    qd_start = np.asarray(model.joint_qd_start.numpy())
    joint_type = np.asarray(model.joint_type.numpy())
    limit_lower = np.asarray(model.joint_limit_lower.numpy())
    limit_upper = np.asarray(model.joint_limit_upper.numpy())
    q_indices = _joint_coordinate_indices(joint_groups, q_start, "position")
    qd_indices = _joint_coordinate_indices(joint_groups, qd_start, "velocity")
    dof_q = int(q_indices.shape[1])
    dof_qd = int(qd_indices.shape[1])
    world_count = int(joint_groups.shape[0])
    template_joint_types = joint_type[joint_groups[0]]
    template_q_widths = np.diff(q_start)[joint_groups[0]]
    template_qd_widths = np.diff(qd_start)[joint_groups[0]]
    for group in joint_groups[1:]:
        if not (
            np.array_equal(joint_type[group], template_joint_types)
            and np.array_equal(np.diff(q_start)[group], template_q_widths)
            and np.array_equal(np.diff(qd_start)[group], template_qd_widths)
        ):
            raise ValueError(
                "joint state requires the same joint topology in every world"
            )

    continuous = np.zeros(dof_q, dtype=bool)
    base_translation = np.zeros(dof_q, dtype=bool)
    q_local = {int(index): local for local, index in enumerate(q_indices[0])}
    articulation_start = getattr(model, "articulation_start", None)
    root_joints = (
        set(np.asarray(articulation_start.numpy())[:-1].tolist())
        if articulation_start is not None
        else {int(joint_groups[0, 0])}
    )
    root_is_free = False
    for joint in joint_groups[0]:
        q0, q1 = int(q_start[joint]), int(q_start[joint + 1])
        qd0 = int(qd_start[joint])
        joint_kind = int(joint_type[joint])
        local_q = [q_local[index] for index in range(q0, q1)]
        if (
            joint_kind == _JOINT_REVOLUTE
            and float(limit_upper[qd0] - limit_lower[qd0]) > _TWO_PI
        ):
            continuous[local_q] = True
        if int(joint) in root_joints:
            root_is_free |= joint_kind == _JOINT_FREE
            if joint_kind == _JOINT_FREE:
                base_translation[local_q[:3]] = True
            elif joint_kind == _JOINT_PRISMATIC:
                base_translation[local_q] = True
    up_axis = getattr(model, "up_axis", 2)
    return JointLayout(
        world_count=world_count,
        dof_q=dof_q,
        dof_qd=dof_qd,
        continuous_q_mask=torch.as_tensor(continuous),
        base_translation_mask=torch.as_tensor(base_translation),
        root_is_free=root_is_free,
        up_axis_index=int(getattr(up_axis, "value", up_axis)),
        q_indices=q_indices,
        qd_indices=qd_indices,
    )


def _joint_coordinate_indices(
    joint_groups: np.ndarray, starts: np.ndarray, name: str
) -> torch.Tensor:
    groups = [
        np.concatenate(
            tuple(
                np.arange(starts[joint], starts[joint + 1], dtype=np.int64)
                for joint in joints
            )
        )
        for joints in joint_groups
    ]
    counts = {len(group) for group in groups}
    if len(counts) != 1 or not counts or next(iter(counts)) == 0:
        raise ValueError(
            f"joint state requires equal non-zero {name} coordinate counts per world; "
            f"got {[len(group) for group in groups]}"
        )
    return torch.as_tensor(np.stack(groups), dtype=torch.long)


def _anchor_base(
    q: torch.Tensor, qd: torch.Tensor, layout: JointLayout
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove translating-root position from generalized state."""
    if layout.root_is_free:
        raise NotImplementedError(
            "joint-space robot-centric framing does not support free roots; "
            "use NeRDBodyStateCodec for free-floating systems"
        )
    mask = layout.base_translation_mask.to(q.device)
    if not bool(mask.any()):
        return q, qd
    q = q.clone()
    q[..., mask] = 0.0
    return q, qd


def _state_to_input(
    q: torch.Tensor,
    qd: torch.Tensor,
    *,
    layout: JointLayout,
    robot_centric: bool = True,
) -> torch.Tensor:
    """Encode generalized state for a NeRD model."""
    q, qd = _anchor_base(q, qd, layout) if robot_centric else (q, qd)
    return torch.cat((q, qd), dim=-1)


def _full_continuous_mask(layout: JointLayout, device: torch.device) -> torch.Tensor:
    return torch.cat(
        (
            layout.continuous_q_mask,
            torch.zeros(layout.dof_qd, dtype=torch.bool),
        )
    ).to(device)


def _next_state_to_delta(
    current: torch.Tensor, next_state: torch.Tensor, layout: JointLayout
) -> torch.Tensor:
    """Encode one generalized-coordinate transition as a wrapped delta."""
    delta = next_state - current
    mask = _full_continuous_mask(layout, delta.device)
    if bool(mask.any()):
        delta = delta.clone()
        delta[..., mask] = _wrap_to_pi(delta[..., mask])
    return delta


def _delta_to_next_state(
    current: torch.Tensor, delta: torch.Tensor, layout: JointLayout
) -> torch.Tensor:
    """Integrate a generalized-coordinate delta and wrap continuous angles."""
    next_state = current + delta
    mask = _full_continuous_mask(layout, next_state.device)
    if bool(mask.any()):
        next_state = next_state.clone()
        next_state[..., mask] = _wrap_to_pi(next_state[..., mask])
    return next_state


def _canonicalize_body_state(state: torch.Tensor) -> torch.Tensor:
    """Normalize body quaternions and choose a deterministic sign."""
    if state.ndim == 0 or state.shape[-1] != _BODY_STATE_DIM:
        raise ValueError("body state must have shape [..., 13]")
    state = state.clone()
    state[..., 3:7] = _canonicalize_quat(state[..., 3:7])
    return state


def _body_state_tokens(
    state: Any, *, device: str | torch.device | None = None
) -> torch.Tensor:
    """Pack live Newton ``body_q`` and ``body_qd`` into canonical tokens."""
    body_q = field_to_torch(state.body_q, device=device, dtype=torch.float32)
    body_qd = field_to_torch(state.body_qd, device=device, dtype=torch.float32)
    if body_q.ndim != 2 or body_q.shape[-1] != 7:
        raise ValueError("state.body_q must have shape [bodies, 7]")
    if body_qd.shape != (body_q.shape[0], 6):
        raise ValueError("state.body_qd must have shape [bodies, 6]")
    return _canonicalize_body_state(torch.cat((body_q, body_qd), dim=-1))


def _body_state_to_delta(
    current: torch.Tensor, next_state: torch.Tensor
) -> torch.Tensor:
    """Encode body motion as position, rotation-vector, and velocity deltas."""
    if current.shape != next_state.shape:
        raise ValueError("current and next_state must have the same body state shape")
    current = _canonicalize_body_state(current)
    next_state = _canonicalize_body_state(next_state)
    relative_quat = _quat_mul(next_state[..., 3:7], _quat_inverse(current[..., 3:7]))
    return torch.cat(
        (
            next_state[..., :3] - current[..., :3],
            _quat_to_rotvec(relative_quat),
            next_state[..., 7:] - current[..., 7:],
        ),
        dim=-1,
    )


def _delta_to_body_state(current: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Integrate a body-state relative-dynamics target."""
    current = _canonicalize_body_state(current)
    expected = (*current.shape[:-1], _BODY_DELTA_DIM)
    if delta.shape != expected:
        raise ValueError(f"delta must have shape {expected}, got {tuple(delta.shape)}")
    next_quat = _canonicalize_quat(
        _quat_mul(_rotvec_to_quat(delta[..., 3:6]), current[..., 3:7])
    )
    return torch.cat(
        (
            current[..., :3] + delta[..., :3],
            next_quat,
            current[..., 7:] + delta[..., 6:],
        ),
        dim=-1,
    )


@dataclass(frozen=True)
class NeRDModelSpec:
    """Dimensions inferred by a NeRD workflow for a dynamics model.

    ``input_dim`` and ``prediction_dim`` are always the final feature widths.
    ``input_shape`` and ``prediction_shape`` include any entity dimensions. For
    example, a joint-space model has ``input_shape=(features,)`` while an
    entity-aware rigid-body model has ``input_shape=(bodies, features)``.
    """

    input_dim: int
    prediction_dim: int
    context_frames: int
    input_shape: tuple[int, ...] = ()
    prediction_shape: tuple[int, ...] = ()

    @property
    def entity_count(self) -> int | None:
        """Entity count for an entity-token state, otherwise ``None``."""
        return self.input_shape[-2] if len(self.input_shape) == 2 else None


@dataclass
class NeRDTrainingConfig:
    """Architecture-neutral NeRD optimization settings."""

    context_frames: int = 10
    epochs: int = 50
    steps_per_epoch: int = 500
    batch_size: int = 512
    lr_start: float = 1.0e-3
    lr_end: float = 1.0e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    normalization_floor: float = 1.0e-6
    active_delta_threshold: float = 1.0e-9

    def __post_init__(self) -> None:
        for name in ("context_frames", "epochs", "steps_per_epoch", "batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("lr_start", "lr_end", "grad_clip", "normalization_floor"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("weight_decay", "active_delta_threshold"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


class NeRDStateCodec(ABC):
    """Read, encode, integrate, and write one fixed-topology Newton state.

    A codec exposes one dense batch of equal-topology Newton worlds. The first
    dimension is always the world/trajectory batch. Remaining dimensions are
    model state, for example ``(features,)`` for one articulation or
    ``(entities, features)`` for bodies and particles.
    """

    name: str
    batch_size: int
    state_shape: tuple[int, ...]
    prediction_shape: tuple[int, ...]

    @abstractmethod
    def read(self, state: Any) -> torch.Tensor:
        """Read a stable state snapshot shaped ``[batch, *state_shape]``."""

    @abstractmethod
    def write(self, state: Any, value: torch.Tensor) -> None:
        """Write ``value`` shaped ``[batch, *state_shape]`` into Newton state."""

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        """Transform raw state into model input state, preserving its shape."""
        return state

    def state_to_delta(
        self, current: torch.Tensor, next_state: torch.Tensor
    ) -> torch.Tensor:
        """Encode one transition as a relative dynamics target."""
        return next_state - current

    def delta_to_state(
        self, current: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        """Integrate a predicted relative dynamics target."""
        return current + delta

    def finalize_state(self, state: Any) -> None:
        """Update dependent Newton fields after :meth:`write`.

        Most maximal-coordinate codecs need no finalization. Generalized-coordinate
        codecs use this hook to refresh body poses and velocities.
        """

    def compatibility_signature(self) -> tuple[Any, ...]:
        """Batch-independent signature used to reject semantically incompatible codecs."""
        return (
            type(self).__module__,
            type(self).__qualname__,
            self.state_shape,
            self.prediction_shape,
        )


class NeRDJointStateCodec(NeRDStateCodec):
    """Generalized-coordinate codec for one replicated articulation per world."""

    def __init__(
        self,
        model: Any | None = None,
        *,
        layout: JointLayout | None = None,
        robot_centric: bool = True,
    ) -> None:
        if layout is None:
            if model is None:
                raise ValueError("model or layout is required")
            layout = _joint_layout(model)
        self.name = "joint"
        self.model = model
        self.layout = layout
        self.robot_centric = bool(robot_centric)
        self.batch_size = int(layout.world_count)
        self.state_shape = (int(layout.state_dim),)
        self.prediction_shape = (int(layout.prediction_dim),)

    def read(self, state: Any) -> torch.Tensor:
        q = field_to_torch(state.joint_q, dtype=torch.float32)
        qd = field_to_torch(state.joint_qd, dtype=torch.float32)
        if self.layout.q_indices is not None and self.layout.qd_indices is not None:
            q = q.index_select(0, self.layout.q_indices.to(q.device).reshape(-1))
            qd = qd.index_select(0, self.layout.qd_indices.to(qd.device).reshape(-1))
        return torch.cat(
            (
                q.reshape(self.batch_size, self.layout.dof_q),
                qd.reshape(self.batch_size, self.layout.dof_qd),
            ),
            dim=-1,
        ).clone()

    def write(self, state: Any, value: torch.Tensor) -> None:
        value = _validate_state_value(value, self.batch_size, self.state_shape)
        q = value[..., : self.layout.dof_q].reshape(-1)
        qd = value[..., self.layout.dof_q :].reshape(-1)
        target_q = field_to_torch(state.joint_q)
        target_qd = field_to_torch(state.joint_qd)
        with torch.no_grad():
            if self.layout.q_indices is None or self.layout.qd_indices is None:
                target_q.copy_(q)
                target_qd.copy_(qd)
            else:
                target_q.index_copy_(
                    0, self.layout.q_indices.to(target_q.device).reshape(-1), q
                )
                target_qd.index_copy_(
                    0, self.layout.qd_indices.to(target_qd.device).reshape(-1), qd
                )

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        return _state_to_input(
            state[..., : self.layout.dof_q],
            state[..., self.layout.dof_q :],
            layout=self.layout,
            robot_centric=self.robot_centric,
        )

    def state_to_delta(
        self, current: torch.Tensor, next_state: torch.Tensor
    ) -> torch.Tensor:
        return _next_state_to_delta(current, next_state, self.layout)

    def delta_to_state(
        self, current: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        return _delta_to_next_state(current, delta, self.layout)

    def finalize_state(self, state: Any) -> None:
        if self.model is None or not hasattr(state, "body_q"):
            return
        from physicsnemo.experimental.integrations.newton.dependencies import (
            require_newton,
        )

        with torch_warp_stream(field_to_torch(state.joint_q).device):
            require_newton().eval_fk(self.model, state.joint_q, state.joint_qd, state)

    def compatibility_signature(self) -> tuple[Any, ...]:
        return (
            type(self).__module__,
            type(self).__qualname__,
            self.state_shape,
            self.prediction_shape,
            self.robot_centric,
            self.layout.root_is_free,
            self.layout.up_axis_index,
            tuple(self.layout.continuous_q_mask.tolist()),
            tuple(self.layout.base_translation_mask.tolist()),
        )


class _NeRDEntityStateCodec(NeRDStateCodec):
    """Shared fixed-topology world indexing for body and particle codecs."""

    entity: str
    indices: torch.Tensor

    def __init__(
        self,
        model: Any,
        *,
        entity: str,
        state_width: int,
        prediction_width: int,
        indices: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        self.name = entity
        self.entity = entity
        if indices is None:
            indices = _uniform_world_indices(model, entity)
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        if self.indices.ndim != 2 or self.indices.shape[1] == 0:
            raise ValueError(
                f"{entity} indices must have shape [worlds, entities_per_world]"
            )
        self.batch_size = int(self.indices.shape[0])
        self.state_shape = (int(self.indices.shape[1]), state_width)
        self.prediction_shape = (int(self.indices.shape[1]), prediction_width)

    def _indices_on(self, device: torch.device) -> torch.Tensor:
        return self.indices.to(device=device)

    def compatibility_signature(self) -> tuple[Any, ...]:
        return (
            type(self).__module__,
            type(self).__qualname__,
            self.state_shape,
            self.prediction_shape,
        )


class NeRDBodyStateCodec(_NeRDEntityStateCodec):
    """Maximal-coordinate rigid-body state codec.

    Body state is ``[position, quaternion, spatial velocity]`` with width 13.
    Relative orientation is represented by a three-component rotation vector,
    so the prediction width is 12.
    """

    def __init__(
        self,
        model: Any,
        *,
        indices: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        super().__init__(
            model,
            entity="body",
            state_width=13,
            prediction_width=12,
            indices=indices,
        )

    def read(self, state: Any) -> torch.Tensor:
        q = field_to_torch(state.body_q, dtype=torch.float32)
        qd = field_to_torch(state.body_qd, dtype=torch.float32)
        index = self._indices_on(q.device).reshape(-1)
        value = torch.cat((q.index_select(0, index), qd.index_select(0, index)), dim=-1)
        return _canonicalize_body_state(
            value.reshape(self.batch_size, *self.state_shape)
        )

    def write(self, state: Any, value: torch.Tensor) -> None:
        value = _canonicalize_body_state(
            _validate_state_value(value, self.batch_size, self.state_shape)
        ).reshape(-1, self.state_shape[-1])
        q = field_to_torch(state.body_q)
        qd = field_to_torch(state.body_qd)
        index = self._indices_on(q.device).reshape(-1)
        with torch.no_grad():
            q.index_copy_(0, index, value[:, :7])
            qd.index_copy_(0, index, value[:, 7:])

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        return _canonicalize_body_state(state)

    def state_to_delta(
        self, current: torch.Tensor, next_state: torch.Tensor
    ) -> torch.Tensor:
        return _body_state_to_delta(current, next_state)

    def delta_to_state(
        self, current: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        return _delta_to_body_state(current, delta)


class NeRDParticleStateCodec(_NeRDEntityStateCodec):
    """Particle/continuum codec using per-particle position and velocity."""

    def __init__(
        self,
        model: Any,
        *,
        indices: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        super().__init__(
            model,
            entity="particle",
            state_width=6,
            prediction_width=6,
            indices=indices,
        )

    def read(self, state: Any) -> torch.Tensor:
        q = field_to_torch(state.particle_q, dtype=torch.float32)
        qd = field_to_torch(state.particle_qd, dtype=torch.float32)
        index = self._indices_on(q.device).reshape(-1)
        value = torch.cat((q.index_select(0, index), qd.index_select(0, index)), dim=-1)
        return value.reshape(self.batch_size, *self.state_shape).clone()

    def write(self, state: Any, value: torch.Tensor) -> None:
        value = _validate_state_value(value, self.batch_size, self.state_shape).reshape(
            -1, self.state_shape[-1]
        )
        q = field_to_torch(state.particle_q)
        qd = field_to_torch(state.particle_qd)
        index = self._indices_on(q.device).reshape(-1)
        with torch.no_grad():
            q.index_copy_(0, index, value[:, :3])
            qd.index_copy_(0, index, value[:, 3:])


class NeRDCompositeStateCodec(NeRDStateCodec):
    """Flatten several codecs into one vector-state NeRD problem.

    Composite state is the general escape hatch for coupled Newton scenes. Each
    component retains its physically correct relative-delta codec; only the
    model-facing representation is flattened and concatenated.
    """

    def __init__(self, *components: NeRDStateCodec) -> None:
        if not components:
            raise ValueError("at least one component codec is required")
        batch_sizes = {component.batch_size for component in components}
        if len(batch_sizes) != 1:
            raise ValueError("all composite codecs must use the same world batch size")
        self.components = tuple(components)
        self.name = "+".join(component.name for component in components)
        self.batch_size = components[0].batch_size
        self._state_sizes = tuple(
            int(np.prod(component.state_shape)) for component in components
        )
        self._prediction_sizes = tuple(
            int(np.prod(component.prediction_shape)) for component in components
        )
        self.state_shape = (sum(self._state_sizes),)
        self.prediction_shape = (sum(self._prediction_sizes),)

    def read(self, state: Any) -> torch.Tensor:
        return torch.cat(
            tuple(
                component.read(state).flatten(start_dim=1)
                for component in self.components
            ),
            dim=-1,
        )

    def write(self, state: Any, value: torch.Tensor) -> None:
        value = _validate_state_value(value, self.batch_size, self.state_shape)
        for component, part in zip(
            self.components, value.split(self._state_sizes, dim=-1)
        ):
            component.write(
                state, part.reshape(self.batch_size, *component.state_shape)
            )

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        encoded = []
        for component, part in zip(
            self.components, state.split(self._state_sizes, dim=-1)
        ):
            shaped = part.reshape(*part.shape[:-1], *component.state_shape)
            encoded.append(
                component.encode_state(shaped).flatten(
                    start_dim=-len(component.state_shape)
                )
            )
        return torch.cat(tuple(encoded), dim=-1)

    def state_to_delta(
        self, current: torch.Tensor, next_state: torch.Tensor
    ) -> torch.Tensor:
        deltas = []
        current_parts = current.split(self._state_sizes, dim=-1)
        next_parts = next_state.split(self._state_sizes, dim=-1)
        for component, cur, nxt in zip(self.components, current_parts, next_parts):
            prefix = cur.shape[:-1]
            cur = cur.reshape(*prefix, *component.state_shape)
            nxt = nxt.reshape(*prefix, *component.state_shape)
            deltas.append(
                component.state_to_delta(cur, nxt).flatten(
                    start_dim=-len(component.prediction_shape)
                )
            )
        return torch.cat(tuple(deltas), dim=-1)

    def delta_to_state(
        self, current: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        states = []
        current_parts = current.split(self._state_sizes, dim=-1)
        delta_parts = delta.split(self._prediction_sizes, dim=-1)
        for component, cur, part in zip(self.components, current_parts, delta_parts):
            prefix = cur.shape[:-1]
            cur = cur.reshape(*prefix, *component.state_shape)
            part = part.reshape(*prefix, *component.prediction_shape)
            states.append(
                component.delta_to_state(cur, part).flatten(
                    start_dim=-len(component.state_shape)
                )
            )
        return torch.cat(tuple(states), dim=-1)

    def finalize_state(self, state: Any) -> None:
        for component in self.components:
            component.finalize_state(state)

    def compatibility_signature(self) -> tuple[Any, ...]:
        return (
            type(self).__module__,
            type(self).__qualname__,
            tuple(component.compatibility_signature() for component in self.components),
        )


def nerd_state_codec(
    model: Any,
    representation: str | Sequence[str] = "auto",
    *,
    robot_centric: bool = True,
) -> NeRDStateCodec:
    """Build a ready NeRD state codec from a finalized Newton model.

    ``"auto"`` prefers generalized coordinates for articulated models, then
    builds particle/body entity codecs from the dynamic state families present.
    Coupled particle-body scenes become a composite codec. Pass an explicit
    representation or sequence such as ``("joint", "particle")`` when the
    desired learned state is ambiguous.
    """
    if not isinstance(representation, str):
        return NeRDCompositeStateCodec(
            *(
                nerd_state_codec(model, item, robot_centric=robot_centric)
                for item in representation
            )
        )
    if representation == "joint":
        return NeRDJointStateCodec(model, robot_centric=robot_centric)
    if representation == "body":
        return NeRDBodyStateCodec(model)
    if representation == "particle":
        return NeRDParticleStateCodec(model)
    if representation != "auto":
        raise ValueError(
            "representation must be 'auto', 'joint', 'body', 'particle', or a sequence"
        )

    components: list[NeRDStateCodec] = []
    has_generalized_state = (
        int(getattr(model, "articulation_count", 0)) > 0
        and int(getattr(model, "joint_count", 0)) > 0
    )
    if has_generalized_state:
        joint = NeRDJointStateCodec(model, robot_centric=robot_centric)
        if robot_centric and joint.layout.root_is_free:
            components.append(NeRDBodyStateCodec(model))
        else:
            components.append(joint)
    if _has_per_world_entities(model, "particle"):
        components.append(NeRDParticleStateCodec(model))
    if not has_generalized_state and _has_per_world_entities(model, "body"):
        components.append(NeRDBodyStateCodec(model))
    if not components:
        raise ValueError(
            "could not infer a NeRD state representation from this Newton model; "
            "pass an explicit custom NeRDStateCodec"
        )
    return (
        components[0] if len(components) == 1 else NeRDCompositeStateCodec(*components)
    )


@dataclass
class NeRDProblem:
    """One Newton teacher run adapted to NeRD collection.

    Args:
        codec: State representation learned by the model.
        get_state: Callable returning the current Newton state.
        reset: Callable resetting/randomizing one batch of worlds.
        advance: Callable advancing one teacher frame for the supplied inputs.
        sample_inputs: Optional callable returning global per-world features
            ``[worlds, features]`` or entity-aligned features
            ``[worlds, entities, features]`` for a frame. Omit it for autonomous
            dynamics. The callable may close over application state when inputs
            come from a feedback controller.
    """

    codec: NeRDStateCodec
    get_state: Callable[[], Any]
    reset: Callable[[np.random.Generator], None]
    advance: Callable[[torch.Tensor, int], None]
    sample_inputs: Callable[[np.random.Generator, int, int], Any] | None = None
    name: str = "Newton"
    environment: Any | None = None
    frame_dt: float | None = None

    @property
    def batch_size(self) -> int:
        """Number of trajectories generated by each reset/rollout."""
        return self.codec.batch_size

    @classmethod
    def from_env(
        cls,
        env: NewtonEnv,
        *,
        state_codec: NeRDStateCodec | str | Sequence[str] = "auto",
        randomize: Callable[[NewtonEnv, np.random.Generator], None] | None = None,
        sample_inputs: Callable[[np.random.Generator, int, int], Any] | None = None,
        apply_inputs: Callable[[NewtonEnv, torch.Tensor, int, int], None] | None = None,
        robot_centric: bool = True,
        name: str = "Newton",
    ) -> NeRDProblem:
        """Adapt a standard :class:`NewtonEnv` lifecycle to NeRD.

        ``randomize`` runs after :meth:`NewtonEnv.reset` and only needs to apply
        application-specific domain randomization. ``apply_inputs`` runs
        after force clearing before every solver substep, so it works for control
        fields as well as state forces.
        """
        codec = (
            state_codec
            if isinstance(state_codec, NeRDStateCodec)
            else nerd_state_codec(env.model, state_codec, robot_centric=robot_centric)
        )

        def reset_env(rng: np.random.Generator) -> None:
            env.reset()
            if randomize is not None:
                randomize(env, rng)
                if env.collide_on_reset:
                    env.collide()

        def advance_env(inputs: torch.Tensor, frame: int) -> None:
            before_substep = None
            if apply_inputs is not None:

                def apply_before_substep(
                    state: Any,
                    control: Any,
                    contacts: Any,
                    dt: float,
                    substep: int,
                ) -> None:
                    del state, control, contacts, dt
                    apply_inputs(env, inputs, frame, substep)

                before_substep = apply_before_substep

            env.step(before_substep=before_substep)

        return cls(
            codec=codec,
            get_state=lambda: env.state,
            reset=reset_env,
            advance=advance_env,
            sample_inputs=sample_inputs,
            name=name,
            environment=env,
            frame_dt=env.frame_dt,
        )


@dataclass
class NeRDDataset:
    """Teacher states and inputs collected for a NeRD problem."""

    states: torch.Tensor
    codec: NeRDStateCodec
    inputs: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    frame_dt: float | None = None

    def __post_init__(self) -> None:
        expected_ndim = 2 + len(self.codec.state_shape)
        if self.states.ndim != expected_ndim:
            raise ValueError(
                "states must have shape "
                f"[trajectories, frames, *state_shape]; got {tuple(self.states.shape)}"
            )
        if self.states.shape[0] == 0 or self.states.shape[1] < 2:
            raise ValueError(
                "states must contain at least one trajectory and two frames"
            )
        expected_state = (*self.states.shape[:2], *self.codec.state_shape)
        if tuple(self.states.shape) != expected_state:
            raise ValueError(
                f"states must have shape {expected_state}, got {tuple(self.states.shape)}"
            )
        if self.inputs is None:
            self.inputs = self.states.new_empty(
                (self.states.shape[0], self.states.shape[1] - 1, 0)
            )
        if self.inputs.ndim < 3:
            raise ValueError(
                "inputs must have shape [trajectories, frames, *external_input_shape]"
            )
        if self.inputs.shape[:2] != (
            self.states.shape[0],
            self.states.shape[1] - 1,
        ):
            raise ValueError("inputs must contain one frame for every state transition")
        if self.frame_dt is not None and (
            not math.isfinite(self.frame_dt) or self.frame_dt <= 0.0
        ):
            raise ValueError("frame_dt must be finite and positive when provided")

    @property
    def external_input_dim(self) -> int:
        """Final feature width of each global or per-entity input."""
        return int(self.inputs.shape[-1])

    @property
    def external_input_shape(self) -> tuple[int, ...]:
        """Per-frame global or entity-aligned inputs shape."""
        return tuple(self.inputs.shape[2:])


def collect_nerd_trajectories(
    problem: NeRDProblem,
    *,
    num_trajectories: int,
    num_frames: int,
    device: str | torch.device | None = None,
    seed: int = 0,
    max_abs_state: float | None = None,
    trajectory_filter: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    | None = None,
    log: Callable[[str], None] | None = print,
) -> NeRDDataset:
    """Collect a distributed shard of teacher trajectories from any NeRD problem.

    Inputs may be global per world or aligned with the entities in the
    encoded state. Their shape is inferred from the first frame and must remain
    fixed, while their values may vary freely by trajectory and frame. When
    ``device`` is omitted, collection follows the Newton state or active
    distributed rank.
    """
    if num_trajectories <= 0 or num_frames <= 0:
        raise ValueError("num_trajectories and num_frames must be positive")
    torch_device = resolve_device(device) if device is not None else None
    rank, world_size = _rank_world_size()
    if num_trajectories < world_size:
        raise ValueError(
            f"num_trajectories ({num_trajectories}) must be at least the "
            f"distributed world size ({world_size})"
        )
    base, remainder = divmod(num_trajectories, world_size)
    local_target = base + int(rank < remainder)
    rng = np.random.default_rng(seed + rank * 1_000_003)
    state_batches: list[torch.Tensor] = []
    input_batches: list[torch.Tensor] = []
    collected = 0
    external_input_shape: tuple[int, ...] | None = None

    while collected < local_target:
        problem.reset(rng)
        initial = problem.codec.read(problem.get_state())
        if torch_device is None:
            torch_device = resolve_device(initial.device)
        snapshots = [initial.to(torch_device, dtype=torch.float32)]
        inputs = []
        for frame in range(num_frames):
            if problem.sample_inputs is None:
                frame_inputs = torch.empty(
                    (problem.batch_size, 0), device=torch_device, dtype=torch.float32
                )
            else:
                frame_inputs = torch.as_tensor(
                    problem.sample_inputs(rng, problem.batch_size, frame),
                    device=torch_device,
                    dtype=torch.float32,
                )
                if frame_inputs.ndim < 2 or frame_inputs.shape[0] != problem.batch_size:
                    raise ValueError(
                        "sample_inputs must return shape "
                        "[problem.batch_size, *external_input_shape]"
                    )
            if external_input_shape is None:
                external_input_shape = tuple(frame_inputs.shape[1:])
            elif tuple(frame_inputs.shape[1:]) != external_input_shape:
                raise ValueError(
                    "sample_inputs must return a consistent shape; "
                    f"expected {external_input_shape}, "
                    f"got {tuple(frame_inputs.shape[1:])}"
                )
            inputs.append(frame_inputs.clone())
            problem.advance(frame_inputs, frame)
            snapshots.append(
                problem.codec.read(problem.get_state()).to(
                    torch_device, dtype=torch.float32
                )
            )

        states = torch.stack(tuple(snapshots), dim=1)
        input_tensor = torch.stack(tuple(inputs), dim=1)
        valid = torch.isfinite(states).flatten(start_dim=1).all(dim=1)
        valid &= torch.isfinite(input_tensor).flatten(start_dim=1).all(dim=1)
        if max_abs_state is not None:
            valid &= states.abs().flatten(start_dim=1).amax(dim=1) < max_abs_state
        if trajectory_filter is not None:
            custom = torch.as_tensor(
                trajectory_filter(states, input_tensor), device=valid.device
            )
            if custom.shape != valid.shape:
                raise ValueError(
                    "trajectory_filter must return shape "
                    f"{tuple(valid.shape)}, got {tuple(custom.shape)}"
                )
            valid &= custom.bool()
        states, input_tensor = states[valid], input_tensor[valid]
        if states.shape[0] == 0:
            raise RuntimeError(
                "every collected trajectory was rejected; narrow the reset or "
                "inputs distribution"
            )
        take = min(local_target - collected, states.shape[0])
        state_batches.append(states[:take])
        input_batches.append(input_tensor[:take])
        collected += take
        if rank == 0 and log is not None:
            suffix = " on rank 0" if world_size > 1 else ""
            log(f"collected {collected}/{local_target} trajectories{suffix}")

    if torch_device is None:
        raise RuntimeError("trajectory collection did not resolve a device")
    global_count = torch.tensor(collected, device=torch_device, dtype=torch.int64)
    if world_size > 1:
        _all_reduce(global_count)
    return NeRDDataset(
        states=torch.cat(tuple(state_batches), dim=0),
        inputs=torch.cat(tuple(input_batches), dim=0),
        codec=problem.codec,
        frame_dt=problem.frame_dt,
        metadata={
            "trajectory_count": int(global_count),
            "requested_trajectory_count": num_trajectories,
            "distributed_world_size": world_size,
            "frames_per_trajectory": num_frames,
        },
    )


@dataclass
class NeRDNormalizers:
    """Frozen model-input and relative-dynamics normalization statistics."""

    input_mean: torch.Tensor
    input_std: torch.Tensor
    target_mean: torch.Tensor
    target_std: torch.Tensor

    def to(self, device: str | torch.device) -> NeRDNormalizers:
        """Move all statistics to ``device``."""
        return NeRDNormalizers(
            self.input_mean.to(device),
            self.input_std.to(device),
            self.target_mean.to(device),
            self.target_std.to(device),
        )


@dataclass
class TrainedNeRDModel:
    """A trained model plus the Newton codec and metadata needed for deployment."""

    model: torch.nn.Module
    normalizers: NeRDNormalizers
    codec: NeRDStateCodec
    config: NeRDTrainingConfig
    external_input_shape: tuple[int, ...]
    active_delta_mask: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)
    frame_dt: float | None = None

    def compile_for_inference(
        self,
        *,
        device: str | torch.device | None = None,
        mode: str = "reduce-overhead",
    ) -> TrainedNeRDModel:
        """Return a deployment copy accelerated with :func:`torch.compile`.

        Compilation is lazy, so the first rollout for each history length pays
        the compilation cost. Run one untimed warmup rollout before measuring
        latency. The returned object remains checkpoint-compatible: :meth:`save`
        serializes the original model rather than the compiled runtime wrapper.

        Args:
            device: Inference device. Defaults to the model's current device.
            mode: Compilation mode passed to :func:`torch.compile`.
        """
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch build")
        torch_device = resolve_device(
            device if device is not None else self.active_delta_mask.device
        )
        model = deepcopy(_checkpoint_model(self.model)).to(torch_device).eval()
        return TrainedNeRDModel(
            model=_CompiledNeRDModel(model, mode=mode),
            normalizers=self.normalizers.to(torch_device),
            codec=self.codec,
            config=self.config,
            external_input_shape=self.external_input_shape,
            active_delta_mask=self.active_delta_mask.to(torch_device),
            metadata={**self.metadata, "inference_compile_mode": mode},
            frame_dt=self.frame_dt,
        )

    @property
    def external_input_dim(self) -> int:
        """Final feature width of each global or per-entity application input."""
        return self.external_input_shape[-1]

    def save(self, path: str | Path) -> None:
        """Save a portable, versioned NeRD state-dict bundle.

        The built-in NeRD models, PhysicsNeMo ``FullyConnected``, and built-in
        codecs reconstruct automatically. Loading a bundle made with another
        model or custom codec requires passing the corresponding object to
        :meth:`load`.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_model = _checkpoint_model(self.model)
        metadata = dict(self.metadata)
        metadata.pop("inference_compile_mode", None)
        torch.save(
            {
                "format": "physicsnemo.experimental.newton.nerd",
                "version": _CHECKPOINT_VERSION,
                "model": _model_descriptor(checkpoint_model),
                "model_state": checkpoint_model.state_dict(),
                "codec": _codec_descriptor(self.codec),
                "codec_signature": self.codec.compatibility_signature(),
                "normalizers": {
                    "input_mean": self.normalizers.input_mean,
                    "input_std": self.normalizers.input_std,
                    "target_mean": self.normalizers.target_mean,
                    "target_std": self.normalizers.target_std,
                },
                "config": asdict(self.config),
                "external_input_shape": self.external_input_shape,
                "active_delta_mask": self.active_delta_mask,
                "metadata": metadata,
                "frame_dt": self.frame_dt,
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device | None = None,
        model: torch.nn.Module | None = None,
        codec: NeRDStateCodec | None = None,
    ) -> TrainedNeRDModel:
        """Load a bundle saved by :meth:`save`.

        Pass ``model`` or ``codec`` when the saved bundle used a custom object
        that cannot be reconstructed from public PhysicsNeMo/built-in metadata.
        """
        device = resolve_device(device)
        bundle = torch.load(path, map_location=device, weights_only=True)
        if (
            not isinstance(bundle, dict)
            or bundle.get("format") != "physicsnemo.experimental.newton.nerd"
            or bundle.get("version") != _CHECKPOINT_VERSION
        ):
            raise ValueError(f"{path} is not a supported {cls.__name__} checkpoint")
        model = model or _model_from_descriptor(bundle["model"])
        if model is None:
            raise ValueError(
                "checkpoint used a custom Torch model; pass model=... to load it"
            )
        model.load_state_dict(bundle["model_state"])
        model = model.to(device)
        codec = codec or _codec_from_descriptor(bundle["codec"])
        if codec is None:
            raise ValueError(
                "checkpoint used a custom NeRD codec; pass codec=... to load it"
            )
        if codec.compatibility_signature() != tuple(bundle["codec_signature"]):
            raise ValueError("provided codec is incompatible with the saved NeRD codec")
        normalizers = bundle["normalizers"]
        return cls(
            model=model,
            normalizers=NeRDNormalizers(**normalizers),
            codec=codec,
            config=NeRDTrainingConfig(**bundle["config"]),
            external_input_shape=tuple(bundle["external_input_shape"]),
            active_delta_mask=bundle["active_delta_mask"],
            metadata=bundle["metadata"],
            frame_dt=bundle["frame_dt"],
        )

    def as_step_model(
        self,
        *,
        newton_model: Any | None = None,
        device: str | torch.device | None = None,
        state_codec: NeRDStateCodec | None = None,
        post_step: Callable[[Any], None] | None = None,
        input_from_step: Callable[[Any, Any, Any, float], Any] | None = None,
    ) -> NewtonStepModel:
        """Create the deployable learned Newton solver step.

        Pass ``newton_model`` for the common deployment path. The matching state
        codec and device are inferred from that live model, including the body
        refresh required by joint-space deployment. Advanced callers may pass an
        explicit ``state_codec`` instead.
        """
        if newton_model is not None and state_codec is not None:
            raise ValueError("pass newton_model or state_codec, not both")
        if newton_model is not None:
            state_codec = _deployment_codec(self.codec, newton_model)
            if device is None:
                device = str(newton_model.device)
        return _NeRDStepModel(
            self,
            device=device,
            state_codec=state_codec,
            post_step=post_step,
            input_from_step=input_from_step,
        )

    def rollout(
        self,
        initial_state: torch.Tensor | np.ndarray,
        inputs: torch.Tensor | np.ndarray | None = None,
        *,
        steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Free-run from encoded Newton state without allocating Newton buffers.

        This is the common held-out evaluation path. Specialized evaluators may
        add physical metrics appropriate to joints, bodies, or particles.
        ``inputs`` is required when the model was trained with non-empty
        application inputs.
        """
        torch_device = _runtime_device(device, initial_state, self.active_delta_mask)
        current = torch.as_tensor(
            initial_state, dtype=torch.float32, device=torch_device
        )
        expected = (current.shape[0], *self.codec.state_shape)
        if tuple(current.shape) != expected:
            raise ValueError(
                f"initial_state must have shape {expected}, got {tuple(current.shape)}"
            )
        if inputs is None:
            if steps is None:
                raise ValueError("steps is required for autonomous rollout")
            if _input_width(self.external_input_shape) > 0:
                raise ValueError(
                    "inputs are required because this model was trained with them"
                )
            input_tensor = torch.empty(
                (current.shape[0], steps, *self.external_input_shape),
                dtype=torch.float32,
                device=torch_device,
            )
        else:
            input_tensor = torch.as_tensor(
                inputs, dtype=torch.float32, device=torch_device
            )
            if input_tensor.ndim < 3 or input_tensor.shape[0] != current.shape[0]:
                raise ValueError(
                    "inputs must have shape [trajectories, steps, *external_input_shape]"
                )
            if steps is None:
                steps = int(input_tensor.shape[1])
            expected_inputs = (current.shape[0], steps, *self.external_input_shape)
            if tuple(input_tensor.shape) != expected_inputs:
                raise ValueError(
                    f"inputs must have shape {expected_inputs}, "
                    f"got {tuple(input_tensor.shape)}"
                )
        if steps is None or steps < 0:
            raise ValueError("steps must be non-negative")

        model = _model_for_device(self.model, torch_device).eval()
        normalizers = self.normalizers.to(torch_device)
        active = self.active_delta_mask.to(torch_device)
        history: deque[torch.Tensor] = deque(maxlen=self.config.context_frames)
        states = [current]
        with torch.inference_mode():
            for frame in range(steps):
                token = _append_inputs(
                    self.codec.encode_state(current).unsqueeze(1),
                    input_tensor[:, frame : frame + 1],
                )[:, 0]
                history.append(
                    ((token - normalizers.input_mean) / normalizers.input_std).detach()
                )
                window = torch.stack(tuple(history), dim=1)
                delta = _predict_delta(
                    model, window, self.codec.prediction_shape, normalizers, active
                )
                current = self.codec.delta_to_state(current, delta)
                states.append(current)
        return torch.stack(tuple(states), dim=1)

    def predict_next(
        self,
        state_history: torch.Tensor | np.ndarray,
        input_history: torch.Tensor | np.ndarray | None = None,
        *,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Predict one next state from a teacher-forced or deployed history."""
        torch_device = _runtime_device(device, state_history, self.active_delta_mask)
        states = torch.as_tensor(
            state_history, dtype=torch.float32, device=torch_device
        )
        expected_tail = self.codec.state_shape
        if (
            states.ndim != len(expected_tail) + 2
            or tuple(states.shape[2:]) != expected_tail
            or states.shape[1] == 0
            or states.shape[1] > self.config.context_frames
        ):
            raise ValueError(
                "state_history must have shape [batch, time, *state_shape] with "
                f"1 <= time <= {self.config.context_frames}; got {tuple(states.shape)}"
            )
        if input_history is None:
            if _input_width(self.external_input_shape) > 0:
                raise ValueError(
                    "input_history is required because this model was trained with inputs"
                )
            inputs = states.new_empty(
                (states.shape[0], states.shape[1], *self.external_input_shape)
            )
        else:
            inputs = torch.as_tensor(
                input_history, dtype=torch.float32, device=torch_device
            )
        expected_inputs = (
            states.shape[0],
            states.shape[1],
            *self.external_input_shape,
        )
        if tuple(inputs.shape) != expected_inputs:
            raise ValueError(
                f"input_history must have shape {expected_inputs}, "
                f"got {tuple(inputs.shape)}"
            )

        model_input = _append_inputs(self.codec.encode_state(states), inputs)
        normalizers = self.normalizers.to(torch_device)
        normalized = (model_input - normalizers.input_mean) / normalizers.input_std
        model = _model_for_device(self.model, torch_device).eval()
        with torch.inference_mode():
            delta = _predict_delta(
                model,
                normalized,
                self.codec.prediction_shape,
                normalizers,
                self.active_delta_mask.to(torch_device),
            )
        return self.codec.delta_to_state(states[:, -1], delta)

    def evaluate(
        self,
        dataset: NeRDDataset,
        *,
        metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        device: str | torch.device | None = None,
    ) -> NeRDRolloutEvaluation:
        """Free-run against held-out Newton trajectories.

        The default raw-state RMSE is suitable only when all channels have
        comparable units. Supply ``metric`` for rigid-body, mixed-unit, or
        task-specific state.
        """
        return evaluate_nerd(self, dataset, metric=metric, device=device)


@dataclass
class NeRDRolloutEvaluation:
    """Generic free-running result against held-out Newton trajectories."""

    error_by_frame: np.ndarray
    final_error: float
    mean_error: float
    finite_trajectory_fraction: float
    predictions: torch.Tensor


def evaluate_nerd(
    trained: TrainedNeRDModel,
    trajectories: NeRDDataset,
    *,
    metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    device: str | torch.device | None = None,
) -> NeRDRolloutEvaluation:
    """Free-run a generic NeRD model against held-out Newton trajectories.

    ``metric`` receives predicted and true states shaped
    ``[trajectories, *state_shape]`` and returns one scalar error per
    trajectory. The default is raw-state RMSE; use a physical metric for mixed
    units, quaternion state, or task-specific quantities.
    """
    if (
        trajectories.codec.compatibility_signature()
        != trained.codec.compatibility_signature()
    ):
        raise ValueError(
            "held-out trajectories use a semantically incompatible NeRD state codec"
        )
    predictions = trained.rollout(
        trajectories.states[:, 0],
        trajectories.inputs,
        device=device,
    )
    truth = trajectories.states.to(predictions.device)
    finite = torch.isfinite(predictions).flatten(start_dim=2).all(dim=2)
    finite_trajectory_fraction = float(finite.all(dim=1).float().mean())
    metric = metric or _state_rmse
    errors = []
    for frame in range(1, truth.shape[1]):
        frame_error = metric(predictions[:, frame], truth[:, frame])
        if frame_error.shape != (truth.shape[0],):
            raise ValueError(
                f"metric must return shape ({truth.shape[0]},), "
                f"got {tuple(frame_error.shape)}"
            )
        frame_error = torch.where(
            finite[:, frame], frame_error, torch.full_like(frame_error, float("inf"))
        )
        errors.append(frame_error.mean())
    error_by_frame = torch.stack(tuple(errors))
    return NeRDRolloutEvaluation(
        error_by_frame=error_by_frame.detach().cpu().numpy(),
        final_error=float(error_by_frame[-1]),
        mean_error=float(error_by_frame.mean()),
        finite_trajectory_fraction=finite_trajectory_fraction,
        predictions=predictions.detach(),
    )


class _NeRDStepModel:
    """Run a trained generic NeRD model through Newton's ``NewtonStepModel`` contract."""

    def __init__(
        self,
        trained: TrainedNeRDModel,
        *,
        device: str | torch.device | None = None,
        state_codec: NeRDStateCodec | None = None,
        post_step: Callable[[Any], None] | None = None,
        input_from_step: Callable[[Any, Any, Any, float], Any] | None = None,
    ) -> None:
        self.codec = state_codec or trained.codec
        if (
            self.codec.compatibility_signature()
            != trained.codec.compatibility_signature()
        ):
            raise ValueError(
                "deployment state_codec is semantically incompatible with the trained codec"
            )
        if isinstance(self.codec, NeRDJointStateCodec) and self.codec.model is None:
            raise ValueError(
                "joint-state deployment requires a live state_codec built from the "
                "deployment Newton model"
            )
        self.config = trained.config
        self.external_input_shape = trained.external_input_shape
        self.device = resolve_device(
            device if device is not None else trained.active_delta_mask.device
        )
        self.model = _model_for_device(trained.model, self.device).eval()
        self.normalizers = trained.normalizers.to(self.device)
        self.active_delta_mask = trained.active_delta_mask.to(self.device)
        self.history: deque[torch.Tensor] = deque(maxlen=trained.config.context_frames)
        self.post_step = post_step
        self.input_from_step = input_from_step
        self.frame_dt = trained.frame_dt

    def reset(self) -> None:
        """Clear the causal history."""
        self.history.clear()

    def _step(
        self,
        state_in: Any,
        state_out: Any,
        inputs: Any = None,
    ) -> None:
        """Predict and write one learned frame."""
        current = self.codec.read(state_in)
        if current.device != self.device:
            raise ValueError(
                f"NeRD step device {self.device} does not match Newton state "
                f"device {current.device}"
            )
        frame_inputs = _input_tensor(
            inputs,
            self.codec.batch_size,
            self.external_input_shape,
            self.device,
        )
        model_input = _append_inputs(
            self.codec.encode_state(current).unsqueeze(1), frame_inputs.unsqueeze(1)
        )[:, 0]
        norm = self.normalizers
        self.history.append(((model_input - norm.input_mean) / norm.input_std).detach())
        window = torch.stack(tuple(self.history), dim=1)
        with torch.inference_mode():
            delta = _predict_delta(
                self.model,
                window,
                self.codec.prediction_shape,
                norm,
                self.active_delta_mask,
            )
        next_state = self.codec.delta_to_state(current, delta)
        self.codec.write(state_out, next_state)
        with torch_warp_stream(self.device):
            self.codec.finalize_state(state_out)
            if self.post_step is not None:
                self.post_step(state_out)

    def __call__(
        self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float
    ) -> None:
        """Advance one frame through the Newton ``NewtonStepModel`` interface."""
        if self.frame_dt is not None and not math.isclose(
            dt, self.frame_dt, rel_tol=1.0e-6, abs_tol=1.0e-12
        ):
            raise ValueError(
                f"NeRD model was trained at frame_dt={self.frame_dt:g}, "
                f"but deployment called it with dt={dt:g}"
            )
        if _input_width(self.external_input_shape) == 0:
            inputs = None
        elif self.input_from_step is None:
            raise ValueError(
                "input_from_step is required for a NeRD model trained with inputs"
            )
        else:
            inputs = self.input_from_step(state_in, control, contacts, dt)
        self._step(state_in, state_out, inputs)


def train_nerd(
    trajectories: NeRDDataset,
    config: NeRDTrainingConfig | None = None,
    *,
    dynamics_model: str
    | torch.nn.Module
    | Callable[[NeRDModelSpec], torch.nn.Module]
    | None = None,
    model_kwargs: dict[str, Any] | None = None,
    loss_weights: torch.Tensor | np.ndarray | None = None,
    device: str | torch.device | None = None,
    seed: int = 0,
    log: Callable[[str], None] | None = print,
) -> TrainedNeRDModel:
    """Train one deployment-aligned NeRD model from any supported state codec.

    ``dynamics_model`` may be ``None``/``"auto"``, a supported PhysicsNeMo
    :class:`~physicsnemo.core.ModelRegistry` name, a ready module, or a callable
    receiving :class:`NeRDModelSpec`. The supported registry names are
    ``"NeRDTransformer"``, ``"NeRDEntityTransformer"``, and
    ``"FullyConnected"``; use a builder for any other architecture. When
    ``device`` is omitted, training follows the trajectory data or active
    distributed rank.
    """
    config = config or NeRDTrainingConfig()
    torch_device = resolve_device(
        device if device is not None else trajectories.states.device
    )
    rank, world_size = _rank_world_size()
    if config.batch_size < world_size:
        raise ValueError(
            f"global batch_size ({config.batch_size}) must be at least the "
            f"distributed world size ({world_size})"
        )
    base_batch, remainder = divmod(config.batch_size, world_size)
    local_batch = base_batch + int(rank < remainder)
    max_local_batch = base_batch + int(remainder > 0)
    torch.manual_seed(seed)

    states = trajectories.states.to(torch_device, dtype=torch.float32)
    inputs = trajectories.inputs.to(torch_device, dtype=torch.float32)
    if states.shape[0] == 0:
        raise ValueError("each distributed rank must receive at least one trajectory")
    trajectory_count = torch.tensor(
        states.shape[0], dtype=torch.int64, device=torch_device
    )
    if world_size > 1:
        _all_reduce(trajectory_count)
    transition_count = states.shape[1] - 1
    if transition_count < config.context_frames:
        raise ValueError(
            f"need at least context_frames ({config.context_frames}) transitions, "
            f"got {transition_count}"
        )

    current, next_state = states[:, :-1], states[:, 1:]
    encoded = trajectories.codec.encode_state(current)
    model_inputs = _append_inputs(encoded, inputs)
    targets = trajectories.codec.state_to_delta(current, next_state)
    input_mean, input_std = _global_mean_std(model_inputs, config.normalization_floor)
    target_mean, target_std = _global_mean_std(targets, config.normalization_floor)
    normalizers = NeRDNormalizers(input_mean, input_std, target_mean, target_std)
    inputs_norm = (model_inputs - input_mean) / input_std
    targets_norm = (targets - target_mean) / target_std

    active = _global_abs_max(targets) > config.active_delta_threshold
    if loss_weights is None:
        weights = torch.ones_like(active, dtype=torch.float32)
    else:
        weights = torch.as_tensor(
            loss_weights, device=torch_device, dtype=torch.float32
        )
        if weights.shape != targets.shape[2:]:
            raise ValueError(
                f"loss_weights must have shape {tuple(targets.shape[2:])}, "
                f"got {tuple(weights.shape)}"
            )
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0.0).any()):
            raise ValueError("loss_weights must be finite and non-negative")
    weights = weights * active
    if not bool((weights > 0.0).any()):
        raise ValueError(
            "no active NeRD target channels remain after applying loss_weights"
        )
    weighted_count = weights.sum().clamp_min(1.0)

    spec = NeRDModelSpec(
        input_dim=int(model_inputs.shape[-1]),
        prediction_dim=int(targets.shape[-1]),
        context_frames=config.context_frames,
        input_shape=tuple(model_inputs.shape[2:]),
        prediction_shape=tuple(targets.shape[2:]),
    )
    model = _resolve_nerd_model(
        dynamics_model, spec, device=torch_device, model_kwargs=model_kwargs
    )
    model.eval()
    with torch.inference_mode():
        for length in sorted({1, config.context_frames}):
            _model_prediction(
                model, inputs_norm[:1, :length], trajectories.codec.prediction_shape
            )
    train_model = _distribute_model(model)
    optimizer = torch.optim.AdamW(
        train_model.parameters(),
        lr=config.lr_start,
        weight_decay=config.weight_decay,
    )

    h = config.context_frames
    start_count = transition_count - h + 1
    generator = torch.Generator(device=torch_device).manual_seed(seed + rank)
    offsets = torch.arange(h, device=torch_device)
    global_weighted_count = config.batch_size * h * weighted_count
    curve: list[float] = []
    if rank == 0 and world_size > 1 and log is not None:
        log(
            f"NeRD DDP: {world_size} ranks, global batch {config.batch_size}, "
            f"local batches {base_batch}-{max_local_batch}"
        )

    for epoch in range(config.epochs):
        train_model.train()
        ratio = epoch / max(config.epochs - 1, 1)
        lr = config.lr_start * (1.0 - ratio) + config.lr_end * ratio
        for group in optimizer.param_groups:
            group["lr"] = lr
        epoch_square_error = torch.zeros((), device=torch_device)
        for _ in range(config.steps_per_epoch):
            trajectories_idx = torch.randint(
                states.shape[0],
                (local_batch,),
                generator=generator,
                device=torch_device,
            )
            starts = torch.randint(
                start_count,
                (local_batch,),
                generator=generator,
                device=torch_device,
            )
            frames = starts[:, None] + offsets[None, :]
            batch_idx = trajectories_idx[:, None].expand(-1, h)
            input_window = inputs_norm[batch_idx, frames]
            target_window = targets_norm[batch_idx, frames]
            prediction = train_model(input_window)
            square_error = ((prediction - target_window).square() * weights).sum()
            loss = square_error * world_size / global_weighted_count
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), config.grad_clip)
            optimizer.step()
            epoch_square_error += square_error.detach()
        if world_size > 1:
            _all_reduce(epoch_square_error)
        mean_loss = float(
            epoch_square_error / (config.steps_per_epoch * global_weighted_count)
        )
        curve.append(mean_loss)
        if rank == 0 and log is not None:
            log(
                f"nerd epoch {epoch + 1}/{config.epochs}: train_delta_mse={mean_loss:.6f}"
            )

    model.eval()
    metadata = {
        **trajectories.metadata,
        "trajectory_count": int(trajectory_count),
        "train_curve": curve,
        "final_train_delta_mse": curve[-1] if curve else float("nan"),
        "distributed_world_size": world_size,
        "global_batch_size": config.batch_size,
        "local_batch_size": local_batch,
        "min_local_batch_size": base_batch,
        "max_local_batch_size": max_local_batch,
        "optimizer_updates": config.epochs * config.steps_per_epoch,
        "external_input_shape": trajectories.external_input_shape,
        "state_codec": trajectories.codec.name,
        "model_class": _model_class_name(model),
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "active_delta_channels": int(active.sum()),
        "total_delta_channels": int(active.numel()),
    }
    return TrainedNeRDModel(
        model=model,
        normalizers=normalizers.to(torch_device),
        codec=trajectories.codec,
        config=config,
        external_input_shape=trajectories.external_input_shape,
        active_delta_mask=active.to(torch_device),
        metadata=metadata,
        frame_dt=trajectories.frame_dt,
    )


def fit_nerd(
    problem: NeRDProblem,
    *,
    num_trajectories: int,
    num_frames: int,
    config: NeRDTrainingConfig | None = None,
    dynamics_model: str
    | torch.nn.Module
    | Callable[[NeRDModelSpec], torch.nn.Module]
    | None = None,
    model_kwargs: dict[str, Any] | None = None,
    loss_weights: torch.Tensor | np.ndarray | None = None,
    device: str | torch.device | None = None,
    seed: int = 0,
    max_abs_state: float | None = None,
    trajectory_filter: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    | None = None,
    log: Callable[[str], None] | None = print,
) -> TrainedNeRDModel:
    """Collect teacher trajectories and train a deployable NeRD model.

    This is the recommended entry point for a new Newton problem. Use
    :func:`train_nerd` only when teacher trajectories already exist.
    """
    trajectories = collect_nerd_trajectories(
        problem,
        num_trajectories=num_trajectories,
        num_frames=num_frames,
        device=device,
        seed=seed,
        max_abs_state=max_abs_state,
        trajectory_filter=trajectory_filter,
        log=log,
    )
    return train_nerd(
        trajectories,
        config,
        dynamics_model=dynamics_model,
        model_kwargs=model_kwargs,
        loss_weights=loss_weights,
        device=device,
        seed=seed,
        log=log,
    )


def _resolve_nerd_model(
    dynamics_model: str
    | torch.nn.Module
    | Callable[[NeRDModelSpec], torch.nn.Module]
    | None,
    spec: NeRDModelSpec,
    *,
    device: str | torch.device,
    model_kwargs: dict[str, Any] | None = None,
) -> torch.nn.Module:
    """Resolve a supported registry model, ready module, builder, or default."""
    kwargs = dict(model_kwargs or {})
    if dynamics_model is None or dynamics_model == "auto":
        dynamics_model = (
            "NeRDTransformer" if len(spec.input_shape) <= 1 else "NeRDEntityTransformer"
        )
    if isinstance(dynamics_model, str):
        model_class = ModelRegistry().factory(dynamics_model)
        inferred = _registered_model_dimensions(dynamics_model, spec)
        inferred.update(kwargs)
        model = model_class(**inferred)
    elif isinstance(dynamics_model, torch.nn.Module):
        if kwargs:
            raise ValueError("model_kwargs cannot be used with a ready dynamics model")
        model = dynamics_model
    elif callable(dynamics_model):
        if kwargs:
            raise ValueError(
                "model_kwargs cannot be used with a dynamics model builder"
            )
        model = dynamics_model(spec)
    else:
        raise TypeError(
            "dynamics_model must be a ModelRegistry name, torch.nn.Module, "
            f"NeRDModelSpec builder, or None; got {type(dynamics_model).__name__}"
        )
    if not isinstance(model, torch.nn.Module):
        raise TypeError(
            "a dynamics model builder must return a torch.nn.Module, "
            f"got {type(model).__name__}"
        )
    return model.to(device)


def _registered_model_dimensions(
    model_name: str, spec: NeRDModelSpec
) -> dict[str, Any]:
    """Return explicit NeRD adapters for supported PhysicsNeMo registry models."""
    if model_name == "NeRDTransformer":
        return {
            "input_dim": spec.input_dim,
            "prediction_dim": spec.prediction_dim,
            "context_frames": spec.context_frames,
        }
    if model_name == "FullyConnected":
        return {
            "in_features": spec.input_dim,
            "out_features": spec.prediction_dim,
        }
    if model_name == "NeRDEntityTransformer":
        if spec.entity_count is None:
            raise ValueError(
                "NeRDEntityTransformer requires entity-token input, but the "
                f"NeRD state shape is {spec.input_shape}"
            )
        return {
            "feature_dim": spec.input_dim,
            "prediction_dim": spec.prediction_dim,
            "num_entities": spec.entity_count,
            "context_frames": spec.context_frames,
        }
    raise ValueError(
        f"no automatic NeRD adapter is defined for registry model {model_name!r}; "
        "pass a ready module or a builder receiving NeRDModelSpec"
    )


def _uniform_world_indices(model: Any, entity: str) -> torch.Tensor:
    world_count = int(getattr(model, "world_count", 0) or 1)
    count = int(getattr(model, f"{entity}_count", 0))
    world_field = getattr(model, f"{entity}_world", None)
    if world_field is None:
        if world_count != 1 or count == 0:
            raise ValueError(
                f"cannot infer per-world {entity} indices from this Newton model"
            )
        return torch.arange(count, dtype=torch.long).reshape(1, count)
    world_ids = field_to_torch(world_field).long()
    if world_count == 1 and not bool((world_ids == 0).any()) and count > 0:
        # Newton commonly leaves every entity at world -1 for an unreplicated
        # single-world scene. In that case all entities belong to the one learned
        # topology; for replicated scenes, -1 remains reserved for shared/global
        # entities and is intentionally excluded below.
        return torch.arange(count, dtype=torch.long).reshape(1, count)
    groups = [
        torch.nonzero(world_ids == world, as_tuple=False).flatten()
        for world in range(world_count)
    ]
    counts = {int(group.numel()) for group in groups}
    if len(counts) != 1 or not counts or next(iter(counts)) == 0:
        raise ValueError(
            f"NeRD requires equal non-zero {entity} counts per world; "
            f"got {[int(group.numel()) for group in groups]}"
        )
    return torch.stack(tuple(groups))


def _has_per_world_entities(model: Any, entity: str) -> bool:
    """Whether ``entity`` has state owned by at least one learned world."""
    count = int(getattr(model, f"{entity}_count", 0))
    if count <= 0:
        return False
    world_count = int(getattr(model, "world_count", 0) or 1)
    world_field = getattr(model, f"{entity}_world", None)
    if world_count == 1 or world_field is None:
        return True
    world_ids = field_to_torch(world_field).long()
    return bool(((world_ids >= 0) & (world_ids < world_count)).any())


def _validate_state_value(
    value: torch.Tensor, batch_size: int, state_shape: tuple[int, ...]
) -> torch.Tensor:
    expected = (batch_size, *state_shape)
    if tuple(value.shape) != expected:
        raise ValueError(
            f"state value must have shape {expected}, got {tuple(value.shape)}"
        )
    return value


def _append_inputs(state: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    if inputs.shape[:2] != state.shape[:2] or inputs.ndim < 3:
        raise ValueError(
            "inputs must have shape [batch, time, *external_input_shape] matching state"
        )
    entity_dims = state.ndim - 3
    input_entity_shape = tuple(inputs.shape[2:-1])
    state_entity_shape = tuple(state.shape[2:-1])
    if not input_entity_shape:
        expanded = inputs.reshape(
            *inputs.shape[:2], *([1] * entity_dims), inputs.shape[-1]
        ).expand(*state.shape[:-1], inputs.shape[-1])
    elif input_entity_shape == state_entity_shape:
        expanded = inputs
    else:
        raise ValueError(
            "inputs must be global per world or align with the encoded state "
            f"entities; got {input_entity_shape} for state entities "
            f"{state_entity_shape}"
        )
    return torch.cat((state, expanded), dim=-1)


def _input_tensor(
    frame_inputs: Any,
    batch_size: int,
    external_input_shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    if frame_inputs is None:
        if _input_width(external_input_shape) > 0:
            raise ValueError(
                "inputs are required because this model was trained with them"
            )
        value = torch.empty(
            (batch_size, *external_input_shape), dtype=torch.float32, device=device
        )
    else:
        value = torch.as_tensor(frame_inputs, dtype=torch.float32, device=device)
    expected = (batch_size, *external_input_shape)
    if tuple(value.shape) != expected:
        raise ValueError(f"expected inputs shape {expected}, got {tuple(value.shape)}")
    return value


def _input_width(external_input_shape: tuple[int, ...]) -> int:
    if not external_input_shape:
        raise ValueError("external_input_shape must include a final feature dimension")
    return external_input_shape[-1]


def _runtime_device(
    device: str | torch.device | None,
    value: torch.Tensor | np.ndarray,
    fallback: torch.Tensor,
) -> torch.device:
    """Resolve runtime placement from an explicit choice, input, or model state."""
    if device is not None:
        return resolve_device(device)
    if isinstance(value, torch.Tensor):
        return resolve_device(value.device)
    return resolve_device(fallback.device)


def _model_prediction(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    prediction_shape: tuple[int, ...],
) -> torch.Tensor:
    prediction = model(inputs)
    expected = (*inputs.shape[:2], *prediction_shape)
    if not isinstance(prediction, torch.Tensor):
        raise TypeError(
            f"dynamics model must return a torch.Tensor shaped {expected}, "
            f"got {type(prediction).__name__}"
        )
    if tuple(prediction.shape) != expected:
        raise ValueError(
            "dynamics model must preserve batch/time and the inferred state "
            f"structure, returning {expected}; got {tuple(prediction.shape)}"
        )
    return prediction


def _predict_delta(
    model: torch.nn.Module,
    normalized_inputs: torch.Tensor,
    prediction_shape: tuple[int, ...],
    normalizers: NeRDNormalizers,
    active_delta_mask: torch.Tensor,
) -> torch.Tensor:
    prediction = _model_prediction(model, normalized_inputs, prediction_shape)[:, -1]
    return (
        prediction * normalizers.target_std + normalizers.target_mean
    ) * active_delta_mask


def _global_mean_std(
    data: torch.Tensor, floor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = data.flatten(end_dim=1)
    value_sum = flat.sum(dim=0, dtype=torch.float64)
    square_sum = flat.square().sum(dim=0, dtype=torch.float64)
    count = torch.tensor(float(flat.shape[0]), dtype=torch.float64, device=data.device)
    _, world_size = _rank_world_size()
    if world_size > 1:
        _all_reduce(value_sum, square_sum, count)
    mean = value_sum / count
    variance = (square_sum / count - mean.square()).clamp_min(0.0)
    return mean.to(data.dtype), torch.sqrt(variance).clamp_min(floor).to(data.dtype)


def _global_abs_max(data: torch.Tensor) -> torch.Tensor:
    value = data.abs().flatten(end_dim=1).amax(dim=0)
    _, world_size = _rank_world_size()
    if world_size > 1:
        _all_reduce(value, op=torch.distributed.ReduceOp.MAX)
    return value


def _model_class_name(model: torch.nn.Module) -> str:
    cls = model.__class__
    return f"{cls.__module__}.{cls.__qualname__}"


class _CompiledNeRDModel(torch.nn.Module):
    """Mark CUDA-graph inference steps around one compiled NeRD model."""

    def __init__(self, model: torch.nn.Module, *, mode: str) -> None:
        super().__init__()
        self.model = model
        self.compiled = torch.compile(model, mode=mode, fullgraph=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        return self.compiled(inputs)


def _checkpoint_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the serializable model behind an inference-only wrapper."""
    while isinstance(model, _CompiledNeRDModel):
        model = model.model
    return model


def _model_for_device(
    model: torch.nn.Module, device: str | torch.device
) -> torch.nn.Module:
    """Return an inference model on ``device`` without moving shared runtimes."""
    torch_device = torch.device(device)
    tensors = tuple(model.parameters()) + tuple(model.buffers())
    if all(tensor.device == torch_device for tensor in tensors):
        return model
    return deepcopy(model).to(torch_device)


def _model_descriptor(model: torch.nn.Module) -> dict[str, Any] | None:
    args = getattr(model, "_args", None)
    name = _checkpoint_model_name(model)
    if (
        name is None
        or not isinstance(args, dict)
        or not isinstance(args.get("__args__"), dict)
    ):
        return None
    return {"name": name, "args": args["__args__"]}


def _model_from_descriptor(descriptor: dict[str, Any] | None) -> torch.nn.Module | None:
    if descriptor is None:
        return None
    if not isinstance(descriptor, dict):
        raise ValueError("saved NeRD model descriptor must be a dictionary")
    name, args = descriptor.get("name"), descriptor.get("args")
    if name not in {"FullyConnected", "NeRDEntityTransformer", "NeRDTransformer"}:
        raise ValueError(
            "checkpoint model cannot be reconstructed safely; pass model=... to load it"
        )
    if not isinstance(args, dict):
        raise ValueError(
            "saved NeRD model descriptor has invalid constructor arguments"
        )
    if name == "FullyConnected":
        from physicsnemo.models.mlp import FullyConnected

        model_class = FullyConnected
    else:
        from physicsnemo.experimental.models.nerd import (
            NeRDEntityTransformer,
            NeRDTransformer,
        )

        model_class = (
            NeRDTransformer if name == "NeRDTransformer" else NeRDEntityTransformer
        )
    return model_class(**args)


def _checkpoint_model_name(model: torch.nn.Module) -> str | None:
    from physicsnemo.experimental.models.nerd import (
        NeRDEntityTransformer,
        NeRDTransformer,
    )
    from physicsnemo.models.mlp import FullyConnected

    supported = {
        NeRDTransformer: "NeRDTransformer",
        NeRDEntityTransformer: "NeRDEntityTransformer",
        FullyConnected: "FullyConnected",
    }
    return supported.get(type(model))


def _deployment_codec(codec: NeRDStateCodec, model: Any) -> NeRDStateCodec:
    """Rebuild a built-in codec against a live deployment model."""

    if type(codec) is NeRDJointStateCodec:
        return NeRDJointStateCodec(model, robot_centric=codec.robot_centric)
    if type(codec) is NeRDBodyStateCodec:
        return NeRDBodyStateCodec(model)
    if type(codec) is NeRDParticleStateCodec:
        return NeRDParticleStateCodec(model)
    if type(codec) is NeRDCompositeStateCodec:
        return NeRDCompositeStateCodec(
            *(_deployment_codec(component, model) for component in codec.components)
        )
    raise ValueError(
        "a custom NeRD codec cannot be inferred from newton_model; "
        "pass state_codec explicitly"
    )


def _codec_descriptor(codec: NeRDStateCodec) -> dict[str, Any] | None:
    if type(codec) is NeRDJointStateCodec:
        layout = codec.layout
        return {
            "type": "joint",
            "robot_centric": codec.robot_centric,
            "layout": {
                "world_count": layout.world_count,
                "dof_q": layout.dof_q,
                "dof_qd": layout.dof_qd,
                "continuous_q_mask": layout.continuous_q_mask.cpu(),
                "base_translation_mask": layout.base_translation_mask.cpu(),
                "root_is_free": layout.root_is_free,
                "up_axis_index": layout.up_axis_index,
                "q_indices": (
                    layout.q_indices.cpu() if layout.q_indices is not None else None
                ),
                "qd_indices": (
                    layout.qd_indices.cpu() if layout.qd_indices is not None else None
                ),
            },
        }
    if type(codec) is NeRDBodyStateCodec:
        return {"type": "body", "indices": codec.indices.cpu()}
    if type(codec) is NeRDParticleStateCodec:
        return {"type": "particle", "indices": codec.indices.cpu()}
    if type(codec) is NeRDCompositeStateCodec:
        components = [_codec_descriptor(component) for component in codec.components]
        return (
            {"type": "composite", "components": components}
            if all(component is not None for component in components)
            else None
        )
    return None


def _codec_from_descriptor(
    descriptor: dict[str, Any] | None,
) -> NeRDStateCodec | None:
    if descriptor is None:
        return None
    codec_type = descriptor["type"]
    if codec_type == "joint":
        return NeRDJointStateCodec(
            layout=JointLayout(**descriptor["layout"]),
            robot_centric=descriptor["robot_centric"],
        )
    if codec_type == "body":
        return NeRDBodyStateCodec(None, indices=descriptor["indices"])
    if codec_type == "particle":
        return NeRDParticleStateCodec(None, indices=descriptor["indices"])
    if codec_type == "composite":
        components = [
            _codec_from_descriptor(component) for component in descriptor["components"]
        ]
        if any(component is None for component in components):
            return None
        return NeRDCompositeStateCodec(*components)
    raise ValueError(f"unknown saved NeRD codec type {codec_type!r}")


def _state_rmse(prediction: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Raw-state RMSE per trajectory."""
    return torch.sqrt((prediction - truth).square().flatten(start_dim=1).mean(dim=1))
