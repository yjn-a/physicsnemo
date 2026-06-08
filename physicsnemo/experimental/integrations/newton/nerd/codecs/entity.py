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

"""Maximal-coordinate (body and particle) NeRD codecs.

This module covers the per-world entity indexing shared by maximal-coordinate
codecs, the canonical rigid-body packing and relative-dynamics deltas (position,
rotation vector, and velocity), and the concrete :class:`NeRDBodyStateCodec` and
:class:`NeRDParticleStateCodec`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from physicsnemo.experimental.integrations.newton.data import (
    field_to_torch,
)
from physicsnemo.experimental.integrations.newton.nerd.codecs.base import (
    NeRDStateCodec,
    _entity_semantic_ids,
    _uniform_world_indices,
    _validate_state_value,
)
from physicsnemo.experimental.integrations.newton.nerd.rotation import (
    _canonicalize_quat,
    _quat_inverse,
    _quat_mul,
    _quat_to_rotvec,
    _rotvec_to_quat,
)

_BODY_STATE_DIM = 13
_BODY_DELTA_DIM = 12
# Raw Newton body field widths: body_q is [position(3), quaternion(4)] and
# body_qd is [angular(3), linear(3)].
_BODY_Q_DIM = 7
_BODY_QD_DIM = 6
# Particle state/delta widths: position(3) + velocity(3).
_PARTICLE_STATE_DIM = 6
_PARTICLE_DELTA_DIM = 6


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
    if body_q.ndim != 2 or body_q.shape[-1] != _BODY_Q_DIM:
        raise ValueError(f"state.body_q must have shape [bodies, {_BODY_Q_DIM}]")
    if body_qd.shape != (body_q.shape[0], _BODY_QD_DIM):
        raise ValueError(f"state.body_qd must have shape [bodies, {_BODY_QD_DIM}]")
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
        semantic_ids: tuple[Any, ...] | None = None,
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
        self.semantic_ids = (
            _entity_semantic_ids(model, entity, self.indices)
            if semantic_ids is None
            else tuple(semantic_ids)
        )

    def _indices_on(self, device: torch.device) -> torch.Tensor:
        return self.indices.to(device=device)

    def compatibility_signature(self) -> tuple[Any, ...]:
        return (
            type(self).__module__,
            type(self).__qualname__,
            self.state_shape,
            self.prediction_shape,
            self.semantic_ids,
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
        semantic_ids: tuple[Any, ...] | None = None,
    ) -> None:
        super().__init__(
            model,
            entity="body",
            state_width=_BODY_STATE_DIM,
            prediction_width=_BODY_DELTA_DIM,
            indices=indices,
            semantic_ids=semantic_ids,
        )

    def read(self, state: Any) -> torch.Tensor:
        """Read canonical body poses and spatial velocities by world."""
        q = field_to_torch(state.body_q, dtype=torch.float32)
        qd = field_to_torch(state.body_qd, dtype=torch.float32)
        index = self._indices_on(q.device).reshape(-1)
        value = torch.cat((q.index_select(0, index), qd.index_select(0, index)), dim=-1)
        return _canonicalize_body_state(
            value.reshape(self.batch_size, *self.state_shape)
        )

    def write(self, state: Any, value: torch.Tensor) -> None:
        """Write canonical body poses and spatial velocities into Newton state."""
        value = _canonicalize_body_state(
            _validate_state_value(value, self.batch_size, self.state_shape)
        ).reshape(-1, self.state_shape[-1])
        q = field_to_torch(state.body_q)
        qd = field_to_torch(state.body_qd)
        index = self._indices_on(q.device).reshape(-1)
        with torch.no_grad():
            q.index_copy_(0, index, value[:, :_BODY_Q_DIM])
            qd.index_copy_(0, index, value[:, _BODY_Q_DIM:])

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        """Canonicalize quaternion signs for model input."""
        return _canonicalize_body_state(state)

    def state_to_delta(
        self, current: torch.Tensor, next_state: torch.Tensor
    ) -> torch.Tensor:
        """Encode body translation, rotation-vector, and velocity deltas."""
        return _body_state_to_delta(current, next_state)

    def delta_to_state(
        self, current: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        """Integrate body deltas and normalize resulting orientations."""
        return _delta_to_body_state(current, delta)


class NeRDParticleStateCodec(_NeRDEntityStateCodec):
    """Particle/continuum codec using per-particle position and velocity."""

    def __init__(
        self,
        model: Any,
        *,
        indices: torch.Tensor | np.ndarray | None = None,
        semantic_ids: tuple[Any, ...] | None = None,
    ) -> None:
        super().__init__(
            model,
            entity="particle",
            state_width=_PARTICLE_STATE_DIM,
            prediction_width=_PARTICLE_DELTA_DIM,
            indices=indices,
            semantic_ids=semantic_ids,
        )

    def read(self, state: Any) -> torch.Tensor:
        """Read particle positions and velocities by world."""
        q = field_to_torch(state.particle_q, dtype=torch.float32)
        qd = field_to_torch(state.particle_qd, dtype=torch.float32)
        index = self._indices_on(q.device).reshape(-1)
        value = torch.cat((q.index_select(0, index), qd.index_select(0, index)), dim=-1)
        return value.reshape(self.batch_size, *self.state_shape).clone()

    def write(self, state: Any, value: torch.Tensor) -> None:
        """Write particle positions and velocities into Newton state."""
        value = _validate_state_value(value, self.batch_size, self.state_shape).reshape(
            -1, self.state_shape[-1]
        )
        q = field_to_torch(state.particle_q)
        qd = field_to_torch(state.particle_qd)
        index = self._indices_on(q.device).reshape(-1)
        with torch.no_grad():
            q.index_copy_(0, index, value[:, :3])
            qd.index_copy_(0, index, value[:, 3:])
