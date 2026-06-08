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

"""Adapters between application inputs and live Newton controls."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from physicsnemo.experimental.integrations.newton.data import (
    _assign_value,
    field_to_torch,
)


@dataclass(frozen=True)
class NeRDControlInput:
    """Use one Newton control field as the input to a NeRD model.

    The adapter provides both callbacks needed by the standard workflow:
    :meth:`apply` writes sampled training inputs into ``env.control``, and
    :meth:`from_step` reads the same field during learned deployment. Newton
    commonly stores all replicated worlds in one flat array, so
    ``per_world_shape`` declares how that array is grouped for the model.

    Dotted field names are supported for namespaced controls, for example
    ``"mujoco.ctrl"``.
    """

    field: str
    per_world_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.field or any(not part for part in self.field.split(".")):
            raise ValueError("field must be a non-empty dotted attribute name")
        shape = tuple(int(size) for size in self.per_world_shape)
        if not shape or any(size <= 0 for size in shape):
            raise ValueError("per_world_shape must contain positive dimensions")
        object.__setattr__(self, "per_world_shape", shape)

    def read(self, control: Any) -> torch.Tensor:
        """Return a zero-copy per-world Torch view of the configured field."""
        target = self._field(control)
        tensor = field_to_torch(target)
        width = math.prod(self.per_world_shape)
        if tensor.numel() % width:
            raise ValueError(
                f"control field {self.field!r} has {tensor.numel()} values, which "
                f"cannot be grouped as per_world_shape={self.per_world_shape}"
            )
        return tensor.reshape(-1, *self.per_world_shape)

    def write(self, control: Any, inputs: Any) -> None:
        """Write per-world input features into the configured control field."""
        target = self._field(control)
        target_tensor = field_to_torch(target)
        values = field_to_torch(
            inputs,
            dtype=target_tensor.dtype,
            device=target_tensor.device,
        )
        width = math.prod(self.per_world_shape)
        if target_tensor.numel() % width:
            raise ValueError(
                f"control field {self.field!r} has {target_tensor.numel()} values, "
                f"which cannot be grouped as per_world_shape={self.per_world_shape}"
            )
        expected = (target_tensor.numel() // width, *self.per_world_shape)
        if tuple(values.shape) != expected:
            raise ValueError(
                f"inputs for control field {self.field!r} must have shape "
                f"{expected}, got {tuple(values.shape)}"
            )
        _assign_value(target, values.reshape(target_tensor.shape))

    def apply(
        self,
        env: Any,
        inputs: torch.Tensor,
        frame: int,
        substep: int,
    ) -> None:
        """``NeRDProblem.from_env(..., apply_inputs=...)`` callback."""
        del frame, substep
        if env.control is None:
            raise ValueError("NewtonEnv has no allocated control; call reset() first")
        self.write(env.control, inputs)

    def from_step(
        self,
        state: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> torch.Tensor:
        """``TrainedNeRDModel.as_step_model(..., input_from_step=...)`` callback."""
        del state, contacts, dt
        return self.read(control)

    def _field(self, control: Any) -> Any:
        if control is None:
            raise ValueError(
                f"cannot read NeRD input field {self.field!r}: control is None"
            )
        value = control
        for part in self.field.split("."):
            if not hasattr(value, part):
                raise AttributeError(
                    f"control has no field {self.field!r}; missing component {part!r}"
                )
            value = getattr(value, part)
        if value is None:
            raise ValueError(f"control field {self.field!r} is not allocated")
        return value
