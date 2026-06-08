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

"""Model dimension spec and training configuration for NeRD workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass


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
    """Architecture-neutral NeRD optimization settings.

    Attributes:
        context_frames: Number of past frames fed to the model (causal history
            length).
        epochs: Number of training epochs.
        steps_per_epoch: Optimizer updates per epoch.
        batch_size: Global batch size (windows per step), split across
            distributed ranks.
        lr_start: Learning rate at the first epoch; ``lr_start``/``lr_end`` are
            the endpoints of a per-epoch linear learning-rate decay.
        lr_end: Learning rate at the final epoch.
        weight_decay: AdamW weight decay.
        grad_clip: Maximum global gradient norm passed to ``clip_grad_norm_``.
        normalization_floor: Minimum per-channel standard deviation used to clamp
            the normalization std, preventing divide-by-zero on (near-)constant
            channels.
        active_delta_threshold: Target channels whose global abs-max delta is at
            or below this value are treated as inactive: they are excluded from
            the loss and zeroed in the predicted delta output. Setting it too
            large silently drops channels from both training and output.
    """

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
