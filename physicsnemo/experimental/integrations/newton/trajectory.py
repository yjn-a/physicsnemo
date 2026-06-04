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

"""Turn Newton rollouts into a PhysicsNeMo dataset for training.

A rollout from :meth:`NewtonEnv.rollout` is a ``(time, *feature)`` observation
trajectory. To train a next-step model on it you need sliding windows, optional
normalization, and a ``DataLoader`` -- all of which PhysicsNeMo already provides.
This module provides the adapter: :class:`TrajectoryWindowReader` is a
:class:`physicsnemo.datapipes.Reader` of ``input -> next`` windows, and
:func:`trajectory_dataset` wraps it in a :class:`physicsnemo.datapipes.Dataset`
with a :class:`~physicsnemo.datapipes.transforms.normalize.Normalize` transform.

.. code-block:: python

    from physicsnemo.datapipes import DataLoader
    roll = env.rollout(steps=64)
    data = trajectory_dataset(roll.observations, window=8, horizon=1)
    for batch in DataLoader(data, batch_size=32):
        x, y = batch["input"], batch["target"]

Scope is the single autoregressive stream (the target is the frames right after
the input window), which covers the common next-state surrogate. A two-stream
setup (separate command/target) is out of scope and stays bespoke.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from physicsnemo.datapipes import Dataset, Reader
from physicsnemo.datapipes.transforms.normalize import Normalize
from physicsnemo.experimental.integrations.newton.data import field_to_torch


class TrajectoryWindowReader(Reader):
    """A :class:`physicsnemo.datapipes.Reader` of sliding windows over trajectories.

    Each sample is ``{"input": (window, *feature), "target": (horizon, *feature)}``
    where ``target`` is the ``horizon`` frames immediately after ``input``. Windows
    never straddle two trajectories, so a list of separate rollouts is windowed
    independently.

    Args:
        trajectories: One ``(time, *feature)`` tensor, or a sequence of them
            (e.g. several rollouts, or one per parallel world).
        window: Number of input frames per sample.
        horizon: Number of target frames immediately following the window.
        stride: Step between successive window starts.
    """

    def __init__(
        self,
        trajectories: torch.Tensor | Sequence[torch.Tensor],
        *,
        window: int,
        horizon: int = 1,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.window, self.horizon, self.stride = int(window), int(horizon), int(stride)
        if self.window <= 0 or self.horizon <= 0 or self.stride <= 0:
            raise ValueError("window, horizon, and stride must be positive")
        items = (
            [trajectories]
            if isinstance(trajectories, torch.Tensor)
            else list(trajectories)
        )
        self._traj = [
            field_to_torch(t, dtype=torch.float32, clone=True).cpu() for t in items
        ]
        if not self._traj:
            raise ValueError("trajectories must contain at least one trajectory")
        if any(traj.ndim < 2 for traj in self._traj):
            raise ValueError("each trajectory must have shape (time, *feature)")
        feature_shape = self._traj[0].shape[1:]
        if any(traj.shape[1:] != feature_shape for traj in self._traj[1:]):
            raise ValueError("all trajectories must have the same feature shape")
        span = self.window + self.horizon
        self._index = [
            (ti, start)
            for ti, traj in enumerate(self._traj)
            for start in range(0, traj.shape[0] - span + 1, self.stride)
        ]
        if not self._index:
            raise ValueError(
                f"no windows: need at least window + horizon = {span} frames per trajectory"
            )

    def __len__(self) -> int:
        return len(self._index)

    def _load_sample(self, index: int) -> dict[str, torch.Tensor]:
        ti, start = self._index[index]
        traj = self._traj[ti]
        return {
            "input": traj[start : start + self.window],
            "target": traj[start + self.window : start + self.window + self.horizon],
        }


def _fit_mean_std(
    trajectories: Sequence[torch.Tensor], eps: float = 1.0e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-feature mean/std over all frames, in one streamed pass (no window blow-up)."""
    feature = trajectories[0].shape[-1]
    count, total, total_sq = (
        0,
        torch.zeros(feature, dtype=torch.float64),
        torch.zeros(feature, dtype=torch.float64),
    )
    for traj in trajectories:
        flat = traj.reshape(-1, feature).double()
        count += flat.shape[0]
        total += flat.sum(0)
        total_sq += (flat * flat).sum(0)
    mean = total / max(count, 1)
    var = (total_sq / max(count, 1) - mean * mean).clamp_min(0.0)
    return mean.float(), var.sqrt().clamp_min(eps).float()


def trajectory_dataset(
    trajectories: torch.Tensor | Sequence[torch.Tensor],
    *,
    window: int,
    horizon: int = 1,
    stride: int = 1,
    normalize: bool = True,
    device: str | torch.device | None = None,
) -> Dataset:
    """Build a PhysicsNeMo :class:`~physicsnemo.datapipes.Dataset` of windowed rollouts.

    Wraps :class:`TrajectoryWindowReader` and, when ``normalize=True``, fits
    mean/std statistics over the final feature axis and applies a shared
    :class:`~physicsnemo.datapipes.transforms.normalize.Normalize` to ``input`` and
    ``target`` (same feature axis, so one stat set is correct). The returned dataset
    works directly with ``torch.utils.data.DataLoader``.
    """
    reader = TrajectoryWindowReader(
        trajectories, window=window, horizon=horizon, stride=stride
    )
    transforms = None
    if normalize:
        mean, std = _fit_mean_std(reader._traj)
        transforms = Normalize(
            ["input", "target"],
            method="mean_std",
            means={"input": mean, "target": mean},
            stds={"input": std, "target": std},
        )
    return Dataset(reader, transforms=transforms, device=device)
