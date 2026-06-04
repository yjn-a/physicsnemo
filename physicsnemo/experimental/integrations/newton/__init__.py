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

"""PhysicsNeMo adapters for Newton simulation, learning, and deployment.

The optional integration provides zero-copy Warp/Torch state views, a reusable
:class:`NewtonEnv` lifecycle, differentiable and simulator-in-the-loop learning
workflows, and NeRD learned solver replacements.

Exports are loaded lazily so importing this package does not import Newton or
optional PhysicsNeMo model/datapipe stacks until a feature is requested.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "BPTTSurrogate": "surrogate",
    "DesignResult": "design",
    "DesignSurrogate": "design",
    "DifferentiableRollout": "components",
    "NeRDProblem": "nerd",
    "NeRDTrainingConfig": "nerd",
    "NewtonComponents": "components",
    "NewtonEnv": "env",
    "NewtonRollout": "components",
    "ResidualDynamics": "surrogate",
    "NewtonStepModel": "step_model",
    "TeacherBatch": "surrogate",
    "TeacherSample": "surrogate",
    "TrainedNeRDModel": "nerd",
    "bodies": "state",
    "collect_teacher_batch": "surrogate",
    "differentiable_rollout": "adjoint",
    "field_to_torch": "data",
    "fit_nerd": "nerd",
    "is_main_process": "distributed",
    "joints": "state",
    "load_example_scene": "scene",
    "optimize_design": "design",
    "optimize_field_in_newton": "adjoint",
    "optimize_field_in_newton_multistart": "adjoint",
    "particles": "state",
    "resolve_device": "distributed",
    "trajectory_dataset": "trajectory",
    "write_state_fields": "step_model",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load a public integration feature when first requested."""

    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
