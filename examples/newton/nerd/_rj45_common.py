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

"""Shared helpers for the RJ45 NeRD example and its renderer.

These two sibling scripts (``example_rj45_nerd.py`` and
``render_rj45_nerd_comparison.py``) are run directly, so they import this module
by name via the script directory on ``sys.path``. Only the genuinely identical
pieces live here: the lazy USD-backed scene loader (with its actionable ``pxr``
guard) and the ``_smoothstep`` insertion-progress shaping. Each script still owns
its own scene construction and command generation, which legitimately differ
between training and rendering.
"""

from __future__ import annotations

from functools import cache


@cache
def load_rj45_scene() -> tuple[type, float]:
    """Load Newton's USD-backed RJ45 scene type and plug seating offset.

    Raises a focused :class:`RuntimeError` when the Pixar USD Python bindings are
    unavailable. The import remains local so non-USD Newton workflows do not
    require or import USD.
    """
    try:
        from pxr import Usd  # noqa: F401
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "The RJ45 example requires Pixar USD Python bindings. Install the "
            "PhysicsNeMo 'newton' extra; Python 3.14 requires usd-core>=26.5."
        ) from error

    try:
        from newton.examples.contacts.example_contacts_rj45_plug import (
            PLUG_Y_OFFSET,
        )
        from newton.examples.contacts.example_contacts_rj45_plug import (
            Example as RJ45Scene,
        )
    except ModuleNotFoundError as error:
        if error.name == "pxr" or (error.name and error.name.startswith("pxr.")):
            raise RuntimeError(
                "The RJ45 example requires Pixar USD Python bindings. Install the "
                "PhysicsNeMo 'newton' extra; Python 3.14 requires usd-core>=26.5."
            ) from error
        raise
    return RJ45Scene, float(PLUG_Y_OFFSET)


def smoothstep(value: float) -> float:
    """Smoothly ramp ``value`` from 0 to 1 with zero slope at both ends."""
    value = min(max(value, 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)
