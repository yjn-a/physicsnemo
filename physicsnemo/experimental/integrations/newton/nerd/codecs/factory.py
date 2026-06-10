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

"""Factory that builds a ready NeRD state codec from a finalized Newton model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from physicsnemo.experimental.integrations.newton.nerd.codecs.base import (
    NeRDStateCodec,
    _has_per_world_entities,
)
from physicsnemo.experimental.integrations.newton.nerd.codecs.composite import (
    NeRDCompositeStateCodec,
)
from physicsnemo.experimental.integrations.newton.nerd.codecs.entity import (
    NeRDBodyHeadingFrame,
    NeRDBodyStateCodec,
    NeRDFixedFrame,
    NeRDParticleStateCodec,
)
from physicsnemo.experimental.integrations.newton.nerd.codecs.joint import (
    NeRDJointStateCodec,
)


def nerd_state_codec(
    model: Any,
    representation: str | Sequence[str] = "auto",
    *,
    joint_robot_centric: bool = True,
    body_reference_frame: NeRDFixedFrame | NeRDBodyHeadingFrame | None = None,
) -> NeRDStateCodec:
    """Build a ready NeRD state codec from a finalized Newton model.

    ``"auto"`` prefers generalized coordinates for articulated models, then
    builds particle/body entity codecs from the dynamic state families present.
    Coupled particle-body scenes become a composite codec. Pass an explicit
    representation or sequence such as ``("joint", "particle")`` when the
    desired learned state is ambiguous. ``joint_robot_centric`` controls only
    generalized joint coordinates. Maximal-coordinate body state uses Newton
    world coordinates unless ``body_reference_frame`` explicitly supplies a
    fixed-environment or moving-body frame. Particle components remain in world
    coordinates; coupled applications that need transformed particle state
    should provide a custom codec.
    """
    if not isinstance(representation, str):
        return NeRDCompositeStateCodec(
            *(
                nerd_state_codec(
                    model,
                    item,
                    joint_robot_centric=joint_robot_centric,
                    body_reference_frame=body_reference_frame,
                )
                for item in representation
            )
        )
    if representation == "joint":
        return NeRDJointStateCodec(model, robot_centric=joint_robot_centric)
    if representation == "body":
        return NeRDBodyStateCodec(
            model,
            reference_frame=body_reference_frame,
        )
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
        joint = NeRDJointStateCodec(model, robot_centric=joint_robot_centric)
        if joint_robot_centric and joint.layout.root_is_free:
            components.append(
                NeRDBodyStateCodec(
                    model,
                    reference_frame=body_reference_frame,
                )
            )
        else:
            components.append(joint)
    # The _has_per_world_entities gate is a coarser presence check than the
    # per-world index construction inside the entity codecs (which requires
    # equal non-zero counts per world). When an entity passes the gate but its
    # layout is too irregular for NeRD's fixed topology, surface the same
    # explicit-codec guidance as the "could not infer" path below rather than a
    # deeper, less-actionable error.
    try:
        if _has_per_world_entities(model, "particle"):
            components.append(NeRDParticleStateCodec(model))
        if not has_generalized_state and _has_per_world_entities(model, "body"):
            components.append(
                NeRDBodyStateCodec(
                    model,
                    reference_frame=body_reference_frame,
                )
            )
    except ValueError as error:
        raise ValueError(
            "could not infer a NeRD state representation from this Newton model "
            f"({error}); pass an explicit custom NeRDStateCodec"
        ) from error
    if not components:
        raise ValueError(
            "could not infer a NeRD state representation from this Newton model; "
            "pass an explicit custom NeRDStateCodec"
        )
    return (
        components[0] if len(components) == 1 else NeRDCompositeStateCodec(*components)
    )
