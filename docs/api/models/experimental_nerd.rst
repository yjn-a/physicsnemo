Experimental Neural Robot Dynamics (NeRD)
=========================================

These models live under :mod:`physicsnemo.experimental` and may change as the
NeRD workflows mature.

A causal relative-dynamics sequence model. ``NeRDTransformer`` consumes a history window of per-step input
tokens (a robot state embedding concatenated with its actuation and any
conditioning) and emits a per-token prediction. ``forward`` returns all tokens for
teacher-forced training; autoregressive deployment uses the final token. The
model is application neutral (choose scalar
``input_dim`` / ``prediction_dim``); the delta-to-next-state conversion, the
robot-centric framing, and normalization live in the caller (see
:mod:`physicsnemo.experimental.integrations.newton.nerd`).

The transformer reuses :class:`physicsnemo.nn.TimmSelfAttention`'s native causal
attention path and PhysicsNeMo :class:`physicsnemo.core.Module` checkpointing.
The Newton integration supplies high-level teacher harvesting, automatic DDP
training under ``torchrun``, evaluation, and deployment. This Transformer is the
paper-compatible default; the Newton NeRD workflow can also train another normal
sequence-to-sequence PhysicsNeMo or PyTorch module.

.. autoclass:: physicsnemo.experimental.models.nerd.NeRDTransformer
    :show-inheritance:
    :members:
    :exclude-members: forward

Entity-aware NeRD transformer
-----------------------------

``NeRDEntityTransformer`` retains one token per body, particle, or other entity.
It mixes entities within each frame, then applies causal attention through time.
The generic Newton NeRD workflow selects it automatically for entity-shaped
state.

.. autoclass:: physicsnemo.experimental.models.nerd.NeRDEntityTransformer
    :show-inheritance:
    :members:
    :exclude-members: forward
