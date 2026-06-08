Experimental Design Spaces
==========================

.. currentmodule:: physicsnemo.experimental.integrations.newton.design_space

The design-space API describes named bounded physical variables independently
of any simulator or optimization algorithm. Normalized coordinates remain
convenient for neural models and gradient optimization, while
:class:`DesignSpace` owns conversion to physical values, integer realization,
named decoding, config serialization, sampling, semantic lookup, and
cache-compatible schema fingerprints.

Use one shared variable whenever parts must be exactly equal. Use
:class:`SimilarityConstraint` when independently parameterized parts may differ
but should remain close.

After optimization, :func:`select_diverse_designs` can thin a large proposal
set without collapsing geometric variety. Optional group coverage preserves
proposals from different optimizer trajectories or generators, while required
indices retain known anchors before the remaining budget is ranked.
:func:`select_verified_design` implements a simulator-independent acceptance
gate: a learned proposal replaces the measured incumbent only when its
authoritative score is better.

.. code-block:: python

    from physicsnemo.experimental.integrations.newton.design_space import (
        DesignRegularizer,
        DesignSpace,
        DesignVariable,
        SimilarityConstraint,
    )

    space = DesignSpace(
        (
            DesignVariable("left_length", 0.02, 0.08),
            DesignVariable("right_length", 0.02, 0.08),
            DesignVariable("part_count", 2, 6, kind="integer"),
        )
    )
    normalized = space.sample_sobol(64, seed=4)
    physical = space.decode(normalized, realize_discrete=True)

    regularizer = DesignRegularizer(
        space,
        (
            SimilarityConstraint(
                (("left_length", "right_length"),),
                weight=0.1,
            ),
        ),
    )

API
---

.. automodule:: physicsnemo.experimental.integrations.newton.design_space
   :members:
   :show-inheritance:
