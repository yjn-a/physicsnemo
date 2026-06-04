<!-- markdownlint-disable MD033 -->
# MPM nozzle inverse-design (simulator-as-oracle active learning)

Inverse-design a Newton material-point-method (MPM) nozzle with a PhysicsNeMo
active-learning loop. A batch of candidate nozzle geometries is simulated in
Newton's non-differentiable implicit-MPM solver, which acts as the oracle. A
fast `physicsnemo.models.mlp.FullyConnected` surrogate learns the map from a
6-parameter design to a flow-quality objective, and a surrogate-guided
acquisition spends the expensive simulator only on the designs most likely to
improve it. This is the CAE / design-optimization counterpart to the
differentiable ball example: this workflow treats Newton's implicit-MPM solver
as a black-box oracle rather than backpropagating through it.

## Problem overview

The Newton scene fixes a lumpy "messy" inlet charge above a nozzle and asks for
the geometry that turns that messy upstream feed into a steady, on-target
downstream mass flow. Every candidate uses the exact same inlet charge, so the
optimizer must improve the shape of the nozzle, not the feed. The implicit-MPM
solver steps each design until the charge drains, and the scene measures the
normalized mass-flow rate through a plane below the nozzle along with its
stability (coefficient of variation), spread, and coverage. A combined
objective rewards a flow rate near the target with low variation and good
coverage, plus a small engineering penalty for unmanufacturable profiles (steep
wall slopes or a too-narrow aperture).

The design space is 6 interpretable engineering parameters: three radii
(`r_top` inlet, `r_meter` throat, `r_aperture` exit), a metering-height fraction
`z_meter_frac`, and two curvature exponents (`lower_exponent`, `upper_exponent`)
that shape the contraction above and below the throat. These map to a monotone
surface-of-revolution radius profile r(z). The learning task is to find the
design that minimizes the flow-quality objective using as few MPM evaluations as
possible, because each MPM simulation is the dominant cost.

## Method

The reusable loop is
`physicsnemo.experimental.integrations.newton.optimize_design`. The physics
half lives next to the example in
`nozzle_scene.py`, which builds the geometry, emits the fixed inlet charge,
batches several worlds into one Newton model, runs `SolverImplicitMPM`, and
returns the flow-quality objective. The example file only declares the
problem-specific pieces (the design bounds, the oracle callable, and the report).

The loop alternates two stages.

1. Bootstrap with coverage. A scrambled low-discrepancy Sobol batch over the
   unit cube seeds the surrogate with a well-spread set of designs. Each
   unit-cube point is mapped to a valid design that keeps
   `aperture <= meter <= inlet`, then simulated in Newton MPM (the oracle).
2. Surrogate-guided acquisition. A `FullyConnected` surrogate (wrapped in
   `DesignSurrogate`, with target standardization and a small AdamW/MSE fit) is
   refit on every evaluated design so far. It scores a large Sobol candidate
   pool, then sends the best-predicted designs plus a small exploration sample
   back to Newton. The surrogate is refit after each Newton batch.

The non-differentiable MPM solver only ever returns a scalar objective per
design, never a gradient, which is exactly the regime where the
simulator-as-oracle loop earns its keep. The total oracle budget is
`bootstrap + rounds * num_worlds` MPM design evaluations, batched `num_worlds`
designs per Newton model.

## Getting started

### Prerequisites

The example imports a Newton checkout at run time and uses Newton's
implicit-MPM solver on the GPU. Point `PYTHONPATH` at a Newton checkout (or
`pip install` Newton). From the repository root:

```bash
PYTHONPATH=/path/to/newton python examples/newton/nozzle/example_mpm_nozzle_design.py
```

`nozzle_scene.py` is a local sibling module imported by the example, so keep the
two files in this folder together. The MPM oracle runs on Warp's default device
(the GPU when one is visible). Use `--torch-device cuda` for the tiny surrogate.

### Running

Full (best-performance) run. This spends a larger oracle budget for a
converged convergence curve and a clean surrogate-parity plot:

```bash
PYTHONPATH=/path/to/newton python examples/newton/nozzle/example_mpm_nozzle_design.py \
    --torch-device cuda \
    --num-worlds 8 --bootstrap 32 --rounds 10 \
    --surrogate-epochs 400 --hidden-dim 192 --depth 4 \
    --sim-time 1.5 --fps 90 --substeps 6 --max-iterations 260 --voxel-size 0.010
```

Fast smoke check (reduced MPM fidelity, for an end-to-end sanity run):

```bash
PYTHONPATH=/path/to/newton python examples/newton/nozzle/example_mpm_nozzle_design.py \
    --num-worlds 4 --bootstrap 8 --rounds 2 \
    --sim-time 0.6 --fps 60 --substeps 4 --max-iterations 80
```

Each run writes a Markdown report (`nozzle_design_report.md`) and a PNG
scorecard (`nozzle_design.png`) to `outputs/nozzle/`. Pass `--help` for the full
flag list (`--target-flow` sets the desired normalized mass-flow rate, default
0.75).

Pass `--save-pareto-data` to also write `outputs/nozzle/pareto_data.npz`, which
the two companion scripts consume to produce the figures below:

```bash
# the geometry+jet, batched-worlds, and before/after renders
PYTHONPATH=/path/to/newton python examples/newton/nozzle/render_nozzle.py --view single
PYTHONPATH=/path/to/newton python examples/newton/nozzle/render_nozzle.py \
  --view worlds --num-worlds 81
PYTHONPATH=/path/to/newton python examples/newton/nozzle/render_nozzle.py --view before-after
# the Pareto-front exploration plot
PYTHONPATH=/path/to/newton python examples/newton/nozzle/plot_pareto.py
```

## Results

The full run uses 112 Newton MPM evaluations over
10 active-learning rounds. The best-so-far objective drops from
0.3124 at bootstrap to 0.1231, and the best design
lands at a normalized flow rate of 0.751 against a target of
0.75, with flow stability (cv) 0.130 and coverage
0.982.

The scorecard below shows the four panels written by the run: active-learning
convergence (best objective versus round), surrogate parity (Newton-measured
objective versus surrogate prediction on the evaluated designs), the optimized
nozzle cross-section, and the achieved flow rate versus the target.

![MPM nozzle inverse-design scorecard](../../../docs/img/newton/newton_nozzle_design.png "Newton MPM nozzle inverse-design (active learning)")

### Before and after optimization

The bootstrap design (the best of the initial Sobol batch, orange) next to the
optimized best design (green), each draining the identical inlet charge. The
optimized throat meters the flow toward the target rate.

![Bootstrap nozzle and optimized nozzle draining the same charge](../../../docs/img/newton/newton_nozzle_before_after.gif)

### Batched design worlds

The active-learning loop scores candidate designs by simulating them as parallel
Newton worlds. Here are 81 of the early, diverse designs running together on a
shared ground, each nozzle a different color, all advanced by one batched MPM
solve. This batching is what makes spending the expensive solver on a whole
query round at once practical.

![Candidate nozzle designs simulated as parallel Newton worlds](../../../docs/img/newton/newton_nozzle_worlds.gif)

### Design-space exploration (Pareto front)

Every Newton MPM evaluation is one point below, flow-error against stability,
colored by active-learning round (round 0 is the diverse Sobol bootstrap, later
rounds are surrogate-guided and concentrate near the front). The red curve is the
non-dominated front and the star is the chosen best. The 2D view is a projection
of the full four-term objective (flow-error, stability, coverage, and a
manufacturability penalty), so the chosen best can sit just off the 2D front.

![Pareto-front exploration across active-learning rounds](../../../docs/img/newton/newton_nozzle_pareto.png)

## References

- [Newton physics engine](https://github.com/newton-physics/newton)
- [NVIDIA Warp](https://github.com/NVIDIA/warp)
- [Material point method (MPM)](https://en.wikipedia.org/wiki/Material_point_method)
- [Sobol sequences (low-discrepancy sampling)](https://en.wikipedia.org/wiki/Sobol_sequence)
