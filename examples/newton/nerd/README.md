<!-- markdownlint-disable MD033 -->
# Neural Robot Dynamics for Newton

These examples show how [Neural Robot Dynamics](https://neural-robot-dynamics.github.io/)
(NeRD) can learn a single Newton simulation step and then run that learned model
on its own, frame after frame, in place of the analytical solver.

We include two deliberately different problems so you can watch the same
workflow stretch across very different physics:

| Example | Newton state learned by NeRD | Teacher |
| --- | --- | --- |
| `example_cartpole_nerd.py` | Generalized joint coordinates and velocities | Featherstone articulation solver |
| `example_rj45_nerd.py` | One pose and spatial velocity token per rigid body | Contact-rich VBD cable simulation |

Both share the same public PhysicsNeMo workflow, so you can change the state
representation, inputs, model, and physical evaluation metric without ever
writing a new trainer or deployment API.

## What NeRD learns

The core idea is small but powerful: instead of learning an entire trajectory,
NeRD learns to reproduce a *single* simulation step. Newton's solver advances
the world by one frame; NeRD learns to imitate that one transition. Once it can
do that reliably, you can call it over and over, feeding each prediction back in
as the next input, and let it generate a full rollout on its own, no analytical
solver in the loop.

Concretely, let `s[t]` be the physical state at frame `t`, `c[t]` any input your
application defines (forces, target poses, commands, and so on), and `h` the
causal history length. Rather than predicting the next state outright, NeRD
predicts a *relative* physical update and integrates it onto the current state:

```text
delta_state[t] = model(encode(state[t-h+1:t]), input[t-h+1:t])
state[t+1] = integrate(state[t], delta_state[t])
```

A few things are worth unpacking here:

- **It predicts changes, not absolute states.** Learning the small
  frame-to-frame *delta* is far easier and more numerically stable than
  regressing the next state directly, and it keeps predictions close to the
  physically valid manifold. This residual formulation is central to the NeRD
  paper.
- **It looks at a short window of history.** The model conditions on the last
  `h` frames (`state[t-h+1:t]`) rather than just the current frame. This causal
  window lets it capture effects that a single snapshot can't, such as contact
  and velocity history, which matters most in the contact-rich RJ45 example.
- **The state codec speaks each quantity's native geometry.** `encode`, the
  relative update, and `integrate` are all defined by the codec so that updates
  stay physically meaningful. For example, joint angles wrap at `2 * pi`, while
  rigid-body orientation changes are expressed as rotation-vector deltas and
  re-integrated through normalized quaternions, rather than naively subtracting
  raw values.
- **Inputs and targets are normalized.** PhysicsNeMo computes global mean/std
  statistics over the collected trajectories and trains the model on normalized
  relative dynamics, so no single channel dominates the loss.

The real test isn't one-step accuracy, it's the **free-running rollout**. During
evaluation, each prediction becomes the next input to the model, with no teacher
correction. This is the hard, deployment-relevant regime: a tiny per-step error
can compound into large long-horizon drift, so the scorecards in this folder
report error accumulated over hundreds of autoregressive frames rather than a
single step.

Throughout, Newton stays the source of teacher trajectories and held-out
validation, and PhysicsNeMo handles the rest, the learned models, distributed
training, normalization, causal windows, evaluation utilities, checkpoints, and
live learned-step deployment.

For the full mathematical formulation, the training methodology, and the
benchmark results this workflow is based on, see the NeRD paper
([Xu et al., CoRL 2025](https://neural-robot-dynamics.github.io/)).

## One workflow for a new Newton problem

The reusable API has just four pieces:

| Piece | Responsibility |
| --- | --- |
| advanced `NeRDStateCodec` | Read/write Newton state and encode physically valid relative updates |
| `NeRDProblem` | Reset and advance one application-specific Newton run |
| `fit_nerd` / advanced `train_nerd` | Collect or consume trajectories, normalize them, and train |
| `TrainedNeRDModel` | Evaluate, save/load, predict, and create a `NewtonStepModel` |

For a standard Newton scene, a new problem can be refreshingly small:

```python
import numpy as np
import torch

from physicsnemo.experimental.integrations.newton import NeRDProblem, fit_nerd


def randomize(env, rng: np.random.Generator):
    # Randomize the initial Newton state for this application's operating range.
    ...


def sample_inputs(rng, world_count, frame):
    # Any model input owned by the application. This may instead return
    # [world_count, entity_count, features] for per-body/per-particle inputs.
    return torch.zeros(world_count, 3)


def apply_inputs(env, inputs, frame, substep):
    # Map the chosen features into Newton controls, forces, targets, or materials.
    ...


problem = NeRDProblem.from_env(
    env,
    state_codec="auto",
    randomize=randomize,
    sample_inputs=sample_inputs,
    apply_inputs=apply_inputs,
)
trained = fit_nerd(
    problem,
    num_trajectories=10_000,
    num_frames=100,
)
learned_step = trained.as_step_model(
    newton_model=env.model,
    input_from_step=lambda state, control, contacts, dt: control.features,
)
```

The inputs are intentionally defined by your example, not by NeRD itself. They
might be joint forces, target poses, material properties, external loads,
contact flags, commands, or a zero-width tensor for fully autonomous dynamics:

- Global inputs use shape `[worlds, features]`.
- Entity-aligned inputs use shape `[worlds, entities, features]`.
- A state-feedback policy can be captured inside the sampling callback.
- A custom `NeRDStateCodec` can expose any fixed-topology Newton state and define
  its physically correct relative update.
- A run with custom controllers, multiple solvers, or unusual frame logic can
  construct `NeRDProblem(codec, get_state, reset, advance, sample_inputs)`
  directly.
- Already have data? Import `NeRDDataset` and `train_nerd` from
  `physicsnemo.experimental.integrations.newton.nerd` and skip collection
  entirely.

PhysicsNeMo automatically infers joint, body, particle, and coupled
particle/body state. Fixed topology is the only fundamental NeRD assumption; if
your application has variable topology, define a padded/masked representation in
your example or custom codec.

Device placement is optional, not baked into the workflow. Collection follows
the Newton state, training follows the trajectory data, and an active
PhysicsNeMo distributed run uses its rank-local device. Pass `device=...` only
when you want to override that placement.

## Model flexibility

`dynamics_model="auto"` picks the paper-compatible `NeRDTransformer` for vector
state and `NeRDEntityTransformer` for entity-token state. Both reuse PhysicsNeMo
attention and model infrastructure.

The workflow isn't tied to those architectures, though. `dynamics_model` can be:

- one of the directly adapted PhysicsNeMo model-registry names
  (`"NeRDTransformer"`, `"NeRDEntityTransformer"`, or `"FullyConnected"`);
- a ready `torch.nn.Module`; or
- a builder that receives the advanced `NeRDModelSpec` once the input and output
  shapes are known.

Reach for the builder form when you want a different architecture; it makes the
mapping from `NeRDModelSpec` to that model's constructor explicit instead of
guessing constructor argument names. For example, Cartpole's full state is
Markovian, so a standard PhysicsNeMo MLP can ride the very same collection,
training, evaluation, checkpoint, and deployment path:

```python
trained = fit_nerd(
    problem,
    num_trajectories=10_000,
    num_frames=100,
    dynamics_model="FullyConnected",
    model_kwargs={
        "layer_size": 192,
        "num_layers": 6,
        "activation_fn": "silu",
        "skip_connections": True,
    },
)
```

A compatible model preserves the leading batch/time and optional entity
dimensions and returns the codec's relative-update shape. This ordinary forward
contract keeps your architecture experiments cleanly separated from
Newton-specific physics and deployment.

## Distributed training

The same `fit_nerd` or `train_nerd` call works in a single process or under an
active distributed process group. PhysicsNeMo:

- shards teacher collection across ranks;
- computes global normalization statistics;
- treats `NeRDTrainingConfig.batch_size` as a global batch;
- trains with Distributed Data Parallel; and
- returns the same deployable trained bundle on every rank.

Launch one process per available GPU:

```bash
PYTHONPATH=/path/to/newton uv run torchrun --standalone \
  --nproc_per_node=<gpus_per_node> examples/newton/nerd/example_cartpole_nerd.py
```

The API and global training recipe stay the same for multi-node runs.

## Cartpole recreation

The Cartpole example recreates the contact-free experiment from the NeRD paper.
It uses a 50 kg cart, a 2.5 kg pole, a Featherstone teacher, five solver substeps
per 60 Hz frame, random state and cart-force trajectories, wrapped relative
joint updates, and the paper's passive free-running metric.
The Cartpole URDF is adapted from the
[NeRD reference repository](https://github.com/NVlabs/neural-robot-dynamics/blob/main/envs/warp_sim_envs/assets/cartpole_single.urdf).

```bash
# Scaled short run
PYTHONPATH=/path/to/newton uv run python \
  examples/newton/nerd/example_cartpole_nerd.py

# Same NeRD physics workflow with a standard PhysicsNeMo model
PYTHONPATH=/path/to/newton uv run python \
  examples/newton/nerd/example_cartpole_nerd.py --model fully-connected

# Paper data and optimization budget
PYTHONPATH=/path/to/newton uv run torchrun --standalone \
  --nproc_per_node=<gpus_per_node> \
  examples/newton/nerd/example_cartpole_nerd.py --paper
```

![NeRD Cartpole scorecard](../../../docs/img/newton/cartpole_nerd_scorecard.png)

All values below use the same error, averaged over every predicted frame and
2048 randomized passive trajectories.

| Horizon | Paper, published | Released checkpoint by paper authors | Scaled short run |
| ---: | ---: | ---: | ---: |
| 100 | 0.0002 m / 0.0004 rad | 0.0002 m / 0.0004 rad | 0.0035 m / 0.0067 rad |
| 500 | 0.004 m / 0.013 rad | 0.0042 m / 0.0149 rad | 0.0976 m / 0.1574 rad |
| 1000 | 0.033 m / 0.075 rad | 0.0318 m / 0.0761 rad | 0.4116 m / 0.3955 rad |

The checked-in solid curves come from a scaled short run: 10K trajectories and
100K optimizer updates. The released-checkpoint column records the paper
authors' reference values; this repository does not load that external
checkpoint. The short-run column uses this implementation and metric, and its
gap simply reflects the much smaller optimization budget, not a claim that it
reproduces the released checkpoint.

The renderer trains a compact model and shows the analytical and learned
cartpoles face-on:

```bash
PYTHONPATH=/path/to/newton uv run python \
  examples/newton/nerd/render_nerd_comparison.py
```

![Analytical and learned Cartpole](../../../docs/img/newton/cartpole_nerd.gif)

## Contact-rich RJ45 cable

The RJ45 example learns maximal-coordinate motion for the cable links, plug, and
latch. `NeRDEntityTransformer` keeps one token per rigid body, exchanges
information among bodies within a frame, and then applies causal attention
through time. The example supplies its own insertion command and emphasizes the
task-critical connector bodies in the loss, while the generic NeRD trainer stays
scene-independent.

```bash
# Full training and held-out evaluation (the contact scene requires a CUDA GPU)
PYTHONPATH=/path/to/newton uv run python \
  examples/newton/nerd/example_rj45_nerd.py --full --save-checkpoint --device cuda

# Side-by-side Newton VBD and learned rollout
PYTHONPATH=/path/to/newton uv run python \
  examples/newton/nerd/render_rj45_nerd_comparison.py --device cuda
```

By default, `example_rj45_nerd.py` compiles the checkpoint with
`torch.compile(mode="reduce-overhead")` and warms every causal history length
before timing; pass `--no-compile-model` for an eager baseline.
`render_rj45_nerd_comparison.py` runs the checkpoint eagerly. Training and
checkpoint serialization stay in FP32; the compiled runtime is just an
inference-only view of the same saved model.

![RJ45 NeRD scorecard](../../../docs/img/newton/rj45_nerd.png)

The scorecard separates model quality from inference performance:

| Result | Checkpoint | Evaluation | Value |
| --- | --- | --- | ---: |
| Autoregressive accuracy | Trained, 100 epochs / 100K updates | 16 held-out trajectories, 319 predicted frames | 0.80 mm body-position RMSE |
| Newton VBD runtime | Newton VBD | Per simulation step | 6.70 ms |
| NeRD compiled runtime | NeRD with `torch.compile` | Per autoregressive step | 1.05 ms |

The left and center panels use the fully trained checkpoint and show its
319-step free-running accuracy and complete 100-epoch loss curve. The right
panel compares the measured per-step runtime of Newton VBD and compiled NeRD.
On the benchmark NVIDIA L40, compiled NeRD runs 6.4x faster per step than Newton
VBD.

![Newton VBD and NeRD RJ45 rollouts](../../../docs/img/newton/rj45_vbd_vs_nerd.gif)

## References

- [Neural Robot Dynamics](https://neural-robot-dynamics.github.io/), Xu et al.,
  CoRL 2025
- [Newton](https://github.com/newton-physics/newton)
- [PhysicsNeMo Newton integration API](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/physicsnemo.experimental.integrations.newton.html)
- [NeRD model API](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/models/experimental_nerd.html)
