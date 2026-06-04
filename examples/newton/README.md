<!-- markdownlint-disable MD033 -->
# Newton + PhysicsNeMo integration examples

These examples connect [**Newton**](https://github.com/newton-physics/newton), a
GPU-accelerated physics engine built on Warp, to **PhysicsNeMo**, a physics-AI
training framework. Newton owns the world and the time-stepping. PhysicsNeMo
owns the models, training, reusable optimization/learning workflows, and
deployment paths. Supported live Newton fields cross the learning boundary as
zero-copy Warp-to-Torch views; reporting and other application logic remain
ordinary Python.

The reusable API currently lives under `physicsnemo.experimental` and may change
as the integration matures.

Every example here lives inside PhysicsNeMo and changes nothing in Newton. Some
adapt stock Newton scenes; others build a problem-specific scene locally. The
reusable machinery lives in the
[PhysicsNeMo Newton integration API](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/physicsnemo.experimental.integrations.newton.html).
Each
example only declares the physics-specific pieces (the observation, the loss,
the design parameters).

![Newton plus PhysicsNeMo integration example suite](../../docs/img/newton/newton_overview.png)

## New to both Newton and PhysicsNeMo? Start here

The two libraries have separate jobs:

| Library | What it does |
| --- | --- |
| **Newton** | Simulates the physical world. It owns geometry, mass, joints, materials, collision/contact handling, and the numerical solver that advances time. |
| **PyTorch** | Supplies tensors, neural-network primitives, autograd, losses, and optimizers. |
| **PhysicsNeMo** | Builds on PyTorch with scientific model architectures, data pipelines, distributed training, and reusable physics-AI workflows. |
| **This integration** | Connects Newton's live GPU state to PhysicsNeMo/PyTorch, then supports training, evaluation, and learned deployment. |

PhysicsNeMo is not a replacement for PyTorch, and it does not silently replace
Newton's physics. A PhysicsNeMo model is a normal `torch.nn.Module`. During
teacher generation and validation, Newton remains the source of truth.

### The Newton physics loop

A Newton simulation has a few important pieces:

| Object | Meaning |
| --- | --- |
| `model` | The mostly fixed physical world: bodies, particles, shapes, masses, joints, and materials |
| `state` | Values at one instant: positions, orientations, and velocities |
| `control` | Inputs applied during a step, such as actuator targets or joint forces |
| collision pipeline / `contacts` | Geometric interactions found for the current state |
| `solver` | The numerical method that computes the next state |

Conceptually, Newton evaluates:

```text
next_state = solver(state, control, contacts, dt)
```

A displayed frame can contain several smaller solver **substeps**. Increasing
substeps can improve numerical stability or contact resolution, but costs more.
`NewtonEnv` owns this reset/step/rollout loop while still calling the Newton
solver and collision pipeline you selected.

The state fields depend on the physics:

| Physics | Newton fields | Readable integration view |
| --- | --- | --- |
| Particles, soft bodies, MPM | `particle_q`, `particle_qd` | `particles(state).positions`, `.velocities` |
| Rigid bodies and cable segments | `body_q`, `body_qd` | `bodies(state).positions`, `.orientations`, `.spatial_velocities` |
| Articulated robots | `joint_q`, `joint_qd` | `joints(state).coordinates`, `.velocities` |

These readable properties are live Torch views over Newton's Warp arrays. A
read does not require a host copy, and writing through a setter changes the
simulation state.

You do not need to write Warp kernels for normal rollouts, datasets, NeRD
training, or simulator-as-oracle optimization. Newton uses Warp internally; the
integration presents the learning boundary as Torch tensors. A typical public
user provides a Newton scene, an observation, a distribution of initial
conditions/controls, and a task metric. PhysicsNeMo provides the lifecycle,
data bridge, model/training workflow, distributed synchronization, evaluation,
and deployment adapters.

### Smallest complete rollout

This loads a stock Newton scene headlessly, reads its particle state as a Torch
observation, and advances 60 frames:

```python
import torch
from newton.examples.diffsim.example_diffsim_ball import Example as BallScene

from physicsnemo.experimental.integrations.newton import (
    NewtonEnv,
    particles,
)


def observe(state):
    ball = particles(state)
    return torch.cat((ball.positions[0], ball.velocities[0]))


env = NewtonEnv.from_example(
    BallScene,
    observe=observe,
    substeps=4,
    collide_on_reset=True,
)
initial = env.reset()
rollout = env.rollout(steps=60)

print(initial.shape)               # torch.Size([6])
print(rollout.observations.shape)  # torch.Size([61, 6])
```

Newton builds and advances the ball scene. PhysicsNeMo provides the headless
scene adapter, lifecycle, readable zero-copy state, and Torch trajectory. The
`observe` function is intentionally plain Python: it defines exactly which
physical values the learning problem sees. `from_scene(...)` resets from the
scene's authored initial state and reuses supplied contacts unless
`collide_each_substep=True` is requested.

Changing live physics state is similarly direct:

```python
env.reset()
particles(env.state).velocities = torch.tensor(
    [[0.0, 5.0, -5.0]], device=initial.device
)
new_rollout = env.rollout(steps=60)
```

### Where learning begins

For a basic next-step model, PhysicsNeMo turns trajectories into normalized
windows and provides a reusable model, while the loss and optimizer remain
ordinary PyTorch:

```python
import torch
import torch.nn.functional as F
from physicsnemo.datapipes import DataLoader
from physicsnemo.experimental.integrations.newton import ResidualDynamics, trajectory_dataset

dataset = trajectory_dataset(rollout.observations, window=8, horizon=1)
loader = DataLoader(dataset, batch_size=32)
model = ResidualDynamics.mlp(state_dim=6).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)

for batch in loader:
    prediction = model(batch["input"][:, -1])
    loss = F.mse_loss(prediction, batch["target"][:, 0])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

The examples below use higher-level workflows when the problem needs
differentiable physics gradients, active learning, causal history, distributed
teacher generation, global evaluation, or deployment as a learned solver step.
The full beginner-oriented API guide is the
[Newton integration documentation](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/physicsnemo.experimental.integrations.newton.html).

## Examples

Each folder contains the full problem explanation, commands, results, figures,
and method references.

| Example | What it demonstrates | Newton physics |
| --- | --- | --- |
| [diffsim](./diffsim/) | Train a surrogate from trajectories and solver gradients | Differentiable semi-implicit ball simulation |
| [nozzle](./nozzle/) | Optimize a design with Newton as a simulator oracle | Non-differentiable implicit-MPM nozzle flow |
| [nerd](./nerd/) | Replace Newton solver steps with NeRD across different state representations | Featherstone Cartpole and contact-rich VBD RJ45 cable |

## Shared run environment

For an installed PhysicsNeMo package, select the CUDA backend matching the host
and install the Newton integration:

```bash
pip install "nvidia-physicsnemo[cu12,newton]"  # CUDA 12
pip install "nvidia-physicsnemo[cu13,newton]"  # CUDA 13
```

The extra includes Newton's MuJoCo solver runtime and the dependencies used by
the bundled source examples and renderers without installing Newton's broader
example suite. From a PhysicsNeMo source checkout:

```bash
uv sync --extra cu12 --extra newton
```

The examples can also import a local Newton checkout at run time. Point
`PYTHONPATH` at it, then run any example by its path. From the PhysicsNeMo
repository root:

```bash
PYTHONPATH=/path/to/newton uv run python examples/newton/diffsim/example_diffsim_ball_surrogate_bptt.py
PYTHONPATH=/path/to/newton uv run python examples/newton/nozzle/example_mpm_nozzle_design.py
PYTHONPATH=/path/to/newton uv run python examples/newton/nerd/example_cartpole_nerd.py
PYTHONPATH=/path/to/newton uv run python examples/newton/nerd/example_rj45_nerd.py --smoke
```

GPU is recommended for the MPM and contact examples. Training and optimization
scripts write reports and scorecards; plotting and rendering utilities write the
figures or GIFs named in their help text. Pass `--help` for the full flag list.
The per-folder READMEs provide reduced commands where available.

## The integration library

`physicsnemo.experimental.integrations.newton` is optional and imports without Newton
installed:

- **Scene and lifecycle.** `NewtonEnv.from_example(ExampleClass, ...)` builds and
  wraps a stock Newton example headlessly. `NewtonEnv` drives `reset(**fields)`
  and `rollout(...)`. An observation is a plain `state -> Tensor` callable.
- **Zero-copy data.** `field_to_torch` exposes live Warp arrays as Torch views;
  the readable state views below provide named setters.
- **Readable state views.** `particles(state)`, `bodies(state)`, and
  `joints(state)` give Newton's packed Warp arrays obvious names as live,
  zero-copy Torch tensors:

  ```python
  from physicsnemo.experimental.integrations.newton import bodies

  rod = bodies(state)
  rod.positions            # (N, 3) Torch view, no copy
  rod.linear_velocities    # (N, 3), the v-part of the 6-vector body_qd
  ```

- **Differentiable rollout.** `differentiable_rollout(env,
  rollout_steps=..., loss_fn=..., field=...)` runs a Warp-tape rollout and
  returns the trajectory, the adjoint, and the loss.
- **Surrogate training.** `BPTTSurrogate` trains a gradient-matched residual
  model from batches built by `collect_teacher_batch`.
- **Design optimization.** `optimize_design(...)` uses a `DesignSurrogate` to
  spend expensive Newton evaluations on promising Sobol candidates.
- **NeRD learned dynamics.** `NeRDProblem` adapts a Newton run, state codecs
  cover joints, bodies, particles, composites, and custom state, and `fit_nerd`
  returns a deployable learned `NewtonStepModel`.

## Running distributed

The examples run single-process by default. Once you initialize a
`DistributedManager`, each rank uses its own GPU (via `resolve_device`) and one-off
outputs are written once (guarded by `is_main_process`). Most examples remain
plain per-process loops, so each rank can independently generate a teacher-data
shard. `fit_nerd(...)` and `train_nerd(...)` compute global normalization
statistics and train synchronously with DDP under `torchrun`. The integration
API guide's [Distributed NeRD training](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/physicsnemo.experimental.integrations.newton.html#distributed-nerd-training)
section documents both patterns.

## References

- [Newton](https://github.com/newton-physics/newton), GPU-accelerated physics engine
  built on [Warp](https://github.com/NVIDIA/warp)
- [PhysicsNeMo](https://github.com/NVIDIA/physicsnemo)
- Per-capability methods and citations are listed in each folder's README
  ([diffsim](./diffsim/README.md), [nozzle](./nozzle/README.md),
  [nerd](./nerd/README.md)).
