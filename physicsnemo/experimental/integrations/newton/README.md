# `physicsnemo.experimental.integrations.newton`

PhysicsNeMo adapters for [Newton](https://github.com/newton-physics/newton), a
GPU-accelerated physics engine built on Warp.

This API is experimental and may change as the integration matures.

Newton owns the physical world and numerical time stepping. PhysicsNeMo owns the
models and reusable physics-AI workflows. This optional integration connects
them without moving live simulation state through the CPU.

Runnable examples live in [examples/newton](../../../../examples/newton). The
experimental API guide is
[docs/api/physicsnemo.experimental.integrations.newton.rst](../../../../docs/api/physicsnemo.experimental.integrations.newton.rst).

## Mental model

A Newton simulation has a few core objects:

| Newton object | Meaning |
| --- | --- |
| `model` | Mostly fixed bodies, particles, shapes, masses, joints, and materials |
| `state` | Positions, orientations, and velocities at one instant |
| `control` | Actuator targets, forces, or other inputs for a step |
| collision pipeline / `contacts` | Interactions found for the current state |
| `solver` | Numerical method that advances `state_in` to `state_out` |

PhysicsNeMo is built on PyTorch, so users retain ordinary tensors, modules,
losses, autograd, and optimizers. This integration adds the reusable parts a raw
PyTorch script does not know:

| Need | Public integration support |
| --- | --- |
| Drive a Newton scene headlessly | `NewtonEnv`, `load_example_scene` |
| Read/write live Newton arrays as Torch tensors | `field_to_torch`, `particles`, `bodies`, `joints` |
| Differentiate through a Newton rollout | `differentiable_rollout` |
| Train from trajectories and solver gradients | `BPTTSurrogate`, `trajectory_dataset` |
| Use Newton as an optimization oracle | `DesignSurrogate`, `optimize_design` |
| Learn and deploy a Newton step | `NeRDProblem`, `fit_nerd`, `TrainedNeRDModel` |
| Scale a NeRD run | automatic trajectory sharding, global statistics, and DDP |

Newton remains the reference solver during teacher generation and validation. A
learned model replaces a solver step only when explicitly deployed through
`NewtonStepModel`.

## First rollout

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
env.reset()
trajectory = env.rollout(steps=60).observations
```

`NewtonEnv` owns reset, force clearing, collisions, substeps, solver calls, and
state-buffer ping-pong. `from_example(...)` wraps the example through
`from_scene(...)`, which resets from the scene's authored initial state and
reuses supplied contacts by default; pass `collide_each_substep=True` when they
must be refreshed. The observation remains plain application code.

Inputs that must be reapplied after Newton clears forces can use
`before_substep`:

```python
def apply_force(state, control, contacts, dt, substep):
    control.joint_f.fill_(10.0)


env.step(before_substep=apply_force)
```

## State on the learning boundary

Newton packs different physics into different fields:

| Physics | Newton fields | Readable live view |
| --- | --- | --- |
| Particles, soft bodies, MPM | `particle_q`, `particle_qd` | `particles(state)` |
| Rigid bodies and rigid-body cables | `body_q`, `body_qd` | `bodies(state)` |
| Articulations | `joint_q`, `joint_qd` | `joints(state)` |

These views are Torch views over Warp arrays. Reading them does not require a
host copy, and writing them updates the simulation.

```python
rod = bodies(state)
positions = rod.positions
rod.linear_velocities = torch.zeros_like(rod.linear_velocities)
```

## NeRD: one learned-dynamics workflow

[Neural Robot Dynamics](https://neural-robot-dynamics.github.io/) learns a
relative physical update from causal state and input history:

```text
delta_state[t] = model(encode(state[t-h+1:t]), input[t-h+1:t])
state[t+1] = integrate(state[t], delta_state[t])
```

The generic workflow separates four responsibilities:

| Piece | Responsibility |
| --- | --- |
| advanced `NeRDStateCodec` | Read/write Newton state and define physical relative updates |
| `NeRDProblem` | Reset and advance one application-specific teacher run |
| `fit_nerd` / advanced `train_nerd` | Collect or consume trajectories and train |
| `TrainedNeRDModel` | Evaluate, save/load, predict, and deploy a learned step |

The built-in codec factory supports joint, body, particle, and coupled
particle/body state. A custom codec can expose any fixed-topology Newton state.

The common scene path is:

```python
from physicsnemo.experimental.integrations.newton import NeRDProblem, fit_nerd


def randomize(env, rng):
    # Application-specific initial-state randomization.
    ...


def sample_inputs(rng, world_count, frame):
    # Any global features [worlds, features], or entity-aligned features
    # [worlds, entities, features]. Omit for autonomous dynamics.
    ...


def apply_inputs(env, inputs, frame, substep):
    # Map those features into Newton controls, forces, targets, or materials.
    ...


problem = NeRDProblem.from_env(
    env,
    state_codec="auto",
    randomize=randomize,
    sample_inputs=sample_inputs,
    apply_inputs=apply_inputs,
)
trained = fit_nerd(problem, num_trajectories=10_000, num_frames=100)
learned_step = trained.as_step_model(
    newton_model=env.model,
    input_from_step=input_from_step,
)
```

The integration intentionally does not prescribe what an input means. It can be
torque, target pose, material features, per-body force, per-particle features,
contact flags, or any example-defined tensor. A feedback controller can be
captured by the callback. Runs with custom controllers, multiple solvers, or
unusual frame logic can construct `NeRDProblem(codec, get_state, reset, advance,
sample_inputs)` directly.

Device placement is also optional: collection follows the Newton state, training
follows the data, and an active distributed run uses its rank-local device.
Pass `device=...` only to override that placement.

Applications that already have trajectories use the same trainer:

```python
from physicsnemo.experimental.integrations.newton.nerd import NeRDDataset, train_nerd

data = NeRDDataset(states=states, inputs=inputs, codec=codec)
trained = train_nerd(data)
```

## Model choices

`dynamics_model="auto"` selects:

- `NeRDTransformer` for vector state, matching the causal Transformer used by
  the NeRD paper;
- `NeRDEntityTransformer` for entity state, with within-frame entity attention
  and causal temporal attention.

Both reuse PhysicsNeMo's attention and model infrastructure. The integration
directly adapts those models and PhysicsNeMo's `FullyConnected`; a ready
`torch.nn.Module` or callable receiving `NeRDModelSpec` supports another
architecture without guessing its constructor arguments.

```python
trained = fit_nerd(
    problem,
    num_trajectories=10_000,
    num_frames=100,
    dynamics_model="FullyConnected",
    model_kwargs={"layer_size": 192, "num_layers": 6},
)
```

The normal forward contract is deliberately small: preserve batch/time and
optional entity dimensions, then return the codec's relative-update shape.

## Deployment

`trained.rollout(...)` free-runs without allocating Newton buffers.
`trained.as_step_model(...)` returns a `NewtonStepModel` that reads and writes live Newton
state. One learned call advances one learned frame, so a replacement deployment
normally uses `substeps=1`.

```python
learned_env = NewtonEnv.from_model(
    model,
    step_model=trained.as_step_model(
        newton_model=model,
        input_from_step=input_from_step,
    ),
    step_mode="replace",
    collisions=False,
    dt=trained.frame_dt,
    substeps=1,
)
```

Passing the live Newton model lets PhysicsNeMo infer a compatible deployment
codec, including a different number of replicated worlds, and refresh dependent
body state after generalized-coordinate predictions. Custom codecs can be
passed explicitly with `state_codec=...`. Keep collision detection enabled when
the learned step or inputs callback consumes live contacts.

## Other workflows

| Goal | Entry point | Example |
| --- | --- | --- |
| Train from trajectories and Warp solver gradients | `differentiable_rollout`, `BPTTSurrogate` | [diffsim](../../../../examples/newton/diffsim) |
| Optimize when the solver is a black box | `optimize_design`, `DesignSurrogate` | [nozzle](../../../../examples/newton/nozzle) |
| Replace a solver with learned dynamics | `fit_nerd`, `TrainedNeRDModel.as_step_model` | [nerd](../../../../examples/newton/nerd) |

`trajectory_dataset` and `NewtonStepModel` are lower-level boundaries for custom
learning workflows that do not use the high-level NeRD trainer.

## Distributed execution

Every public workflow accepts an explicit device. Under an initialized process
group, NeRD automatically:

- assigns each rank a teacher-trajectory shard;
- computes normalization and active-channel statistics globally;
- divides the configured global batch across ranks; and
- trains with Distributed Data Parallel.

The same API and global configuration work from one GPU to a multi-node job:

```bash
uv run torchrun --standalone --nproc_per_node=<gpus_per_node> train.py
uv run torchrun --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> \
  --node_rank=<node_rank> --master_addr=<host> --master_port=<port> train.py
```

Use `resolve_device(args.device)` for rank-local Newton/model placement and
`is_main_process()` to guard one-off reports and checkpoints. Other workflows
remain normal per-process Python unless their documentation states otherwise.

Nothing imports Newton at module load time. Install the minimal runtime with the
CUDA backend matching the host, for example
`pip install "nvidia-physicsnemo[cu12,newton]"`. From a source checkout, use
`uv sync --extra cu12 --extra newton` to run the documented examples
and renderers. The `newton` extra includes Newton's MuJoCo solver runtime
without installing Newton's broader example suite.
