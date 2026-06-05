<!-- markdownlint-disable MD003 MD022 MD032 MD033 -->
# BPTT surrogate design with a differentiable Newton ball

This example shows when backpropagation through time (BPTT) is useful in a
physics-design loop. A ball must be launched over a wall toward a requested
target. Newton supplies trusted trajectories and Warp-autodiff derivatives of
the implemented discrete rollout.
PhysicsNeMo trains a target-conditioned dynamics surrogate, unrolls it through
the complete flight, and backpropagates the terminal miss through every learned
time step to the launch velocity.

The trained surrogate can optimize many launch basins together as one Torch
batch before spending another real Newton rollout. The benchmark shows the
practical payoff: BPTT-generated proposals followed by a short Newton polish beat
both Newton baselines on all fixed long-range held-out targets at the same
refinement depth. A safeguarded portfolio retains the cold branch, so the public
result cannot regress when a learned proposal is unhelpful.

![BPTT ball design benchmark](../../../docs/img/newton/diffsim_ball_bptt_benchmark.png)

## The physics and design problem

The state at frame $t$ is the ball position and velocity:

$$
s_t = [p_t, v_t] \in \mathbb{R}^{6}.
$$

The design variable is the initial launch velocity:

$$
u = v_0 \in \mathbb{R}^{3}.
$$

For a requested target $g \in \mathbb{R}^{3}$, the objective is the squared
terminal miss after $H=36$ frames:

$$
\mathcal{L}(u, g) = \lVert p_H(u) - g \rVert_2^2.
$$

The wall and contact make the global design landscape difficult from some
initial launches. Newton can differentiate its real solver and locally refine a
launch very effectively, but a fixed solver budget may not be enough to move a
cold start into the right launch basin.

Every target used for training or evaluation is reachable by construction: it
is the real Newton endpoint of another feasible launch. The evaluation targets
use a seed independent of training and validation.

## What BPTT does

The surrogate is a residual dynamics model conditioned on the requested target:

$$
\hat{s}_{t+1} = \hat{s}_t + f_\theta(\hat{s}_t, g).
$$

It is unrolled for the full flight:

$$
\hat{s}_0 \rightarrow \hat{s}_1 \rightarrow \cdots \rightarrow \hat{s}_H,
\qquad
\hat{\mathcal{L}}(u,g)=\lVert \hat{p}_H-g\rVert_2^2.
$$

BPTT differentiates the terminal objective through every learned step:

$$
\begin{aligned}
\frac{\partial \hat{\mathcal{L}}}{\partial u}
&=
\frac{\partial \hat{\mathcal{L}}}{\partial \hat{s}_H}
\left(
\prod_{t=0}^{H-1}
\frac{\partial \hat{s}_{t+1}}{\partial \hat{s}_t}
\right)
\frac{\partial \hat{s}_0}{\partial u}.
\end{aligned}
$$

That gradient is inexpensive because the unrolled model is a normal
PhysicsNeMo/PyTorch module. `BPTTSurrogate.optimize_multistart(...)` therefore
optimizes 64 diverse launch starts together in one batch, using no Newton solver
rollout inside the proposal search.

Newton still defines truth. The surrogate is trained from Newton trajectories
and Newton adjoints, and every reported launch is scored by the real Newton
physics.

## Training signal

For each teacher sample, the example:

1. Draws a feasible launch $u$ and an independent reachable target $g$.
2. Runs `differentiable_rollout(...)` through Newton.
3. Records the full trajectory and Newton's adjoint
   $\partial\mathcal{L}/\partial u$.
4. Trains the surrogate to match both the state rollout and the design gradient.

Conceptually, the training loss is:

$$
\begin{aligned}
\mathcal{L}_{train}
&=
\mathcal{L}_{state}
+ \lambda_{task}\mathcal{L}_{task}
+ \lambda_{grad}\mathcal{L}_{gradient\ alignment}.
\end{aligned}
$$

Gradient alignment matters here: the surrogate is not only asked to predict a
plausible trajectory; it must provide a useful BPTT direction for optimizing the
launch.

The main example writes a scorecard containing surrogate training, multi-start
BPTT descent, real Newton revalidation, and held-out gradient alignment:

![Ball target-conditioned surrogate scorecard](../../../docs/img/newton/diffsim_ball_scorecard.png)

With the default full run, BPTT reduces the surrogate terminal loss from 0.435
to $2.55\times10^{-6}$. Real Newton revalidation improves from 0.826 to
0.013, and the held-out surrogate/Newton gradient cosine is 0.968 mean.

## Safeguarded BPTT benchmark

The benchmark uses eight fixed long-range held-out targets chosen before any
optimizer runs. "Long-range" is defined geometrically: the target must be at
least 1 m from the nominal launch endpoint. This selects the regime where
initialization is a real design problem without selecting targets from optimizer
results. The first fixed target is used for detailed curves.

Each branch receives the same number of differentiable Newton refinement
rollouts. Proposal branches additionally use four cheaper forward-only Newton
rollouts to screen candidate launches:

| Method | Proposal and refinement strategy |
| --- | --- |
| Newton cold start | Refine the nominal launch for the full solver budget. |
| Newton multi-start | Screen four unoptimized Sobol starts, then refine the best real candidate. |
| BPTT branch | Optimize 64 Sobol starts through the surrogate, screen the best four in Newton, then refine the best real candidate. |
| Safeguarded BPTT + Newton | Return the better real-physics result from the cold and BPTT branches. |

The Newton multi-start baseline uses the same feasible launch distribution,
screening structure, and refinement depth as the BPTT branch. The only extra
capability given to BPTT is cheap optimization and ranking through the frozen
surrogate before Newton is called. The safeguarded result cannot be worse than
cold Newton by construction: `optimize_field_in_newton_multistart(...)` fully
refines `[cold_start, bptt_proposal]` and returns the lower real objective. Serial
execution spends both branches, and reports that cost, while the branch results
remain visible so the value of BPTT is not hidden by the fallback.

![Safeguarded BPTT and Newton comparison](../../../docs/img/newton/diffsim_ball_safeguarded_bptt.png)

The generated benchmark report records how often the BPTT branch itself wins,
along with the guaranteed non-regression of the safeguarded result.

With the default full run:

| Method | Mean real Newton miss | Result |
| --- | ---: | ---: |
| Newton cold start | 0.870 | reference |
| Newton multi-start | 0.522 | solver-only proposal baseline |
| BPTT branch | **0.0331** | **8/8** |
| Safeguarded BPTT + Newton | **0.0331** | **8/8, never worse by construction** |

Every branch receives 20 differentiable Newton refinement rollouts. The proposal
branches additionally spend four forward-only screens. The safeguard spends 40
tape rollouts when the independent cold and BPTT branches run serially.

### Speed and solver cost

The speed figure reports measured latency from the same benchmark run:

+ One surrogate design gradient versus one differentiable Newton tape rollout.
+ The measured batched BPTT proposal-search time for 64 starts and 120 gradient
  steps versus an explicitly labeled serial Newton-tape estimate for the same
  number of start-step pairs.
+ The real-solver work for one cold branch, one BPTT branch, and the safeguarded
  two-branch portfolio.

The serial Newton proposal-search value is an estimate based on measured mean
tape-rollout latency. The BPTT proposal-search time is measured end to end. The
values below come from the checked-in recorded run; regenerate them on the
target hardware before comparing systems:

| Measurement | Value |
| --- | ---: |
| Newton tape rollout | 137 ms |
| Surrogate gradient per candidate | 0.451 ms |
| Per-gradient speedup | **304.5x** |
| Batched BPTT proposal search, 64 starts x 120 steps | 3.67 s |
| Estimated serial Newton tape search for the same start-step pairs | 1,054 s |
| Estimated proposal-search speedup | **286.9x** |

![Measured BPTT speedups and safeguard cost](../../../docs/img/newton/diffsim_ball_speedup.png)

This is the useful division of labor:

+ BPTT performs broad, batched, inexpensive search through a learned long-horizon
  model.
+ Newton screens and polishes the small number of proposals using real physics.
+ The safeguard preserves the cold-Newton result whenever a surrogate proposal is
  unhelpful.
+ The branch comparison measures whether BPTT found better basins, not whether
  one method was simply allowed more solver calls.

## PhysicsNeMo integration

The file declares only the problem-specific pieces: the ball observation, target
loss, launch distribution, and target conditioning. PhysicsNeMo provides the
reusable integration:

+ `NewtonEnv` for headless reset, step, and rollout lifecycle.
+ `field_to_torch(...)` for zero-copy Warp-to-Torch state access.
+ `differentiable_rollout(...)` for Newton trajectories and solver adjoints.
+ `collect_teacher_batch(...)` for teacher-data collection.
+ `BPTTSurrogate` for gradient-matched training and full-horizon optimization.
+ `BPTTSurrogate.optimize_multistart(...)` for batched BPTT proposal search.
+ `optimize_field_in_newton(...)` for real-physics adjoint refinement.
+ `optimize_field_in_newton_multistart(...)` for safeguarded proposal portfolios.

The same public APIs can be reused for a different Newton scene by replacing the
observation, design field, conditioning, and physical objective.

## Run the example

Point `PYTHONPATH` at a Newton checkout, then run from the PhysicsNeMo repository
root:

```bash
PYTHONPATH=/path/to/newton uv run python \
    examples/newton/diffsim/example_diffsim_ball_surrogate_bptt.py \
    --newton-device cuda --torch-device cuda
```

Run the safeguarded BPTT benchmark and generate the three result figures:

```bash
PYTHONPATH=/path/to/newton uv run python \
    examples/newton/diffsim/analyze_diffsim_optimizers.py \
    --newton-device cuda --torch-device cuda
```

Render the real Newton rollout GIF:

```bash
PYTHONPATH=/path/to/newton uv run python \
    examples/newton/diffsim/render_diffsim_rollout.py \
    --newton-device cuda --torch-device cuda
```

A small smoke run is useful for checking the installation, but it is not expected
to reproduce the trained BPTT results:

```bash
PYTHONPATH=/path/to/newton uv run python \
    examples/newton/diffsim/analyze_diffsim_optimizers.py \
    --samples 8 --val-samples 4 --epochs 20 --horizon 8 \
    --hidden-dim 32 --depth 2 --benchmark-targets 2 \
    --surrogate-starts 4 --surrogate-steps 20 --screened-candidates 2 \
    --refine-steps 3 --min-nominal-miss 0.3 \
    --newton-device cuda --torch-device cuda
```

Outputs are written under `examples/newton/diffsim/outputs/ball/` and copied to
`docs/img/newton/`.

## Real Newton rollout

The animation renders the actual Newton scene, not the surrogate rollout. The
target was not used for training; BPTT proposes the launch and Newton refines and
executes it.

![Newton rollout of the ball reaching a held-out target](../../../docs/img/newton/diffsim_ball_frame.gif)

## References

+ [Newton](https://github.com/newton-physics/newton), the GPU-accelerated physics
  engine built on Warp
+ [PhysicsNeMo Newton integration API](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/physicsnemo.experimental.integrations.newton.html)
+ [Warp](https://github.com/NVIDIA/warp), Newton's differentiable kernel
  framework
