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

"""Target-conditioned PhysicsNeMo surrogate for Newton's differentiable ball.

Newton gives us gradients through the physics: rolling a scene out under a
differentiable solver yields not just a trajectory but ``d(loss)/d(parameters)``,
which a static dataset and plain PyTorch cannot. This example harvests those
gradients from Newton, trains a surrogate to reproduce them, and then optimizes a
launch velocity through the cheap surrogate.

The headline is broad BPTT proposal search. A fixed-target surrogate does not
generalize, so this model is conditioned on the requested target and trained on
a distribution of reachable targets. Once trained, it optimizes many launch
starts together through the full learned flight without a simulator in the loop.
Every reported proposal is then scored by a full Newton simulation. The example
measures held-out generalization directly: the real Newton miss after optimizing
each held-out target's launch, and the surrogate-vs-Newton gradient cosine.

The example only declares the physics-specific pieces (how to sample a launch and
a reachable target, the loss, the observation). PhysicsNeMo owns the rest, the
differentiable-rollout bridge and the surrogate training/optimization loop.

Run from the PhysicsNeMo repository root:
    uv run python examples/newton/diffsim/example_diffsim_ball_surrogate_bptt.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
import warp as wp
from newton.examples.diffsim.example_diffsim_ball import Example as BallScene
from newton.examples.diffsim.example_diffsim_ball import (
    loss_kernel,  # squared distance of the final particle position to a target
)

from physicsnemo.experimental.integrations.newton import (
    BPTTSurrogate,
    NewtonEnv,
    TeacherSample,
    collect_teacher_batch,
    differentiable_rollout,
    field_to_torch,
    is_main_process,
    load_example_scene,
    resolve_device,
)

# A feasible launch is the scene's nominal velocity plus Gaussian jitter, clipped
# to a range that still clears the wall and lands in front of it. Both the
# training launches and the launches whose final positions define reachable
# targets are drawn from this same distribution, so every target is achievable.
LAUNCH_MEAN = np.array([0.0, 5.0, -5.0], dtype=np.float32)
LAUNCH_STD = np.array([1.0, 2.0, 2.0], dtype=np.float32)
LAUNCH_Y_CLIP = (1.0, 9.0)
LAUNCH_Z_CLIP = (-8.0, 2.0)

# Shared optimization defaults, kept here so the three ball scripts (this example,
# analyze_diffsim_optimizers, render_diffsim_rollout) cannot silently drift apart.
# BPTT_LR is the surrogate proposal-search learning rate; NEWTON_REFINE_STEPS /
# NEWTON_REFINE_LR drive the full-Newton refinement.
BPTT_LR = 0.08
NEWTON_REFINE_STEPS = 19
NEWTON_REFINE_LR = 0.05


def observe_ball(state) -> torch.Tensor:
    """Observation = the ball's position and velocity (it has one particle)."""
    return torch.cat(
        (field_to_torch(state.particle_q)[0], field_to_torch(state.particle_qd)[0])
    )


def make_env(args: argparse.Namespace) -> NewtonEnv:
    """Build the differentiable ball scene and wrap it in a :class:`NewtonEnv`."""
    # resolve_device gives this rank's device under DistributedManager, else the arg.
    scene = load_example_scene(
        BallScene,
        device=str(resolve_device(args.newton_device)),
        substeps=args.substeps,
    )
    return NewtonEnv.from_scene(
        scene,
        observe=observe_ball,
        requires_grad=True,
        collide_on_reset=True,
        # Newton authors this differentiable plane contact once; preserving that
        # behavior keeps the benchmark's physics and timing directly comparable.
        collide_each_substep=False,
    )


def feasible_launch(rng: np.random.Generator) -> np.ndarray:
    """Draw one feasible launch velocity from the launch distribution."""
    v0 = LAUNCH_MEAN + rng.normal(0.0, LAUNCH_STD).astype(np.float32)
    v0[1] = np.clip(v0[1], *LAUNCH_Y_CLIP)
    v0[2] = np.clip(v0[2], *LAUNCH_Z_CLIP)
    return v0.astype(np.float32)


def feasible_sobol_launches(count: int, *, seed: int) -> np.ndarray:
    """Draw quasi-random starts from the same clipped launch distribution.

    The first row is always the nominal launch so every proposal portfolio
    retains the cold start. The remaining rows map a scrambled Sobol sequence
    through the standard-normal inverse CDF before applying the same clipping as
    :func:`feasible_launch`.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    engine = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=int(seed))
    unit = engine.draw(count).clamp_(1.0e-6, 1.0 - 1.0e-6)
    normal = torch.erfinv(2.0 * unit - 1.0) * np.sqrt(2.0)
    starts = LAUNCH_MEAN + normal.numpy().astype(np.float32) * LAUNCH_STD
    starts[:, 1] = np.clip(starts[:, 1], *LAUNCH_Y_CLIP)
    starts[:, 2] = np.clip(starts[:, 2], *LAUNCH_Z_CLIP)
    starts[0] = LAUNCH_MEAN
    return starts.astype(np.float32)


def ball_loss_fn(env: NewtonEnv, target: np.ndarray) -> Callable[[list[Any]], Any]:
    """Build the Warp scalar loss = squared distance of the final ball position to
    ``target``. This is the same physics objective the teacher harvests gradients
    of and Newton refinement optimizes, so the surrogate learns the real task."""
    target_vec = wp.vec3(*np.asarray(target, np.float32).tolist())

    def loss_fn(states):
        loss = wp.zeros(
            1, dtype=wp.float32, requires_grad=True, device=env.model.device
        )
        wp.launch(
            loss_kernel,
            dim=1,
            inputs=[states[-1].particle_q, target_vec, loss],
            device=env.model.device,
        )
        return loss

    return loss_fn


def newton_final_position(env: NewtonEnv, launch: np.ndarray, steps: int) -> np.ndarray:
    """Roll ``launch`` out in Newton (forward only) and return the final ball
    position. Used both to define reachable targets and to score the real miss of
    a surrogate-chosen launch."""
    env.reset(particle_qd=np.asarray(launch, np.float32).reshape(1, 3))
    final = field_to_torch(env.rollout(steps).final_state.particle_q)[0]
    return final.detach().cpu().numpy().astype(np.float32)


def reachable_target(
    env: NewtonEnv, rng: np.random.Generator, steps: int
) -> np.ndarray:
    """A reachable target is the real Newton final position of a feasible launch,
    so by construction some launch lands exactly there."""
    return newton_final_position(env, feasible_launch(rng), steps)


def teacher_batch(
    env: NewtonEnv,
    count: int,
    args: argparse.Namespace,
    *,
    seed: int,
):
    """Harvest ``count`` differentiable teacher rollouts for the target-conditioned
    surrogate.

    Each sample draws an INDEPENDENT feasible launch ``L`` and an INDEPENDENT
    reachable target ``T`` (the final position of a second feasible launch), then
    rolls ``L`` out under the solver with the loss measured against ``T`` and
    records the trajectory, the launch, the adjoint ``d(miss)/d(launch)``, and the
    scalar loss. Each sample carries its target as task data so filtering,
    slicing, and multi-start repetition keep it aligned with the trajectory.
    """
    rng = np.random.default_rng(seed)

    def sample(_index: int) -> TeacherSample:
        launch = feasible_launch(rng)
        target = reachable_target(env, rng, args.steps)
        env.reset(particle_qd=launch.reshape(1, 3))
        rollout = differentiable_rollout(
            env,
            steps=args.steps,
            loss_fn=ball_loss_fn(env, target),
            field="particle_qd",
        )
        # rollout.adjoint = d(miss-to-T) / d(launch), straight from the solver tape:
        # the per-target teacher signal a static dataset and plain PyTorch cannot give.
        return TeacherSample(
            states=rollout.observations,
            parameters=launch,
            adjoints=rollout.adjoint[0],
            loss=rollout.loss,
            task_data={"target": target},
        )

    return collect_teacher_batch(count, sample)


def surrogate_inputs(params: torch.Tensor, batch):
    """Build the ball state and target inputs seen by the surrogate."""
    target = batch.task_data["target"].to(params)
    start = batch.states[:, 0, :3].to(params)
    initial = torch.cat((start, params), dim=-1)
    return initial, target[:, None, :]


def surrogate_task_loss(
    pred: torch.Tensor, _params: torch.Tensor, batch
) -> torch.Tensor:
    """Squared final-position miss, matching the Newton teacher loss."""
    target = batch.task_data["target"].to(pred)
    return ((pred[:, -1, :3] - target) ** 2).sum(-1)


def build_surrogate(env: NewtonEnv, args: argparse.Namespace):
    """Build and train a target-conditioned ball surrogate.

    Returns ``(surrogate, train, held_out, fit, evaluation)`` so callers can
    reuse the trained surrogate, teacher batches, and fit/eval metrics.
    """
    train = teacher_batch(env, args.samples, args, seed=args.seed)
    held_out = teacher_batch(env, args.val_samples, args, seed=args.seed + 100_000)

    surrogate = BPTTSurrogate(
        state_dim=6,
        param_dim=3,
        input_dim=3,
        to_inputs=surrogate_inputs,
        task_loss=surrogate_task_loss,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        device=resolve_device(args.torch_device),
    )
    fit = surrogate.fit(train, epochs=args.epochs)
    evaluation = surrogate.evaluate(held_out)
    return surrogate, train, held_out, fit, evaluation


def single_target_batch(held_out, target: np.ndarray):
    """A 1-sample optimization batch for a held-out ``target``: a neutral starting
    launch and task target.

    It borrows the held-out batch's state/trajectory shape so the surrogate sees a
    well-formed initial-state slice; ``to_inputs`` only reads the launch *position*
    (state[:, 0, :3]) and the conditioned target, both of which we set here."""
    one = held_out.head(1)
    one.parameters = torch.as_tensor(LAUNCH_MEAN, dtype=torch.float32).reshape(1, 3)
    one.task_data["target"] = torch.as_tensor(target, dtype=torch.float32).reshape(1, 3)
    return one


def heldout_generalization(
    env: NewtonEnv,
    surrogate: BPTTSurrogate,
    held_out,
    args: argparse.Namespace,
):
    """Optimize a launch through the surrogate for K brand-new reachable targets
    NOT used in training, and score each by the REAL Newton miss plus the
    surrogate-vs-Newton gradient cosine at the starting launch.

    Returns ``(results, per_target)`` where ``results`` aggregates the mean real
    miss and mean/min cosine, and ``per_target`` is the per-target detail used by
    the scorecard."""
    # Brand-new targets, seeded apart from both train and held-out harvests.
    rng = np.random.default_rng(args.seed + 500_000)
    cosines: list[float] = []
    misses: list[float] = []
    per_target: list[dict] = []
    plans: list[dict] = []
    for k in range(args.heldout_targets):
        target = reachable_target(env, rng, args.steps)
        batch = single_target_batch(held_out, target)
        starts = feasible_sobol_launches(args.opt_samples, seed=args.seed + 600_000 + k)
        plan = surrogate.optimize_multistart(
            batch,
            starts=args.opt_samples,
            initial_params=starts,
            steps=args.opt_steps,
            lr=BPTT_LR,
            seed=args.seed + 600_000 + k,
        )
        best = np.asarray(plan["best_params"], np.float32).reshape(-1)

        # REAL miss = || Newton final position of the surrogate-chosen launch - T ||.
        final = newton_final_position(env, best, args.steps)
        miss = float(np.linalg.norm(final - target))

        # Surrogate-vs-Newton gradient cosine for this target at the start launch.
        cosine = target_gradient_cosine(
            env, surrogate, batch, LAUNCH_MEAN, target, args
        )
        cosines.append(cosine)
        misses.append(miss)
        plans.append(plan)
        per_target.append(
            {
                "index": k,
                "target": target.tolist(),
                "real_miss": miss,
                "gradient_cosine": cosine,
                "best_params": best.tolist(),
                "surrogate_initial_task_loss": float(plan["initial_task_loss"]),
                "surrogate_best_task_loss": float(plan["best_task_loss"]),
            }
        )

    results = {
        "heldout_targets": int(args.heldout_targets),
        "mean_real_miss": float(np.mean(misses)),
        "mean_cosine": float(np.mean(cosines)),
        "min_cosine": float(np.min(cosines)),
        "misses": misses,
        "cosines": cosines,
    }
    return results, per_target, plans


def target_gradient_cosine(
    env: NewtonEnv,
    surrogate: BPTTSurrogate,
    batch,
    launch: np.ndarray,
    target: np.ndarray,
    args: argparse.Namespace,
) -> float:
    """Cosine between the surrogate's task-loss gradient and Newton's adjoint, both
    w.r.t. the launch, evaluated for ``target`` at ``launch``.

    Newton's adjoint is harvested by a fresh differentiable rollout against
    ``target``; the surrogate gradient is taken through the frozen surrogate with
    the same conditioned target."""
    # Newton adjoint d(miss-to-target)/d(launch) at this launch.
    env.reset(particle_qd=np.asarray(launch, np.float32).reshape(1, 3))
    rollout = differentiable_rollout(
        env,
        steps=args.steps,
        loss_fn=ball_loss_fn(env, target),
        field="particle_qd",
    )
    newton_grad = rollout.adjoint[0].reshape(-1).float()

    # Surrogate gradient through the frozen network for the same launch and target.
    # ``batch`` is built by single_target_batch(held_out, target), so its conditioned
    # target already matches ``target`` (float32, shape (1, 3)); head(1).to(device)
    # carries it to the surrogate's device unchanged.
    one = batch.head(1).to(surrogate.device)
    params = (
        torch.as_tensor(launch, dtype=torch.float32)
        .reshape(1, 3)
        .to(surrogate.device)
        .requires_grad_(True)
    )
    pred = surrogate.rollout(params, one)
    task = surrogate_task_loss(pred, params, one).sum()
    surrogate_grad = torch.autograd.grad(task, params)[0].reshape(-1).float().cpu()
    cosine = torch.nn.functional.cosine_similarity(
        surrogate_grad, newton_grad.cpu(), dim=-1, eps=1.0e-8
    )
    return float(cosine)


def newton_loss_for_target(
    env: NewtonEnv, target: np.ndarray, args: argparse.Namespace
):
    """Forward-only Newton objective (squared miss to ``target``) for a launch,
    used to revalidate the surrogate's choice in Newton."""

    def loss(params: np.ndarray) -> float:
        final = newton_final_position(env, np.asarray(params, np.float32), args.steps)
        return float(((final - target) ** 2).sum())

    return loss


def run(args: argparse.Namespace) -> str:
    """Harvest target-conditioned teacher gradients, fit the surrogate, then show
    held-out-target generalization and write the scorecard."""
    torch.manual_seed(
        args.seed
    )  # reproducible surrogate init/optimizer -> stable figures
    env = make_env(args)

    surrogate, train, held_out, fit, evaluation = build_surrogate(env, args)

    # HELD-OUT GENERALIZATION (the headline): optimize launches for K brand-new
    # reachable targets and score the real Newton miss + gradient cosine on each.
    generalization, per_target, plans = heldout_generalization(
        env, surrogate, held_out, args
    )

    # Pick one held-out target to walk through the scorecard end-to-end: the
    # surrogate descent, the Newton revalidation, and (with the rest) the cosine.
    # The first fixed held-out target is the showcase; do not select it after
    # observing optimizer quality.
    showcase_index = 0
    showcase = per_target[showcase_index]
    showcase_target = np.asarray(showcase["target"], np.float32)
    showcase_plan = plans[showcase_index]
    validation = surrogate.validate_in_newton(
        showcase_plan, newton_loss_for_target(env, showcase_target, args)
    )

    report = _format_report(fit, evaluation, showcase_plan, validation)
    report = _append_generalization(report, generalization)
    if is_main_process():  # write outputs once under DistributedManager
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ball_surrogate_bptt_report.md").write_text(report, encoding="utf-8")
        png = out_dir / "diffsim_ball_scorecard.png"
        plot_report(
            surrogate.history,
            showcase_plan,
            validation,
            generalization,
            png,
        )
    return report


def _format_report(fit: dict, evaluate: dict, optimize: dict, validate: dict) -> str:
    """Render the ball example's training and validation metrics."""
    metrics = {
        **fit,
        **evaluate,
        "initial_task_loss": optimize["initial_task_loss"],
        "best_task_loss": optimize["best_task_loss"],
        "opt_steps": optimize["steps"],
        "opt_ms": optimize.get("opt_ms"),
        **validate,
    }

    def value(key: str) -> str:
        metric = metrics.get(key)
        if isinstance(metric, (int, float, np.floating)) and np.isfinite(metric):
            return f"{float(metric):.4g}"
        return "n/a"

    return (
        "# ball Newton diffsim surrogate (BPTT)\n\n"
        "| metric | value |\n| --- | ---: |\n"
        f"| train samples | {value('samples')} |\n"
        f"| horizon | {value('horizon')} |\n"
        f"| train rollout RMSE | {value('train_rollout_rmse')} |\n"
        f"| train adjoint cosine | {value('train_adjoint_cosine_mean')} |\n"
        f"| held-out rollout RMSE | {value('rollout_rmse')} |\n"
        f"| held-out adjoint cosine (mean/min) | {value('adjoint_cosine_mean')} / {value('adjoint_cosine_min')} |\n"
        f"| winning candidate's surrogate objective (initial -> best) | {value('initial_task_loss')} -> {value('best_task_loss')} |\n"
        f"| Newton squared-distance objective (initial -> surrogate-chosen) | {value('newton_initial_loss')} -> {value('newton_optimized_loss')} |\n"
        f"| Newton objective improved? | {metrics.get('newton_improved', 'n/a')} |\n"
        f"| amortized gradient-throughput ratio "
        f"(Newton teacher -> surrogate batch {value('surrogate_grad_batch_size')}) | "
        f"{value('gradient_eval_throughput_ratio')}x |\n"
        f"| optimization (no simulator in loop) | {value('opt_steps')} steps / {value('opt_ms')} ms |\n"
        f"| teacher ms / sample | {value('teacher_ms_per_sample')} |\n"
    )


def _append_generalization(report: str, generalization: dict) -> str:
    """Append the held-out-target generalization headline to the Markdown report."""
    return (
        report
        + "\n## Held-out target generalization\n\n"
        + "| metric | value |\n| --- | ---: |\n"
        + f"| held-out targets | {generalization['heldout_targets']} |\n"
        + f"| mean real Newton miss distance [m] | {generalization['mean_real_miss']:.4g} |\n"
        + f"| mean gradient cosine | {generalization['mean_cosine']:.4g} |\n"
        + f"| min gradient cosine | {generalization['min_cosine']:.4g} |\n"
    )


def plot_report(train_history, optimize, validate, generalization, path):
    """Scorecard for the target-conditioned ball surrogate.

    Panels: (a) surrogate training loss, (b) optimize-through-surrogate task-loss
    descent for one held-out target, (c) Newton revalidation for that target
    (initial vs surrogate-chosen real objective), (d) held-out gradient cosine
    mean/min across the K brand-new targets."""
    plt.switch_backend("Agg")
    green, blue, orange, slate = "#76b900", "#2b6cb0", "#dd6b20", "#4a5568"
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle(
        "Newton ball target-conditioned surrogate (held-out targets)",
        fontsize=14,
        fontweight="bold",
    )

    ax[0, 0].plot(
        [h["epoch"] for h in train_history],
        [h["loss"] for h in train_history],
        color=green,
        lw=2,
    )
    ax[0, 0].set(
        title="Surrogate training", xlabel="epoch", ylabel="loss", yscale="log"
    )

    opt = optimize.get("history", [])
    ax[0, 1].plot(
        [h["step"] for h in opt],
        [h["task_loss"] for h in opt],
        color=blue,
        lw=2,
        marker="o",
        ms=3,
    )
    ax[0, 1].set(
        title=(
            "Pointwise best BPTT candidate "
            f"({optimize.get('starts', 1)} starts, no simulator)"
        ),
        xlabel="step",
        ylabel="minimum terminal objective across starts",
    )

    bars = ax[1, 0].bar(
        ["Newton\ninitial", "Newton\nsurrogate-chosen"],
        [validate["newton_initial_loss"], validate["newton_optimized_loss"]],
        color=[slate, green],
    )
    ax[1, 0].bar_label(bars, fmt="%.3g")
    ax[1, 0].set(
        title="Revalidated in Newton (held-out target)",
        ylabel="squared-distance objective [m²]",
    )

    cos_mean = float(generalization["mean_cosine"])
    cos_min = float(generalization["min_cosine"])
    bars = ax[1, 1].bar(
        ["cosine\nmean", "cosine\nmin"],
        [cos_mean, cos_min],
        color=[green, orange],
    )
    ax[1, 1].bar_label(bars, fmt="%.3g")
    ax[1, 1].axhline(0.0, color=slate, lw=0.8)
    ax[1, 1].set(
        title=f"Held-out gradient alignment (across {generalization['heldout_targets']} targets)",
        ylabel="cosine similarity",
        ylim=(min(0.0, cos_min) - 0.08, 1.05),
    )

    for axis in ax.flat:
        axis.grid(alpha=0.4)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments. Defaults are the full-run config so a plain
    invocation reproduces the headline; pass smaller values for a smoke run."""
    parser = argparse.ArgumentParser(
        description="Newton differentiable-ball target-conditioned surrogate (BPTT)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "docs" / "img" / "newton",
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--val-samples", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--substeps", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--opt-steps", type=int, default=120)
    parser.add_argument("--opt-samples", type=int, default=64)
    parser.add_argument("--heldout-targets", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--newton-device", default="cpu")
    parser.add_argument("--torch-device", default="cpu")
    args = parser.parse_args()
    for flag, value in (
        ("--samples", args.samples),
        ("--val-samples", args.val_samples),
        ("--epochs", args.epochs),
        ("--steps", args.steps),
        ("--opt-steps", args.opt_steps),
        ("--opt-samples", args.opt_samples),
        ("--heldout-targets", args.heldout_targets),
    ):
        if value <= 0:
            parser.error(f"{flag} must be positive")
    return args


if __name__ == "__main__":
    print(run(parse_args()))
