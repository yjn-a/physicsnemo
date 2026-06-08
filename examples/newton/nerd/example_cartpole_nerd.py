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

"""Neural Robot Dynamics (NeRD) on a Newton cartpole.

NeRD learns the low-level forward-dynamics step of an articulated robot and runs
in place of the analytical solver. This example ports it onto Newton through
PhysicsNeMo: it harvests teacher transitions from the analytical Featherstone solver,
uses :func:`~physicsnemo.experimental.integrations.newton.fit_nerd` to train a model to
predict the per-step generalized-coordinate change, and deploys it as a
:class:`~physicsnemo.experimental.integrations.newton.NewtonStepModel`. One learned step advances one
complete 60 Hz frame; a :class:`~physicsnemo.experimental.integrations.newton.NewtonEnv`
replacement deployment therefore uses ``step_mode="replace"`` with ``substeps=1``.
Under ``torchrun``, the same fit call shards teacher harvesting and uses DDP.

The default :class:`~physicsnemo.experimental.models.nerd.NeRDTransformer` recreates the paper
architecture. ``--model fully-connected`` swaps in the standard PhysicsNeMo
:class:`~physicsnemo.models.mlp.FullyConnected` model through the same fit,
evaluation, checkpoint, and deployment workflow. Cartpole state is Markovian, so
this per-frame MLP is a useful compatible baseline even though it is not the
paper architecture.

The scene is the single-pole cartpole (a rail-mounted cart carrying a freely
rotating pole), the contact-free system the NeRD paper uses for its long-horizon
accuracy study. The headline is the free-running rollout: NeRD drives the cartpole
on its own (feeding its own predictions back), and the example reports how it
tracks the analytical solver from the same initial state using the paper's
temporally averaged passive-motion metric, alongside stability and one-step
prediction diagnostics.

The example declares only the physics-specific pieces (the scene, the random
initial-state and cart-force sampling). The cart force is this experiment's
inputs signal, not an integration requirement: the reusable fit API accepts
arbitrary inputs/control features or autonomous dynamics. The joint layout,
relative-delta prediction, teacher harvest, trainer, and learned-step deployment live in
:mod:`physicsnemo.experimental.integrations.newton`.

Run from the PhysicsNeMo repository root:
    uv run python \
        examples/newton/nerd/example_cartpole_nerd.py
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import newton
import numpy as np
import torch

from physicsnemo.distributed import DistributedManager
from physicsnemo.experimental.integrations.newton import (
    NeRDControlInput,
    NeRDProblem,
    NeRDTrainingConfig,
    NewtonEnv,
    field_to_torch,
    fit_nerd,
    is_main_process,
    resolve_device,
)
from physicsnemo.experimental.integrations.newton.nerd import NeRDJointStateCodec

# Reference values recorded for the Cartpole checkpoint released by the paper
# authors. This example does not load that external checkpoint:
# Published values: base = 0.0002 / 0.004 / 0.033 m and
# pole = 0.0004 / 0.013 / 0.075 rad.
# The scaled default is intentionally a much shorter training run.
CHECKPOINT_BASE_ERR = {100: 0.0002, 500: 0.0042, 1000: 0.0318}
CHECKPOINT_JOINT_ERR = {100: 0.0004, 500: 0.0149, 1000: 0.0761}

MODEL_LABELS = {
    "nerd-transformer": "NeRDTransformer scaled short run",
    "fully-connected": "PhysicsNeMo FullyConnected model-swap run",
}


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angular differences to ``[-pi, pi]``."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class CartpoleScene:
    """The reference NeRD single-pole cartpole on Newton Featherstone.

    The local URDF stores the masses and inertias realized by the original Warp
    1.8 collision-density import, rather than the inertial tags that importer
    ignored. The rail limits and unactuated continuous pole joint also match. The
    analytical teacher is Featherstone with five substeps and one mass-matrix
    update per 60 Hz frame, matching the original NeRD Cartpole setup.
    """

    def __init__(self, num_worlds: int, device: str) -> None:
        self.fps = 60
        self.dt = 1.0 / self.fps
        self.substeps = 5
        self.sim_dt = self.dt / self.substeps
        self.num_worlds = num_worlds

        cartpole = newton.ModelBuilder()
        cartpole.default_joint_cfg.armature = 0.01
        cartpole.default_joint_cfg.limit_ke = 1.0e4
        cartpole.default_joint_cfg.limit_kd = 1.0e1
        cartpole.add_urdf(
            str(Path(__file__).resolve().parent / "assets" / "cartpole_nerd.urdf"),
            floating=False,
            enable_self_collisions=False,
            collapse_fixed_joints=True,
        )

        builder = newton.ModelBuilder()
        builder.replicate(cartpole, num_worlds, spacing=(0.0, 2.0, 0.0))
        self.model = builder.finalize(device=device)
        self.solver = newton.solvers.SolverFeatherstone(
            self.model, update_mass_matrix_interval=self.substeps
        )
        # Contact-free system: no collision pipeline.
        self.contacts = None


def sample_init(cart_band: float = 1.0, velocity: float = 1.0):
    """Sampler of random initial states, matching the NeRD reference ranges: the
    cart uniform in ``[-cart_band, cart_band]`` (inside the rail), the pole angle
    uniform over a full turn, and both joint velocities uniform in
    ``[-velocity, velocity]``."""

    def sampler(
        rng: np.random.Generator, world_count: int, layout
    ) -> tuple[np.ndarray, np.ndarray]:
        q = np.zeros((world_count, layout.dof_q), dtype=np.float32)
        q[:, 0] = rng.uniform(-cart_band, cart_band, world_count)
        q[:, 1] = rng.uniform(-np.pi, np.pi, world_count)
        qd = rng.uniform(-velocity, velocity, (world_count, layout.dof_qd)).astype(
            np.float32
        )
        return q, qd

    return sampler


def sample_force(scale: float):
    """Sampler of random per-frame cart forces (the pole is unactuated), uniform
    in ``[-scale, scale]`` N, matching the reference white-noise actuation. The
    cart rides a prismatic (translational) joint, so its generalized force is a
    linear force in newtons rather than a torque."""

    def sampler(
        rng: np.random.Generator, world_count: int, frame: int, layout
    ) -> np.ndarray:
        f = np.zeros((world_count, layout.dof_qd), dtype=np.float32)
        f[:, 0] = rng.uniform(-scale, scale, world_count)
        return f

    return sampler


def _config(args: argparse.Namespace) -> NeRDTrainingConfig:
    return NeRDTrainingConfig(
        context_frames=args.context_frames,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
    )


def model_selection(args: argparse.Namespace) -> tuple[str, dict]:
    """Return a PhysicsNeMo registry model and architecture-only arguments."""
    if args.model == "fully-connected":
        return "FullyConnected", dict(
            layer_size=args.n_embd,
            num_layers=args.n_layer,
            activation_fn="silu",
            skip_connections=True,
        )
    return "NeRDTransformer", dict(
        block_size=max(32, args.context_frames),
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
    )


def artifact_stem(args: argparse.Namespace) -> str:
    """Return the output stem for the selected model."""
    if args.model == "nerd-transformer":
        return "cartpole_nerd"
    return f"cartpole_{args.model.replace('-', '_')}_nerd"


def _eval_init(layout, seed: int, cart_band: float, velocity: float):
    """Held-out passive releases from the same randomized state range as NeRD."""
    q, qd = sample_init(cart_band, velocity)(
        np.random.default_rng(seed), layout.world_count, layout
    )
    return torch.from_numpy(q), torch.from_numpy(qd)


def cartpole_problem(
    scene: CartpoleScene,
    *,
    cart_band: float = 1.0,
    init_velocity: float = 1.0,
    force_scale: float = 1500.0,
    fixed_init: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> NeRDProblem:
    """Declare only the Cartpole-specific reset and force policy."""
    codec = NeRDJointStateCodec(scene.model, robot_centric=False)
    control_input = NeRDControlInput(
        "joint_f",
        per_world_shape=(codec.layout.dof_qd,),
    )
    env = NewtonEnv.from_model(
        scene.model,
        solver=scene.solver,
        dt=scene.sim_dt,
        substeps=scene.substeps,
        collisions=False,
    )

    def reset(environment: NewtonEnv, rng: np.random.Generator) -> None:
        if fixed_init is None:
            q, qd = sample_init(cart_band, init_velocity)(
                rng, codec.batch_size, codec.layout
            )
        else:
            q, qd = fixed_init
        q_target = field_to_torch(environment.state.joint_q)
        qd_target = field_to_torch(environment.state.joint_qd)
        q_target.copy_(torch.as_tensor(q, device=q_target.device).reshape(-1))
        qd_target.copy_(torch.as_tensor(qd, device=qd_target.device).reshape(-1))

    def sample_inputs(
        rng: np.random.Generator, batch_size: int, frame: int
    ) -> np.ndarray:
        if fixed_init is not None:
            return np.zeros((batch_size, codec.layout.dof_qd), dtype=np.float32)
        return sample_force(force_scale)(rng, batch_size, frame, codec.layout)

    return NeRDProblem.from_env(
        env,
        state_codec=codec,
        randomize=reset,
        sample_inputs=sample_inputs,
        apply_inputs=control_input.apply,
        name="Cartpole",
    )


@dataclass
class CartpoleEvaluation:
    """Paper-style passive-motion diagnostics for the generic NeRD workflow."""

    horizons: tuple[int, ...]
    free_running_base_err: dict[int, float]
    free_running_joint_err: dict[int, float]
    teacher_forced_base_err: float
    teacher_forced_joint_err: float
    jerk_ratio: float
    max_cart: float
    max_pole_speed: float
    finite_fraction: float
    teacher_step_ms: float
    nerd_step_ms: float
    overlay: dict[str, np.ndarray]

    @property
    def speedup(self) -> float:
        """Return the analytical-to-learned step-time ratio."""
        return self.teacher_step_ms / max(self.nerd_step_ms, 1.0e-9)


def _sync(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize(device)


def _cartpole_error(
    prediction: torch.Tensor, truth: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    base = (prediction[..., 0] - truth[..., 0]).abs()
    joint = _wrap_angle(prediction[..., 1] - truth[..., 1]).abs()
    return base, joint


def _jerk(q: torch.Tensor) -> float:
    d1 = _wrap_angle(q[:, 1:, 1] - q[:, :-1, 1])
    d2 = d1[:, 1:] - d1[:, :-1]
    d3 = d2[:, 1:] - d2[:, :-1]
    return float(torch.sqrt(d3.square().mean()))


def evaluate_cartpole(
    trained,
    scene: CartpoleScene,
    *,
    init_q: torch.Tensor,
    init_qd: torch.Tensor,
    horizons: tuple[int, ...],
    device: str,
) -> CartpoleEvaluation:
    """Evaluate the paper metric without a Cartpole-specific library API."""
    torch_device = torch.device(device)
    problem = cartpole_problem(scene, fixed_init=(init_q, init_qd))
    inputs = torch.zeros(
        problem.batch_size,
        max(horizons),
        problem.codec.layout.dof_qd,
        device=torch_device,
    )
    warmup_frames = min(3, max(horizons))

    # Untimed teacher warmup so the timed loop excludes the analytical solver's
    # one-time setup cost. The fixed init makes reset deterministic, so this does
    # not affect the trajectory the timed loop records.
    problem.reset(np.random.default_rng(0))
    for frame in range(warmup_frames):
        problem.advance(inputs[:, frame], frame)
    _sync(torch_device)

    problem.reset(np.random.default_rng(0))
    states = [problem.codec.read(problem.get_state()).to(torch_device)]
    _sync(torch_device)
    start = time.perf_counter()
    for frame in range(max(horizons)):
        problem.advance(inputs[:, frame], frame)
        states.append(problem.codec.read(problem.get_state()).to(torch_device))
    _sync(torch_device)
    teacher_step_ms = (time.perf_counter() - start) * 1000.0 / max(horizons)
    teacher = torch.stack(states, dim=1)

    # Untimed NeRD warmup so the per-step latency excludes the one-time eager
    # model build / device move and CUDA initialization.
    with torch.inference_mode():
        trained.rollout(teacher[:, 0], inputs[:, :warmup_frames], device=device)
    _sync(torch_device)
    start = time.perf_counter()
    prediction = trained.rollout(teacher[:, 0], inputs, device=device)
    _sync(torch_device)
    nerd_step_ms = (time.perf_counter() - start) * 1000.0 / max(horizons)
    layout = problem.codec.layout
    teacher_q = teacher[..., : layout.dof_q]
    prediction_q = prediction[..., : layout.dof_q]
    finite = torch.isfinite(prediction).flatten(start_dim=2).all(dim=2)
    finite_fraction = float(finite.all(dim=1).float().mean())

    free_base, free_joint = {}, {}
    for horizon in horizons:
        base, joint = _cartpole_error(
            prediction_q[:, 1 : horizon + 1], teacher_q[:, 1 : horizon + 1]
        )
        free_base[horizon] = float(base.mean())
        free_joint[horizon] = float(joint.mean())

    h = trained.config.context_frames
    tf_base, tf_joint = [], []
    for frame in range(h - 1, teacher.shape[1] - 1):
        next_state = trained.predict_next(
            teacher[:, frame - h + 1 : frame + 1],
            inputs[:, frame - h + 1 : frame + 1],
            device=device,
        )
        base, joint = _cartpole_error(
            next_state[..., : layout.dof_q], teacher_q[:, frame + 1]
        )
        tf_base.append(base.mean())
        tf_joint.append(joint.mean())

    per_world = _wrap_angle(prediction_q[..., 1] - teacher_q[..., 1]).abs().mean(dim=1)
    representative = int(torch.argsort(per_world)[len(per_world) // 2])
    return CartpoleEvaluation(
        horizons=horizons,
        free_running_base_err=free_base,
        free_running_joint_err=free_joint,
        teacher_forced_base_err=float(torch.stack(tf_base).mean()),
        teacher_forced_joint_err=float(torch.stack(tf_joint).mean()),
        jerk_ratio=_jerk(prediction_q) / max(_jerk(teacher_q), 1.0e-9),
        max_cart=float(prediction_q[..., 0].abs().max()),
        max_pole_speed=float(prediction[..., layout.dof_q + 1].abs().max()),
        finite_fraction=finite_fraction,
        teacher_step_ms=teacher_step_ms,
        nerd_step_ms=nerd_step_ms,
        overlay={
            "teacher_q": teacher_q[representative].cpu().numpy(),
            "nerd_q": prediction_q[representative].detach().cpu().numpy(),
        },
    )


def format_report(
    name: str, evaluation: CartpoleEvaluation, config: NeRDTrainingConfig, history: dict
) -> str:
    """Render the Cartpole paper metric and generic workflow metadata."""
    rows = [
        ("model", history.get("model_class", "unknown")),
        ("training trajectories", f"{history.get('trajectory_count', 0):,}"),
        ("optimizer updates", f"{history.get('optimizer_updates', 0):,}"),
        ("history window (frames)", str(config.context_frames)),
        (
            "teacher-forced one-step base / pole error (m / rad)",
            f"{evaluation.teacher_forced_base_err:.4f} / {evaluation.teacher_forced_joint_err:.4f}",
        ),
        ("finite passive rollouts", f"{evaluation.finite_fraction * 100:.0f}%"),
        ("analytical teacher step (ms)", f"{evaluation.teacher_step_ms:.3f}"),
        ("NeRD step (ms)", f"{evaluation.nerd_step_ms:.3f}"),
        ("per-step speedup", f"{evaluation.speedup:.1f}x"),
    ]
    rows.extend(
        (
            f"time-averaged free-running error over {horizon} steps (m / rad)",
            f"{evaluation.free_running_base_err[horizon]:.4f} / "
            f"{evaluation.free_running_joint_err[horizon]:.4f}",
        )
        for horizon in evaluation.horizons
    )
    table = "\n".join(f"| {label} | {value} |" for label, value in rows)
    return (
        f"## {name}: NeRD learned dynamics\n\n"
        "The model is trained and deployed through the representation-generic "
        "`fit_nerd` workflow, then evaluated free-running from frame zero.\n\n"
        f"| metric | value |\n| --- | ---: |\n{table}\n"
    )


def run(args: argparse.Namespace) -> str:
    """Harvest teacher transitions, train the NeRD model, and report its
    free-running accuracy and stability against the analytical solver."""
    DistributedManager.initialize()
    device = str(resolve_device(args.device))
    torch.manual_seed(args.seed)

    scene = CartpoleScene(args.num_worlds, device)
    dynamics_model, model_kwargs = model_selection(args)

    log = (lambda message: print(message)) if args.verbose else (lambda message: None)
    problem = cartpole_problem(
        scene,
        cart_band=args.cart_band,
        init_velocity=args.init_velocity,
        force_scale=args.force_scale,
    )
    nerd = fit_nerd(
        problem,
        num_trajectories=args.num_trajectories,
        steps=args.steps,
        config=_config(args),
        dynamics_model=dynamics_model,
        model_kwargs=model_kwargs,
        max_abs_state=1.0e5,
        device=device,
        seed=args.seed,
        log=log,
    )
    if not is_main_process():
        return ""

    # Free-running evaluation from held-out states sampled from the same
    # reference distribution used by the NeRD passive-motion experiment.
    layout = nerd.codec.layout
    init_q, init_qd = _eval_init(
        layout, args.seed + 1000, args.cart_band, args.init_velocity
    )
    evaluation = evaluate_cartpole(
        nerd,
        scene,
        init_q=init_q,
        init_qd=init_qd,
        horizons=tuple(args.horizons),
        device=device,
    )

    label = MODEL_LABELS[args.model]
    report = format_report(f"cartpole {label}", evaluation, nerd.config, nerd.metadata)
    if is_main_process():
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = artifact_stem(args)
        (out_dir / f"{stem}_report.md").write_text(report, encoding="utf-8")
        png = out_dir / f"{stem}.png"
        plot_report(nerd.metadata, evaluation, scene.dt, png, label)
    return report


def plot_report(history, evaluation, dt, path, model_label) -> None:
    """Four-panel scorecard for the NeRD cartpole learned dynamics model.

    Panels: (a) training loss, (b) free-running tracking error vs horizon with the
    paper authors' released checkpoint as a reference, (c) a free-running
    pole-angle overlay of NeRD against the analytical solver, (d) the matching
    cart-position overlay."""
    plt.switch_backend("Agg")
    green, blue, slate = "#76b900", "#2b6cb0", "#4a5568"
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle(
        f"Newton cartpole NeRD workflow: {model_label}",
        fontsize=14,
        fontweight="bold",
    )

    # (a) training loss
    curve = history.get("train_curve", [])
    ax[0, 0].plot(range(1, len(curve) + 1), curve, color=green)
    ax[0, 0].set_xlabel("epoch")
    ax[0, 0].set_ylabel("train MSE (normalized delta)")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_title("(a) NeRD training loss")

    # (b) Time-averaged free-running tracking error vs horizon, with the released
    # checkpoint evaluated in this integration shown for context.
    horizons = sorted(evaluation.free_running_base_err)
    ax[0, 1].plot(
        horizons,
        [evaluation.free_running_base_err[h] for h in horizons],
        "o-",
        color=green,
        label=f"{model_label}: base (m)",
    )
    ax[0, 1].plot(
        horizons,
        [evaluation.free_running_joint_err[h] for h in horizons],
        "o-",
        color=blue,
        label=f"{model_label}: pole (rad)",
    )
    checkpoint_h = [h for h in horizons if h in CHECKPOINT_JOINT_ERR]
    if checkpoint_h:
        ax[0, 1].plot(
            checkpoint_h,
            [CHECKPOINT_BASE_ERR[h] for h in checkpoint_h],
            "+:",
            color=green,
            alpha=0.6,
            label="paper authors' released checkpoint: base",
        )
        ax[0, 1].plot(
            checkpoint_h,
            [CHECKPOINT_JOINT_ERR[h] for h in checkpoint_h],
            "x--",
            color=slate,
            alpha=0.6,
            label="paper authors' released checkpoint: pole",
        )
    ax[0, 1].set_xlabel("free-running horizon (steps)")
    ax[0, 1].set_ylabel("time-averaged tracking error")
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title(f"(b) run vs checkpoint (jerk {evaluation.jerk_ratio:.2f}x)")
    ax[0, 1].legend(fontsize=8)

    # (c, d) free-running overlays for a representative world. Show the early
    # window where the learned and analytical rollouts are most comparable; the
    # nonlinear swing slowly drifts in phase afterwards (the budget caveat above).
    window = min(150, evaluation.overlay["teacher_q"].shape[0])
    teacher = evaluation.overlay["teacher_q"][:window]
    nerd = evaluation.overlay["nerd_q"][:window]
    t = np.arange(window) * dt

    ax[1, 0].plot(t, teacher[:, 1], color=slate, label="analytical solver")
    ax[1, 0].plot(t, nerd[:, 1], "--", color=green, label=model_label)
    ax[1, 0].set_xlabel("time (s)")
    ax[1, 0].set_ylabel("pole angle (rad)")
    ax[1, 0].set_title("(c) free-running pole angle")
    ax[1, 0].legend(fontsize=8)

    # (d) free-running cart-position overlay with the analytical rail limits.
    ax[1, 1].plot(t, teacher[:, 0], color=slate, label="analytical solver")
    ax[1, 1].plot(t, nerd[:, 0], "--", color=green, label=model_label)
    ax[1, 1].axhline(4.0, color="0.7", ls=":", lw=0.8)
    ax[1, 1].axhline(-4.0, color="0.7", ls=":", lw=0.8)
    ax[1, 1].set_xlabel("time (s)")
    ax[1, 1].set_ylabel("cart position (m)")
    ax[1, 1].set_title("(d) free-running cart position")
    ax[1, 1].legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _apply_smoke(args: argparse.Namespace) -> argparse.Namespace:
    """Shrink everything for a fast end-to-end check."""
    args.num_worlds = 64
    args.num_trajectories = 64
    args.steps = 40
    args.epochs = 3
    args.steps_per_epoch = 20
    args.n_layer = 2
    args.n_head = 4
    args.n_embd = 32
    args.horizons = [20, 40]
    return args


def _apply_paper(args: argparse.Namespace) -> argparse.Namespace:
    """Apply the paper data scale and Cartpole training/evaluation budget."""
    args.num_worlds = 2048
    args.num_trajectories = 10_000
    args.steps = 100
    args.cart_band = 1.0
    args.init_velocity = 1.0
    args.force_scale = 1500.0
    args.epochs = 1000
    args.steps_per_epoch = 5000
    args.batch_size = 512
    args.context_frames = 10
    args.n_layer = 6
    args.n_head = 12
    args.n_embd = 192
    args.horizons = [100, 500, 1000]
    return args


def parse_args() -> argparse.Namespace:
    """Parse command-line options and apply the selected run preset."""
    parser = argparse.ArgumentParser(
        description="NeRD learned dynamics on a Newton cartpole"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "cartpole_nerd",
    )
    parser.add_argument(
        "--num-worlds",
        type=int,
        default=2048,
        help="Newton worlds per distributed rank",
    )
    parser.add_argument(
        "--num-trajectories",
        type=int,
        default=10_000,
        help="global teacher trajectory count, divided across ranks",
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--cart-band", type=float, default=1.0)
    parser.add_argument("--init-velocity", type=float, default=1.0)
    parser.add_argument(
        "--force-scale",
        "--torque-scale",
        dest="force_scale",
        type=float,
        default=1500.0,
        help="cart prismatic-joint force scale in newtons (--torque-scale is a "
        "deprecated alias)",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument(
        "--steps-per-epoch",
        "--iters-per-epoch",
        dest="steps_per_epoch",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="global optimizer batch size, divided across distributed ranks",
    )
    parser.add_argument("--context-frames", type=int, default=10)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=12)
    parser.add_argument("--n-embd", type=int, default=192)
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_LABELS),
        default="nerd-transformer",
        help="sequence model trained by the shared NeRD workflow",
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        help="Newton/model device; defaults to the active rank or PyTorch default",
    )
    parser.add_argument("--verbose", action="store_true")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--smoke", action="store_true", help="tiny end-to-end check")
    preset.add_argument(
        "--paper",
        action="store_true",
        help="use the paper's data scale and full optimization budget",
    )
    args = parser.parse_args()
    if args.paper:
        return _apply_paper(args)
    return _apply_smoke(args) if args.smoke else args


if __name__ == "__main__":
    result = run(parse_args())
    if result:
        print(result)
