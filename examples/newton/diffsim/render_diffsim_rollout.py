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

"""Render the ball diffsim rollout as a GIF from the actual Newton viewer.

This writes the viewer frame used in the diffsim README: the ball thrown over a
wall toward a HELD-OUT target box under the safeguarded BPTT/Newton launch, with its
flight trajectory drawn as a polyline and the target marked. The clip is trimmed
to the ball's closest approach so it reaches the goal instead of cutting off
early or drifting past it (the frictionless ball never settles).

The target is held out from training: the surrogate is target-conditioned and was
fit on a distribution of reachable targets, so it proposes a launch for a brand
new target without a solver in its BPTT loop. Newton then refines both the cold
and BPTT starts and keeps the better real result. The surrogate is a GRADIENT
surrogate, not a forward world-model, so this renders the real Newton physics.

The camera is derived analytically (look-at -> pitch/yaw for a Z-up scene) to
frame the whole trajectory together with the target. GIFs are assembled with PIL
because imageio is not in the Newton venv.

Run (point PYTHONPATH at a Newton checkout):
    PYTHONPATH=/path/to/newton python examples/newton/diffsim/render_diffsim_rollout.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import example_diffsim_ball_surrogate_bptt as ball_mod
import newton.viewer
import numpy as np
import torch
import warp as wp
from PIL import Image

from physicsnemo.experimental.integrations.newton import (
    field_to_torch,
    optimize_field_in_newton_multistart,
)


def look_at(pos, target, fov=45.0):
    """Pitch/yaw (degrees) so a Z-up camera at ``pos`` looks at ``target``.

    Inverts ``Camera.get_front`` for the Z-up branch:
        front = (cos(yaw)cos(pitch), sin(yaw)cos(pitch), sin(pitch))
    so pitch = asin(front_z), yaw = atan2(front_y, front_x).
    """
    front = np.asarray(target, np.float64) - np.asarray(pos, np.float64)
    front /= max(np.linalg.norm(front), 1e-9)
    pitch = math.degrees(math.asin(float(np.clip(front[2], -1.0, 1.0))))
    yaw = math.degrees(math.atan2(float(front[1]), float(front[0])))
    return pitch, yaw


def frame_from_bbox(lo, hi, *, azim, elev, fov=45.0, margin=1.3):
    """Camera position + pitch/yaw that frames the bbox from ``azim``/``elev``."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    a, e = math.radians(azim), math.radians(elev)
    front = np.array(
        [math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]
    )
    dist = (0.5 * max(diag, 1e-3)) / math.tan(math.radians(0.5 * fov)) * margin
    pos = center - front * dist
    pitch, yaw = look_at(pos, center, fov)
    return wp.vec3(*pos.tolist()), pitch, yaw


def _build_ball(args):
    """Train the target-conditioned ball surrogate, pick one held-out target, then
    run a safeguarded cold/BPTT Newton refinement portfolio.

    Returns the env, the safeguarded launch plan, and the held-out target. The
    target is not used in training: the surrogate is conditioned on the target
    and fit on a distribution of reachable targets, so optimizing a launch for
    this brand new target costs no solver rollouts inside the BPTT loop. Newton
    fully refines both the nominal cold start and the BPTT proposal and renders
    the better real-physics branch.
    """
    torch.manual_seed(args.seed)
    env = ball_mod.make_env(args)
    surrogate, _train, held_out, _fit, _evaluation = ball_mod.build_surrogate(env, args)

    # A brand-new reachable target, seeded apart from the train/held-out harvests so
    # it is genuinely held out from training.
    rng = np.random.default_rng(args.seed + 500_000)
    target = ball_mod.reachable_target(env, rng, args.horizon)

    # Surrogate-optimize the launch for this target (no simulator in the loop), then
    # fully refine both the cold and BPTT starts and keep the better real branch.
    batch = ball_mod.single_target_batch(held_out, target)
    proposal = surrogate.optimize_multistart(
        batch,
        starts=args.opt_samples,
        steps=args.opt_steps,
        lr=0.08,
        seed=args.seed + 600_000,
    )
    plan = optimize_field_in_newton_multistart(
        env,
        loss_fn=ball_mod.ball_loss_fn(env, target),
        field="particle_qd",
        initials=np.stack(
            (
                ball_mod.LAUNCH_MEAN,
                np.asarray(proposal["best_params"], np.float32).reshape(-1),
            )
        ),
        optimization_steps=20,
        lr=0.05,
        rollout_steps=args.horizon,
    )
    return env, plan, np.asarray(target, np.float32)


def _viewer(width, height):
    return newton.viewer.ViewerGL(width=width, height=height, headless=True)


def _log_target(viewer, target, color=(0.95, 0.2, 0.55)):
    viewer.log_shapes(
        "/target",
        newton.GeoType.BOX,
        (0.12, 0.12, 0.12),
        wp.array(
            [wp.transform(tuple(float(x) for x in target), wp.quat_identity())],
            dtype=wp.transform,
        ),
        wp.array([wp.vec3(*color)], dtype=wp.vec3),
    )


def _log_trajectory(viewer, points, color=(0.1, 0.85, 0.3)):
    """Growing trajectory trail. ``log_lines`` only draws a thin screen-space line,
    so the path is drawn as a dense trail of small spheres, which reads clearly."""
    if not points:
        return
    arr = np.asarray(points, np.float32)
    viewer.log_points(
        "/trajectory",
        wp.array(arr, dtype=wp.vec3),
        radii=0.05,
        colors=wp.array([wp.vec3(*color)] * len(arr), dtype=wp.vec3),
    )


def _subject_track(states, frame_idx):
    """Per-frame ball position (the single particle, read as the per-particle mean)."""
    return np.array(
        [
            field_to_torch(states[i].particle_q).mean(0).detach().cpu().numpy()
            for i in frame_idx
        ]
    )


def render_newton_gif(
    env, states, target, path, *, args, stride=None, trim_to_target=False, hold_frames=0
):
    """Frames of the real Newton rollout, annotated with the ball's trajectory
    polyline and the target marker.

    ``trim_to_target`` ends the clip at the ball's closest approach to the target
    (plus a short pad) so the GIF reaches the goal instead of cutting off early or
    drifting past it. ``hold_frames`` repeats the final frame so the arrival reads
    clearly. The camera is fixed to frame the whole trajectory together with the
    target so both stay in view.
    """
    if stride is None:
        # keep_states returns one state per substep; sample one frame per sim frame.
        stride = max(1, getattr(env, "substeps", 1))
    frame_idx = list(range(0, len(states), stride))
    track = _subject_track(states, frame_idx)
    if trim_to_target:
        # End exactly at the closest approach so the held final frame shows the ball
        # AT the target. The frictionless ball bounces away immediately after, so
        # padding past this point would show it already flying off the target.
        dist = np.linalg.norm(track - np.asarray(target, np.float32), axis=1)
        end = int(dist.argmin())
        frame_idx, track = frame_idx[: end + 1], track[: end + 1]

    viewer = _viewer(args.width, args.height)
    viewer.set_model(env.model)
    viewer.show_particles = True
    # frame the whole trajectory together with the target so both stay in view
    pts = np.vstack([track, np.asarray(target, np.float32)[None]])
    span = np.maximum(pts.max(0) - pts.min(0), 0.3)
    lo, hi = pts.min(0) - 0.22 * span, pts.max(0) + 0.22 * span
    viewer.set_camera(*frame_from_bbox(lo, hi, azim=args.azim, elev=args.elev))

    frames, accum = [], []
    for k, i in enumerate(frame_idx):
        accum.append(tuple(track[k]))
        viewer.begin_frame(i * env.dt)
        viewer.log_state(states[i])
        _log_trajectory(viewer, accum)
        _log_target(viewer, target)
        viewer.end_frame()
        frames.append(Image.fromarray(viewer.get_frame().numpy()))
    frames.extend([frames[-1]] * hold_frames)
    _save_gif(frames, path, args.fps)
    return frames


def _save_gif(frames, path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = int(1000.0 / max(1, fps))
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=duration, loop=0
    )


def run(args):
    """Render and save the optimized held-out-target Newton rollout."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env, plan, target = _build_ball(args)
    env.reset(particle_qd=np.asarray(plan["best_params"], np.float32).reshape(1, 3))
    # Roll out generously and let trim_to_target end the clip at the ball's closest
    # approach: the frictionless ball never settles, it bounces and drifts away, so a
    # fixed horizon would either stop mid-flight or sail past the target.
    states = env.rollout(max(args.horizon + 84, 120), keep_states=True).states
    if states is None:
        raise RuntimeError("render rollout did not retain Newton states")
    render_newton_gif(
        env,
        states,
        target,
        out_dir / "diffsim_ball_frame.gif",
        args=args,
        trim_to_target=True,
        hold_frames=16,
    )
    return str(out_dir)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the differentiable-ball renderer."""
    p = argparse.ArgumentParser(description="Render the Newton ball diffsim rollout")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "docs" / "img" / "newton",
    )
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--azim", type=float, default=55.0)
    p.add_argument("--elev", type=float, default=-18.0)
    # Match the scorecard config so the target-conditioned surrogate generalizes
    # to the held-out target and supplies a useful BPTT proposal. The safeguarded
    # Newton portfolio renders the better refined real-physics branch.
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--val-samples", type=int, default=32)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--horizon", type=int, default=36)
    p.add_argument("--substeps", type=int, default=None)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--opt-samples", type=int, default=64)
    p.add_argument("--opt-steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--newton-device", default="cpu")
    p.add_argument("--torch-device", default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    print(run(parse_args()))
