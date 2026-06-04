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

"""Render true Newton VBD beside the NeRD cable model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import newton
import newton.viewer
import numpy as np
import warp as wp
from newton.examples.contacts.example_contacts_rj45_plug import (
    PLUG_Y_OFFSET,
)
from newton.examples.contacts.example_contacts_rj45_plug import (
    Example as RJ45Scene,
)
from PIL import Image, ImageDraw, ImageFont

from physicsnemo.experimental.integrations.newton import (
    NewtonStepModel,
    TrainedNeRDModel,
    resolve_device,
)


def make_scene(viewer: newton.viewer.ViewerGL) -> RJ45Scene:
    """Build the RJ45 scene on the supplied headless viewer."""
    viewer.gizmo_is_using = True
    scene = RJ45Scene(viewer)
    return scene


def _smoothstep(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def _command(
    insertion_distance: float, frame: int, frames: int, previous: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    phase = frame / max(frames - 1, 1)
    delta = np.asarray(
        (0.0, insertion_distance * _smoothstep(min(phase * 1.25, 1.0)), 0.0),
        dtype=np.float32,
    )
    return delta, np.concatenate((delta, delta - previous))


def _set_target(scene: RJ45Scene, delta: np.ndarray) -> None:
    rest = np.asarray(scene._rest_pos, dtype=np.float32)
    scene.gizmo_tf[:] = wp.transform(
        wp.vec3(*(rest + delta).tolist()), wp.quat_identity()
    )


def _seat_error_mm(scene: RJ45Scene) -> float:
    seated = np.asarray(scene._rest_pos, dtype=np.float32).copy()
    seated[1] -= PLUG_Y_OFFSET
    plug = scene.state_0.body_q.numpy()[scene._plug_body, :3]
    return float(np.linalg.norm(plug - seated) * 1000.0)


def render_vbd(
    scene: RJ45Scene,
    viewer: newton.viewer.ViewerGL,
    frames: int,
    insertion_distance: float,
) -> tuple[list[np.ndarray], list[float], list[float]]:
    """Render the full VBD teacher."""
    images, times, seat_errors = [], [], []
    previous = np.zeros(3, dtype=np.float32)
    for frame in range(frames):
        delta, _ = _command(insertion_distance, frame, frames, previous)
        previous = delta
        _set_target(scene, delta)
        start = time.perf_counter()
        scene.step()
        wp.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
        scene.render()
        images.append(viewer.get_frame().numpy().copy())
        seat_errors.append(_seat_error_mm(scene))
    return images, times, seat_errors


def render_nerd(
    scene: RJ45Scene,
    viewer: newton.viewer.ViewerGL,
    nerd: NewtonStepModel,
    frames: int,
    insertion_distance: float,
) -> tuple[list[np.ndarray], list[float], list[float]]:
    """Render NeRD rigid-body fully autoregressively after one shared teacher frame."""
    images, times, seat_errors = [], [], []
    previous = np.zeros(3, dtype=np.float32)

    # The saved dataset begins after one VBD step, so share that initial frame.
    delta, _ = _command(insertion_distance, 0, frames, previous)
    previous = delta
    _set_target(scene, delta)
    start = time.perf_counter()
    scene.step()
    wp.synchronize()
    times.append((time.perf_counter() - start) * 1000.0)
    scene.render()
    images.append(viewer.get_frame().numpy().copy())
    seat_errors.append(_seat_error_mm(scene))
    nerd.reset()

    for frame in range(1, frames):
        delta, command = _command(insertion_distance, frame, frames, previous)
        previous = delta
        _set_target(scene, delta)
        start = time.perf_counter()
        nerd(
            scene.state_0,
            scene.state_0,
            command,
            scene.contacts,
            scene.frame_dt,
        )
        wp.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
        scene.sim_time += scene.frame_dt
        scene.render()
        images.append(viewer.get_frame().numpy().copy())
        seat_errors.append(_seat_error_mm(scene))
    return images, times, seat_errors


def _overlay(frame: np.ndarray, title: str, lines: list[str]) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    draw.rectangle((0, 0, image.width, 66), fill=(8, 10, 14, 205))
    draw.text((8, 7), title, fill=(118, 185, 0, 255), font=font)
    for index, line in enumerate(lines):
        draw.text((8, 22 + index * 13), line, fill=(220, 236, 255, 255), font=font)
    return np.asarray(image)


def save_comparison(
    vbd_frames: list[np.ndarray],
    nerd_frames: list[np.ndarray],
    vbd_ms: list[float],
    nerd_ms: list[float],
    vbd_seat_errors: list[float],
    nerd_seat_errors: list[float],
    path: Path,
    fps: int,
) -> None:
    """Compose the two rollouts and save the comparison GIF."""
    images: list[Image.Image] = []
    for index, (vbd_frame, nerd_frame) in enumerate(zip(vbd_frames, nerd_frames)):
        teacher_median = float(np.median(vbd_ms[: index + 1]))
        nerd_median = float(np.median(nerd_ms[: index + 1]))
        left = _overlay(
            vbd_frame,
            "Newton VBD teacher",
            [
                f"median {teacher_median:.2f} ms",
                f"seat error {vbd_seat_errors[index]:.2f} mm",
            ],
        )
        right = _overlay(
            nerd_frame,
            "NeRD rigid-body trained checkpoint",
            [
                f"median {nerd_median:.2f} ms",
                f"speedup {teacher_median / max(nerd_median, 1.0e-9):.1f}x",
                f"seat error {nerd_seat_errors[index]:.2f} mm",
            ],
        )
        images.append(Image.fromarray(np.concatenate((left, right), axis=1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / max(fps, 1)),
        loop=0,
    )


def parse_args() -> argparse.Namespace:
    """Parse renderer options."""
    parser = argparse.ArgumentParser(description="Render VBD vs NeRD rigid-body")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).parent / "outputs" / "rj45_nerd" / "rj45_nerd_model.pt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parents[3]
        / "docs"
        / "img"
        / "newton"
        / "rj45_vbd_vs_nerd.gif",
    )
    parser.add_argument("--frames", type=int, default=320)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--insertion-distance", type=float, default=0.031)
    parser.add_argument(
        "--device",
        help="Newton/model device; defaults to the active rank or PyTorch default",
    )
    return parser.parse_args()


def main() -> None:
    """Load the trained NeRD checkpoint and render the side-by-side comparison."""
    args = parse_args()
    device = str(resolve_device(args.device))
    wp.set_device(device)
    trained = TrainedNeRDModel.load(args.checkpoint, device=device)

    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, headless=True)
    try:
        vbd_scene = make_scene(viewer)
        vbd_frames, vbd_ms, vbd_seat_errors = render_vbd(
            vbd_scene, viewer, args.frames, args.insertion_distance
        )
        nerd_scene = make_scene(viewer)
        nerd = trained.as_step_model(
            newton_model=nerd_scene.model,
            device=device,
            input_from_step=lambda state, control, contacts, dt: control,
        )
        nerd_frames, nerd_ms, nerd_seat_errors = render_nerd(
            nerd_scene, viewer, nerd, args.frames, args.insertion_distance
        )
    finally:
        viewer.close()
    save_comparison(
        vbd_frames,
        nerd_frames,
        vbd_ms,
        nerd_ms,
        vbd_seat_errors,
        nerd_seat_errors,
        args.out,
        args.fps,
    )
    print(
        f"{args.out}\n"
        f"final seat error: VBD={vbd_seat_errors[-1]:.3f} mm, "
        f"NeRD rigid-body={nerd_seat_errors[-1]:.3f} mm"
    )


if __name__ == "__main__":
    main()
