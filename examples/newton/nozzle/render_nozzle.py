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

"""Render the Newton MPM nozzle scene: geometry + particle jet, headless.

Companion render script for the nozzle inverse-design example. It builds the
nozzle surface-of-revolution mesh together with the MPM particle jet in a single
Newton model and renders them with the headless GL viewer. Because the nozzle is
an ``add_shape_mesh`` shape and the floor is a box, ``viewer.log_state`` draws
the geometry and the particles together every frame with no extra log calls.

Three views:

* ``--view single``      one design (the optimized best by default): nozzle
                         surface plus the draining jet (N1).
* ``--view worlds``      several designs simulated side by side, the batched
                         worlds laid out in a row (N2).
* ``--view before-after`` the bootstrap design next to the optimized best in a
                         two-world render, labeled (N3).

Designs are read from ``outputs/nozzle/pareto_data.npz`` when present (written by
the example under ``--save-pareto-data``); otherwise the script falls back to a
mid design and a spread so it runs standalone.

Run (point PYTHONPATH at a Newton checkout, GPU recommended):
    PYTHONPATH=/path/to/physicsnemo python render_nozzle.py --view single
"""

from __future__ import annotations

import argparse
import colorsys
import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp
from nozzle_scene import (
    DesignBounds,
    SimulationOptions,
    build_multi_world_model,
    build_nozzle_mesh,
    design_to_profile,
    emit_messy_input_particles,
    make_mpm_solver,
    unit_to_design,
)
from PIL import Image, ImageDraw, ImageFont

NOZZLE_COLOR = (0.46, 0.72, 0.0)
NOZZLE_ROUGHNESS = 0.45
NOZZLE_METALLIC = 0.15
MESH_HALF_R = 0.0815  # nozzle inlet radius + wall, from the design bounds
VERIFIED_MID_CAMERA = (
    "center=[0,0,0.393] diag=0.450 -> pos=[-0.491,-0.701,0.739] pitch=-22 yaw=55"
)


def frame_camera(
    viewer: newton.viewer.ViewerGL,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    azim: float = 55.0,
    elev: float = -22.0,
    fov: float = 45.0,
    margin: float = 1.7,
) -> None:
    """Aim the GL camera at the bbox center from (azim, elev), fit to ``fov``.

    Derives the look-at analytically. The Z-up ``Camera.get_front`` builds the
    view direction as ``front = (cos(yaw)cos(pitch), sin(yaw)cos(pitch),
    sin(pitch))`` in degrees, so for a desired direction ``f`` (from camera
    toward target) we invert it exactly: ``pitch = asin(f_z)``,
    ``yaw = atan2(f_y, f_x)``. This round-trips to 4 dp. ``set_camera`` must be
    called AFTER ``set_model`` because ``set_model`` rebuilds the camera.
    """
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    el, az = np.radians(elev), np.radians(azim)
    front = np.array(
        [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)],
        dtype=np.float64,
    )
    front /= np.linalg.norm(front)
    dist = (0.5 * diag) / np.tan(np.radians(0.5 * fov)) * margin
    pos = center - front * dist
    pitch = float(np.degrees(np.arcsin(np.clip(front[2], -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(front[1], front[0])))
    viewer.set_camera(wp.vec3(*pos.astype(np.float32)), pitch, yaw)


def scene_bbox(
    model: newton.Model,
    particle_q: np.ndarray,
    offsets: np.ndarray,
    opts: SimulationOptions,
) -> tuple[np.ndarray, np.ndarray]:
    """Combined mesh + particle bbox, padded downward to the drain/floor zone.

    The jet drains during the rollout, so pad ``z_min`` down to the floor so the
    falling stream stays framed across the whole sequence.
    """
    off = np.asarray(offsets, dtype=np.float64)
    lo_x = float(off[:, 0].min()) - MESH_HALF_R
    hi_x = float(off[:, 0].max()) + MESH_HALF_R
    pq = np.asarray(particle_q, dtype=np.float64)
    finite = pq[np.isfinite(pq).all(axis=1)]
    p_hi_z = float(finite[:, 2].max()) if finite.size else opts.z_offset + opts.height
    lo = np.array([lo_x, -MESH_HALF_R, -opts.floor_thickness], dtype=np.float64)
    hi = np.array(
        [hi_x, MESH_HALF_R, max(p_hi_z, opts.z_offset + opts.height)], dtype=np.float64
    )
    return lo, hi


def draw_labels(frame: np.ndarray, labels: list[tuple[float, str]]) -> np.ndarray:
    """Stamp left-anchored captions at fractional x positions (PIL, no imageio)."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    for frac_x, text in labels:
        x = int(frac_x * image.width)
        draw.rectangle((x, 6, x + 8 + 7 * len(text), 24), fill=(8, 10, 14, 180))
        draw.text((x + 4, 8), text, fill=(220, 236, 255, 255), font=font)
    return np.asarray(image)


def load_designs(args: argparse.Namespace, bounds: DesignBounds) -> dict:
    """Return {'best', 'bootstrap', 'spread'} designs from the npz or a fallback."""
    npz = Path(args.pareto_data)
    if npz.exists():
        data = np.load(npz)
        units = data["units"]
        scores = data["scores"]
        boot = int(data["bootstrap"]) if "bootstrap" in data else len(units)
        best_i = int(np.nanargmin(scores))
        boot_i = int(np.nanargmin(scores[:boot])) if boot > 0 else 0
        best = unit_to_design(units[best_i], bounds)
        bootstrap = unit_to_design(units[boot_i], bounds)
        # A spread for the worlds view: evenly spaced by score rank.
        order = np.argsort(np.nan_to_num(scores, nan=1e9))
        pick = order[np.linspace(0, len(order) - 1, args.num_worlds).astype(int)]
        spread = np.stack([unit_to_design(units[i], bounds) for i in pick], axis=0)
        return {"best": best, "bootstrap": bootstrap, "spread": spread}
    # Fallback: a mid design plus a Sobol-like spread so the script runs alone.
    print(f"[render_nozzle] {npz} not found; using fallback synthetic designs.")
    grid = np.linspace(0.2, 0.8, args.num_worlds, dtype=np.float32)
    spread = np.stack(
        [unit_to_design(np.full(6, g, np.float32), bounds) for g in grid], axis=0
    )
    return {
        "best": unit_to_design(np.full(6, 0.5, np.float32), bounds),
        "bootstrap": unit_to_design(np.full(6, 0.2, np.float32), bounds),
        "spread": spread,
    }


def render_designs(
    designs: np.ndarray,
    opts: SimulationOptions,
    args: argparse.Namespace,
    labels: list[tuple[float, str]] | None,
    out_path: Path,
) -> Path:
    """Build a model for ``designs`` (one world each), step MPM, write a GIF."""
    designs = np.atleast_2d(np.asarray(designs, dtype=np.float32))
    model, offsets = build_multi_world_model(designs, opts)
    solver = make_mpm_solver(model, opts)
    s0, s1 = model.state(), model.state()

    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, headless=True)
    viewer.set_model(model)
    # Color the nozzle shapes for contrast against the particles.
    viewer.show_particles = True
    lo0, hi0 = scene_bbox(model, s0.particle_q.numpy(), offsets, opts)
    frame_camera(viewer, lo0, hi0, azim=args.azim, elev=args.elev, margin=args.margin)

    sim_dt = 1.0 / (opts.fps * opts.substeps)
    n_frames = max(1, int(opts.sim_time * opts.fps))
    stride = max(1, n_frames // args.max_frames)
    frames: list[Image.Image] = []
    ema_lo, ema_hi = lo0.copy(), hi0.copy()
    t = 0.0
    for f in range(n_frames):
        for _ in range(opts.substeps):
            solver.step(s0, s1, None, None, sim_dt)
            s0, s1 = s1, s0
        t += 1.0 / opts.fps
        if f % stride:
            continue
        lo, hi = scene_bbox(model, s0.particle_q.numpy(), offsets, opts)
        ema_lo = 0.85 * ema_lo + 0.15 * lo  # low-pass so the camera does not jitter
        ema_hi = 0.85 * ema_hi + 0.15 * hi
        frame_camera(
            viewer, ema_lo, ema_hi, azim=args.azim, elev=args.elev, margin=args.margin
        )
        viewer.begin_frame(t)
        viewer.log_state(s0)
        viewer.end_frame()
        rgb = viewer.get_frame().numpy()  # (H, W, 3) uint8, top-left origin
        if labels:
            rgb = draw_labels(rgb, labels)
        frames.append(Image.fromarray(rgb))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise RuntimeError("no frames captured")
    # Probe: bail loudly if the first frame is essentially empty (camera miss).
    arr0 = np.asarray(frames[0])
    if arr0.std() < 1.0:
        print(
            "[render_nozzle] WARNING: first frame is nearly uniform; check the camera."
        )
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000.0 / args.gif_fps),
        loop=0,
        optimize=False,
    )
    print(f"[render_nozzle] wrote {out_path} ({len(frames)} frames)")
    return out_path


def palette(n: int) -> list[tuple[float, float, float]]:
    """``n`` visually distinct nozzle colors (evenly spaced hues)."""
    return [colorsys.hsv_to_rgb(i / max(n, 1), 0.62, 0.95) for i in range(n)]


def grid_offsets(n: int, spacing: float) -> tuple[np.ndarray, int, int]:
    """Centered ``rows x cols`` grid of world origins in the X-Y plane."""
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    idx = np.arange(n)
    off = np.zeros((n, 3), dtype=np.float32)
    off[:, 0] = (idx % cols).astype(np.float32) * spacing
    off[:, 1] = (idx // cols).astype(np.float32) * spacing
    off[:, 0] -= 0.5 * (cols - 1) * spacing
    off[:, 1] -= 0.5 * (rows - 1) * spacing
    return off, cols, rows


def _wp_mesh(verts: np.ndarray, indices: np.ndarray) -> tuple[wp.array, wp.array]:
    """Pack (verts, triangle indices) into the warp arrays ``log_mesh`` expects."""
    pts = wp.array(np.ascontiguousarray(verts, dtype=np.float32), dtype=wp.vec3)
    tri = wp.array(
        np.ascontiguousarray(indices, dtype=np.int32).reshape(-1), dtype=wp.int32
    )
    return pts, tri


def _ground_quad(lo: np.ndarray, hi: np.ndarray, z: float) -> tuple[wp.array, wp.array]:
    """A single flat quad (two triangles) covering ``[lo, hi]`` at height ``z``."""
    v = np.array(
        [[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]],
        dtype=np.float32,
    )
    return _wp_mesh(v, np.array([0, 1, 2, 0, 2, 3], dtype=np.int32))


def render_manual(
    designs: np.ndarray,
    opts: SimulationOptions,
    args: argparse.Namespace,
    out_path: Path,
    *,
    offsets: np.ndarray,
    colors: list[tuple[float, float, float]],
    labels: list[tuple[float, str]] | None = None,
    azim: float = 90.0,
    elev: float = -34.0,
    margin: float = 1.2,
) -> Path:
    """Render several nozzle worlds, drawing each nozzle and the jet explicitly.

    The default multi-world ``log_state`` path misplaces the static nozzle mesh
    shapes (a viewer artifact, the simulation itself is correct). Here every
    nozzle mesh is drawn at its own world offset with its own color via
    ``log_mesh`` and the particles are drawn from the live state via
    ``log_points``, both in world coordinates, so geometry and jet always align.
    """
    designs = np.atleast_2d(np.asarray(designs, dtype=np.float32))
    n = designs.shape[0]
    model, off = build_multi_world_model(designs, opts, offsets=offsets)
    solver = make_mpm_solver(model, opts)
    s0, s1 = model.state(), model.state()

    # Per-world nozzle meshes, vertices pre-translated into world space.
    meshes = []
    for i in range(n):
        verts, indices = build_nozzle_mesh(
            design_to_profile(designs[i]), opts.height, opts.z_offset
        )
        meshes.append(_wp_mesh(np.asarray(verts, np.float32) + off[i], indices))
    radius = float(
        emit_messy_input_particles(
            opts.z_offset + opts.height,
            opts.voxel_size,
            opts.density,
            seed=opts.particle_seed,
        )[3]
    )

    lo = np.array(
        [
            off[:, 0].min() - MESH_HALF_R,
            off[:, 1].min() - MESH_HALF_R,
            -opts.floor_thickness,
        ],
        dtype=np.float64,
    )
    hi = np.array(
        [
            off[:, 0].max() + MESH_HALF_R,
            off[:, 1].max() + MESH_HALF_R,
            opts.z_offset + opts.height,
        ],
        dtype=np.float64,
    )
    pad = 0.06
    ground = _ground_quad(
        lo - [pad, pad, 0.0], hi + [pad, pad, 0.0], -opts.floor_thickness
    )

    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, headless=True)
    viewer.set_model(
        model
    )  # sets the Z-up camera convention; we draw geometry ourselves
    frame_camera(viewer, lo, hi, azim=azim, elev=elev, margin=margin)

    sim_dt = 1.0 / (opts.fps * opts.substeps)
    n_frames = max(1, int(opts.sim_time * opts.fps))
    stride = max(1, n_frames // args.max_frames)
    sand = (0.86, 0.74, 0.45)
    frames: list[Image.Image] = []
    t = 0.0
    for f in range(n_frames):
        for _ in range(opts.substeps):
            solver.step(s0, s1, None, None, sim_dt)
            s0, s1 = s1, s0
        t += 1.0 / opts.fps
        if f % stride:
            continue
        pq = s0.particle_q.numpy()
        pq = pq[np.isfinite(pq).all(axis=1)]
        pts = wp.array(np.ascontiguousarray(pq, np.float32), dtype=wp.vec3)
        # log_points wants a per-point color array (the GL backend calls .numpy()).
        pt_colors = wp.array(
            np.tile(np.asarray(sand, np.float32), (pq.shape[0], 1)), dtype=wp.vec3
        )
        viewer.begin_frame(t)
        viewer.log_mesh("/ground", ground[0], ground[1], color=(0.32, 0.55, 0.78))
        for i in range(n):
            viewer.log_mesh(f"/nozzle_{i}", meshes[i][0], meshes[i][1], color=colors[i])
        viewer.log_points("/jet", pts, radii=radius, colors=pt_colors)
        viewer.end_frame()
        rgb = viewer.get_frame().numpy()
        if rgb.shape[-1] != 3:
            rgb = rgb[..., :3]
        if labels:
            rgb = draw_labels(np.ascontiguousarray(rgb), labels)
        frames.append(Image.fromarray(rgb))
    viewer.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise RuntimeError("no frames captured")
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000.0 / args.gif_fps),
        loop=0,
        optimize=False,
    )
    print(f"[render_nozzle] wrote {out_path} ({len(frames)} frames, {n} worlds)")
    return out_path


def make_options(args: argparse.Namespace) -> SimulationOptions:
    """Build nozzle simulation options from command-line arguments."""
    return SimulationOptions(
        sim_time=args.sim_time,
        fps=args.fps,
        substeps=args.substeps,
        max_iterations=args.max_iterations,
        voxel_size=args.voxel_size,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the nozzle renderer."""
    p = argparse.ArgumentParser(
        description="Render the Newton MPM nozzle scene (geometry + jet)"
    )
    p.add_argument(
        "--view", choices=("single", "worlds", "before-after"), default="single"
    )
    here = Path(__file__).parent
    p.add_argument(
        "--pareto-data",
        type=Path,
        default=here / "outputs" / "nozzle" / "pareto_data.npz",
    )
    p.add_argument(
        "--img-dir", type=Path, default=here.parents[2] / "docs" / "img" / "newton"
    )
    p.add_argument(
        "--num-worlds", type=int, default=81, help="designs in the --view worlds grid"
    )
    p.add_argument(
        "--grid-spacing",
        type=float,
        default=0.30,
        help="world spacing in the worlds grid",
    )
    p.add_argument("--width", type=int, default=1000)
    p.add_argument("--height", type=int, default=760)
    p.add_argument("--azim", type=float, default=55.0)
    p.add_argument("--elev", type=float, default=-22.0)
    p.add_argument("--margin", type=float, default=1.7)
    p.add_argument("--max-frames", type=int, default=80)
    p.add_argument("--gif-fps", type=float, default=24.0)
    p.add_argument("--sim-time", type=float, default=1.25)
    p.add_argument("--fps", type=float, default=90.0)
    p.add_argument("--substeps", type=int, default=6)
    p.add_argument("--max-iterations", type=int, default=220)
    p.add_argument("--voxel-size", type=float, default=0.012)
    return p.parse_args()


def early_designs(args: argparse.Namespace, bounds: DesignBounds, n: int) -> np.ndarray:
    """The first ``n`` evaluated designs (append order), i.e. the diverse early rounds."""
    npz = Path(args.pareto_data)
    if npz.exists():
        units = np.load(npz)["units"]
        take = units[: min(n, len(units))]
        return np.stack([unit_to_design(u, bounds) for u in take], axis=0)
    print(f"[render_nozzle] {npz} not found; using a synthetic spread.")
    grid = np.linspace(0.15, 0.85, n, dtype=np.float32)
    return np.stack(
        [unit_to_design(np.full(6, g, np.float32), bounds) for g in grid], axis=0
    )


def main() -> int:
    """Render the selected nozzle visualization."""
    args = parse_args()
    bounds = DesignBounds()
    opts = make_options(args)
    img = Path(args.img_dir)
    if args.view == "single":
        # The single best design keeps the close 3/4 hero view (log_state is correct
        # for one world: the nozzle and the jet line up).
        d = load_designs(args, bounds)
        render_designs(
            d["best"], opts, args, None, img / "newton_nozzle_geometry_jet.gif"
        )
    elif args.view == "worlds":
        # The diverse early designs on a centered grid, drawn from a pulled-back
        # elevated front view so every world is visible and the ground spans them.
        designs = early_designs(args, bounds, args.num_worlds)
        offsets, _, _ = grid_offsets(len(designs), args.grid_spacing)
        render_manual(
            designs,
            opts,
            args,
            img / "newton_nozzle_worlds.gif",
            offsets=offsets,
            colors=palette(len(designs)),
            azim=90.0,
            elev=-40.0,
            margin=1.12,
        )
    else:  # before-after: bootstrap (left) vs optimized (right), front view
        d = load_designs(args, bounds)
        pair = np.stack([d["bootstrap"], d["best"]], axis=0)
        offsets, _, _ = grid_offsets(2, max(args.grid_spacing, 0.34))
        render_manual(
            pair,
            opts,
            args,
            img / "newton_nozzle_before_after.gif",
            offsets=offsets,
            colors=[(0.90, 0.45, 0.18), (0.36, 0.74, 0.0)],
            labels=[(0.04, "bootstrap"), (0.55, "optimized")],
            azim=90.0,
            elev=-16.0,
            margin=1.5,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
