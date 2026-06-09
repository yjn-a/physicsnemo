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

"""Focused tests for the Newton gripper example's selection contract."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _load_gripper_example():
    pytest.importorskip("newton")
    directory = Path(__file__).resolve().parents[4] / "examples" / "newton" / "gripper"
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location(
            "gripper_example_under_test",
            directory / "example_gripper_design.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(directory))


def test_validation_gate_rejects_failed_candidates() -> None:
    module = _load_gripper_example()
    scores = module._apply_validation_gate(
        np.asarray([0.4, 0.1, 0.3]),
        np.asarray([[1, 1], [1, 0], [1, 1]]),
    )
    assert np.array_equal(scores[[0, 2]], np.asarray([0.4, 0.3]))
    assert np.isinf(scores[1])
    assert int(np.argmin(scores)) == 2


def test_validation_gate_refuses_an_all_failed_shortlist() -> None:
    module = _load_gripper_example()
    with pytest.raises(RuntimeError, match="no finalist succeeded"):
        module._apply_validation_gate(
            np.asarray([0.1, 0.2]),
            np.asarray([[1, 0], [0, 1]]),
        )


def test_gripper_scene_builds_with_supported_newton_joint_arguments() -> None:
    module = _load_gripper_example()
    poses = module.generate_pose_candidates(1, seed=7)
    metrics = module.evaluate_designs(
        module.baseline_design()[None],
        np.asarray([0]),
        np.asarray([0]),
        poses=poses,
        options=module.SimulationOptions(
            fps=10.0,
            substeps=1,
            sim_time=0.1,
            solver_iterations=1,
        ),
        device="cpu",
    )
    assert metrics["loss"].shape == (1,)


def test_gripper_trainer_accepts_four_physical_target_columns() -> None:
    module = _load_gripper_example()
    rng = np.random.default_rng(7)
    model = module.GraspOutcomeModel(
        2,
        point_channels=3,
        context_features=1,
        point_features=16,
        hidden_features=16,
    )
    result = module.fit_outcome_model(
        model,
        point_clouds=rng.normal(size=(4, 8, 3)).astype(np.float32),
        normalized_designs=rng.uniform(size=(4, 2)).astype(np.float32),
        context_features=rng.normal(size=(4, 1)).astype(np.float32),
        outcomes=np.asarray(
            [
                [0.8, 0.01, 0.10, 1.0],
                [0.7, 0.02, 0.15, 1.0],
                [0.6, 0.03, 0.20, 0.0],
                [0.9, 0.01, 0.05, 1.0],
            ],
            dtype=np.float32,
        ),
        design_sample_ids=np.asarray([0, 0, 1, 1]),
        group_ids=np.asarray([0, 1, 0, 1]),
        epochs=1,
        batch_size=2,
        patience=1,
        design_noise=0.0,
        point_noise=0.0,
        seed=7,
    )
    assert result.validation_rmse.shape == (3,)


def test_gripper_dataset_cache_key_tracks_simulation_inputs() -> None:
    module = _load_gripper_example()
    args = SimpleNamespace(design_samples=8, seed=31)
    poses = module.generate_pose_candidates(4, seed=131)
    options = module.SimulationOptions()

    key = module._dataset_cache_key(args, poses=poses, options=options)
    assert key == module._dataset_cache_key(args, poses=poses, options=options)
    assert key != module._dataset_cache_key(
        args,
        poses=poses,
        options=module.SimulationOptions(disturbance_force=1.0),
    )
    assert key != module._dataset_cache_key(
        SimpleNamespace(design_samples=8, seed=32),
        poses=poses,
        options=options,
    )


def test_gripper_surrogate_features_normalize_each_point_set() -> None:
    module = _load_gripper_example()
    poses = module.generate_pose_candidates(2, seed=7)

    point_clouds, contexts = module.surrogate_feature_table(
        poses,
        num_points=32,
        seed=7,
    )

    assert point_clouds.shape == (len(module.OBJECTS), 2, 32, 3)
    assert contexts.shape == (len(module.OBJECTS), 2, 11)
    np.testing.assert_allclose(point_clouds.mean(axis=-2), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(
        np.linalg.norm(point_clouds, axis=-1).max(axis=-1),
        1.0,
        atol=1.0e-6,
    )
