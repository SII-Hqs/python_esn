from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.train_screened_reservoirs_100ms import (
    ColumnLayout,
    FUTURE_HORIZON_SECONDS,
    Standardizer,
    Trajectory,
    export_candidate_models,
    feature_mode_blocks,
    load_trajectory,
    normal_equations,
    selected_candidate_rows,
    selected_columns,
    solve_readout,
)


FINGER_JOINT_COUNTS = {
    "thumb": 5,
    "index": 4,
    "middle": 4,
    "ring": 4,
    "little": 4,
}


def make_frame(rows: int = 220, irregular_time: bool = False) -> pd.DataFrame:
    time = np.arange(rows, dtype=float) / 100.0
    if irregular_time:
        time[150:] += 0.02
    data: dict[str, np.ndarray] = {"sim_time": time}
    for finger, joint_count in FINGER_JOINT_COUNTS.items():
        for joint_index in range(joint_count):
            name = f"{finger}_joint{joint_index}"
            values = np.arange(rows, dtype=float) + joint_index
            data[f"qpos_{name}"] = values
            data[f"tau_inverse_{name}"] = -values
    return pd.DataFrame(data)


class ScreenedReservoirTrainingTests(unittest.TestCase):
    def write_frame(self, frame: pd.DataFrame, directory: str) -> Path:
        path = Path(directory) / "trajectory.csv"
        frame.to_csv(path, index=False)
        return path

    def test_loads_100ms_input_and_current_torque(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_frame(make_frame(), directory)
            layout = selected_columns(path)
            trajectory = load_trajectory(path, layout)

        self.assertEqual(len(trajectory.inputs), 210)
        self.assertEqual(trajectory.inputs.shape[1], 24)
        expected_current = np.tile(np.arange(1, 4), 4)
        np.testing.assert_allclose(trajectory.inputs[0, :12], expected_current)
        np.testing.assert_allclose(trajectory.inputs[0, 12:], expected_current + 10.0)
        np.testing.assert_allclose(trajectory.targets[0], -expected_current)
        self.assertAlmostEqual(
            trajectory.future_time[0] - trajectory.source_time[0],
            FUTURE_HORIZON_SECONDS,
        )

    def test_excludes_thumb_and_joint0(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_frame(make_frame(), directory)
            layout = selected_columns(path)
        self.assertEqual(len(layout.qpos), 12)
        self.assertFalse(any("thumb" in name for name in layout.qpos))
        self.assertFalse(any(name.endswith("joint0") for name in layout.qpos))

    def test_rejects_misaligned_future_time(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_frame(make_frame(irregular_time=True), directory)
            layout = selected_columns(path)
            with self.assertRaisesRegex(ValueError, "regular 100 Hz timeline"):
                load_trajectory(path, layout)

    def test_reconstructs_constant_timestamp_for_appended_hold(self) -> None:
        frame = make_frame()
        frame.loc[199:, "sim_time"] = frame.loc[198, "sim_time"]
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_frame(frame, directory)
            layout = selected_columns(path)
            trajectory = load_trajectory(path, layout)
        self.assertTrue(trajectory.source_timestamp_reconstructed)
        np.testing.assert_allclose(np.diff(trajectory.source_time), 0.01)

    def test_candidate_union_is_pass_pareto_or_review(self) -> None:
        frame = pd.DataFrame(
            {
                "candidate_id": [1, 2, 3, 4],
                "screening_status": ["pass", "pass", "review", "reject"],
                "pareto_core": [True, False, False, True],
                "reservoir_size": [50] * 4,
                "seed": [1, 2, 3, 4],
                "spectral_radius": [0.6] * 4,
                "leak_rate": [0.1] * 4,
                "input_scaling": [0.1] * 4,
                "connectivity": [0.1] * 4,
                "bias_scaling": [0.1] * 4,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_diagnostics.csv"
            frame.to_csv(path, index=False)
            selected = selected_candidate_rows(path)
        self.assertEqual(selected["candidate_id"].tolist(), [1, 3])

    def test_normal_equations_apply_washout_to_each_trajectory(self) -> None:
        trajectories = []
        blocks = []
        for index in range(2):
            features = np.column_stack(
                [np.ones(5), np.arange(5, dtype=float) + index]
            )
            targets = (2.0 * features[:, [1]] + 1.0)
            blocks.append(features)
            trajectories.append(
                Trajectory(
                    path=Path(f"trajectory_{index}.csv"),
                    inputs=np.zeros((5, 1)),
                    targets=targets,
                    source_time=np.arange(5, dtype=float),
                    future_time=np.arange(5, dtype=float) + 0.1,
                    sample_index=np.arange(5),
                )
            )
        gram, rhs = normal_equations(blocks, trajectories, washout=1)
        expected_features = np.vstack([block[1:] for block in blocks])
        expected_targets = np.vstack([item.targets[1:] for item in trajectories])
        np.testing.assert_allclose(gram, expected_features.T @ expected_features)
        np.testing.assert_allclose(rhs, expected_features.T @ expected_targets)
        weights = solve_readout(gram, rhs, regularization=1e-10)
        np.testing.assert_allclose(weights, [[1.0, 2.0]], atol=1e-7)

    def test_feature_ablation_uses_expected_readout_columns(self) -> None:
        # [bias, two inputs, three reservoir states]
        block = np.arange(24, dtype=float).reshape(4, 6)
        full = feature_mode_blocks([block], input_dimension=2, mode="full_esn")[0]
        inputs = feature_mode_blocks([block], input_dimension=2, mode="input_only")[0]
        reservoir = feature_mode_blocks(
            [block], input_dimension=2, mode="reservoir_only"
        )[0]
        np.testing.assert_array_equal(full, block)
        np.testing.assert_array_equal(inputs, block[:, :3])
        np.testing.assert_array_equal(
            reservoir, np.column_stack([block[:, 0], block[:, 3:]])
        )

    def test_exports_one_deployable_archive_per_candidate(self) -> None:
        qpos = [
            f"qpos_{finger}_joint{joint}"
            for finger in ("index", "middle", "ring", "little")
            for joint in (1, 2, 3)
        ]
        layout = ColumnLayout(
            qpos=qpos,
            torque=[f"tau_inverse_{name.removeprefix('qpos_')}" for name in qpos],
        )
        rng = np.random.default_rng(7)
        trajectory = Trajectory(
            path=Path("development.csv"),
            inputs=rng.normal(size=(12, 24)),
            targets=rng.normal(size=(12, 12)),
            source_time=np.arange(12) / 100.0,
            future_time=np.arange(12) / 100.0 + 0.1,
            sample_index=np.arange(12),
        )
        candidates = pd.DataFrame(
            {
                "validation_rank": [2, 1],
                "candidate_id": [11, 12],
                "screening_status": ["pass", "review"],
                "pareto_core": [True, False],
                "reservoir_size": [5, 6],
                "seed": [101, 102],
                "spectral_radius": [0.5, 0.6],
                "leak_rate": [0.1, 0.2],
                "input_scaling": [0.1, 0.2],
                "connectivity": [0.5, 0.5],
                "bias_scaling": [0.1, 0.1],
                "regularization": [1e-4, 1e-2],
                "validation_scaled_mse": [0.02, 0.01],
            }
        )
        scaler_in = Standardizer(np.zeros(24), np.ones(24))
        scaler_out = Standardizer(np.zeros(12), np.ones(12))

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "candidate_models"
            manifest = export_candidate_models(
                output_dir,
                candidates,
                [trajectory],
                scaler_in,
                scaler_out,
                layout,
                washout=1,
            )
            files = sorted(output_dir.glob("*.npz"))
            self.assertEqual(
                [path.name for path in files],
                ["candidate_0011_pass.npz", "candidate_0012_review.npz"],
            )
            self.assertEqual(manifest["candidate_id"].tolist(), [12, 11])
            for _, row in manifest.iterrows():
                model_path = Path(directory) / row["model_file"]
                self.assertTrue(model_path.is_file())
                with np.load(model_path, allow_pickle=False) as model:
                    self.assertEqual(int(model["candidate_id"]), row["candidate_id"])
                    self.assertEqual(float(model["regularization"]), row["regularization"])
                    self.assertEqual(
                        model["input_layout"].tolist(),
                        ["qpos(t)", "qpos(t+0.1s)"],
                    )


if __name__ == "__main__":
    unittest.main()
