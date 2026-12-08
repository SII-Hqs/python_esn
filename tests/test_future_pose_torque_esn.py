from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.future_pose_torque_esn import (
    FUTURE_HORIZON_SECONDS,
    REGULARIZATIONS,
    load_trajectory,
    regularized_configs,
    search_configs,
    selected_columns,
)


FINGER_JOINT_COUNTS = {
    "thumb": 5,
    "index": 4,
    "middle": 4,
    "ring": 4,
    "little": 4,
}


def make_frame(rows: int = 250, irregular_time: bool = False) -> pd.DataFrame:
    time = np.arange(rows, dtype=float) / 1000.0
    if irregular_time:
        time[150:] += 0.01
    data: dict[str, np.ndarray] = {"sim_time": time}
    for finger, joint_count in FINGER_JOINT_COUNTS.items():
        for joint_index in range(joint_count):
            name = f"{finger}_joint{joint_index}"
            values = np.arange(rows, dtype=float) + joint_index
            data[f"qpos_{name}"] = values
            data[f"tau_inverse_{name}"] = -values
    return pd.DataFrame(data)


class FuturePoseTorqueDataTest(unittest.TestCase):
    def write_frame(self, frame: pd.DataFrame, directory: str) -> Path:
        path = Path(directory) / "trajectory.csv"
        frame.to_csv(path, index=False)
        return path

    def test_excludes_thumb_and_every_joint0(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_frame(make_frame(), directory)
            layout = selected_columns(path)

        expected = [
            f"{finger}_joint{joint_index}"
            for finger in ("index", "middle", "ring", "little")
            for joint_index in (1, 2, 3)
        ]
        self.assertEqual(layout.joint_names, expected)
        self.assertEqual(len(layout.qpos), 12)
        self.assertFalse(any("thumb" in column for column in layout.qpos))
        self.assertFalse(any(column.endswith("joint0") for column in layout.qpos))

    def test_aligns_future_pose_and_current_torque(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_frame(make_frame(), directory)
            layout = selected_columns(path)
            trajectory = load_trajectory(path, layout)

        self.assertEqual(trajectory.offset_frames, 10)
        self.assertEqual(len(trajectory.inputs), 240)
        expected_current = np.tile(np.arange(1, 4), 4)
        np.testing.assert_allclose(trajectory.inputs[0, :12], expected_current)
        np.testing.assert_allclose(
            trajectory.inputs[0, 12:], expected_current + 10.0
        )
        np.testing.assert_allclose(trajectory.targets[0], -expected_current)
        self.assertAlmostEqual(
            trajectory.future_time[0] - trajectory.source_time[0],
            FUTURE_HORIZON_SECONDS,
        )

    def test_rejects_a_time_gap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_frame(make_frame(irregular_time=True), directory)
            layout = selected_columns(path)
            with self.assertRaisesRegex(ValueError, "cannot align"):
                load_trajectory(path, layout)

    def test_regularization_is_a_complete_experiment_dimension(self) -> None:
        base_configs = search_configs(3)
        self.assertTrue(
            all("regularization" not in config for config in base_configs)
        )
        for base_config in base_configs:
            expanded = regularized_configs(base_config)
            self.assertEqual(
                [config["regularization"] for config in expanded],
                list(REGULARIZATIONS),
            )
            self.assertTrue(
                all(
                    {
                        key: value
                        for key, value in config.items()
                        if key != "regularization"
                    }
                    == base_config
                    for config in expanded
                )
            )


if __name__ == "__main__":
    unittest.main()
