from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from deployment.screened_reservoir_torque_mujoco import (
    ScreenedReservoirTorqueController,
)


JOINT_NAMES = [
    f"{finger}_joint{joint}"
    for finger in ("index", "middle", "ring", "little")
    for joint in (1, 2, 3)
]
QPOS_COLUMNS = [f"qpos_{name}" for name in JOINT_NAMES]
TAU_COLUMNS = [f"tau_inverse_{name}" for name in JOINT_NAMES]


def write_model(path: Path, horizon: float = 0.1) -> None:
    reservoir_size = 3
    input_dimension = 24
    output_dimension = 12
    np.savez_compressed(
        path,
        format_version=np.asarray(2),
        model_name=np.asarray("screened_reservoir_torque_esn_100ms"),
        Win=np.zeros((reservoir_size, input_dimension)),
        Wb=np.zeros((reservoir_size, 1)),
        Wr=np.zeros((reservoir_size, reservoir_size)),
        Wout=np.zeros((output_dimension, 1 + input_dimension + reservoir_size)),
        candidate_id=np.asarray(4),
        screening_status=np.asarray("review"),
        pareto_core=np.asarray(False),
        reservoir_size=np.asarray(reservoir_size),
        seed=np.asarray(123),
        regularization=np.asarray(1e-4),
        spectral_radius=np.asarray(0.6),
        leak_rate=np.asarray(0.1),
        input_scaling=np.asarray(0.03),
        connectivity=np.asarray(0.1),
        bias_scaling=np.asarray(0.1),
        input_dimension=np.asarray(input_dimension),
        output_dimension=np.asarray(output_dimension),
        input_mean=np.zeros(input_dimension),
        input_std=np.ones(input_dimension),
        target_mean=np.arange(output_dimension, dtype=float),
        target_std=np.ones(output_dimension),
        qpos_cols=np.asarray(QPOS_COLUMNS),
        tau_cols=np.asarray(TAU_COLUMNS),
        input_layout=np.asarray(["qpos(t)", f"qpos(t+{horizon:g}s)"]),
        target_layout=np.asarray("tau_inverse(t)"),
        sample_rate_hz=np.asarray(100.0),
        future_horizon_seconds=np.asarray(horizon),
        washout_frames=np.asarray(150),
    )


class ScreenedReservoirTorqueControllerTests(unittest.TestCase):
    def test_loads_candidate_metadata_and_predicts_in_joint_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_0004_review.npz"
            write_model(path)
            controller = ScreenedReservoirTorqueController(
                path, torque_limit=None, max_input_zscore=20.0
            )
            output = controller.predict(np.zeros(12), np.ones(12))

        self.assertEqual(controller.candidate_id, 4)
        self.assertEqual(controller.regularization, 1e-4)
        self.assertEqual(controller.joint_names, JOINT_NAMES)
        self.assertEqual(controller.washout, 150)
        np.testing.assert_allclose(output.raw_torque, np.arange(12))
        self.assertEqual(output.max_abs_input_zscore, 1.0)

    def test_rejects_old_10ms_horizon(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old_model.npz"
            write_model(path, horizon=0.01)
            with self.assertRaisesRegex(ValueError, "Expected a 0.1s future horizon"):
                ScreenedReservoirTorqueController(path)


if __name__ == "__main__":
    unittest.main()
