from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from deployment.future_pose_torque_mujoco import (
    DEFAULT_XML,
    FuturePoseTorqueController,
    ReferenceTrajectory,
    configure_position_actuators,
    mujoco_addresses,
)


JOINT_NAMES = [
    f"{finger}_joint{joint}"
    for finger in ("index", "middle", "ring", "little")
    for joint in (1, 2, 3)
]
QPOS_COLUMNS = [f"qpos_{name}" for name in JOINT_NAMES]
TAU_COLUMNS = [f"tau_inverse_{name}" for name in JOINT_NAMES]


def write_model(path: Path, input_layout: tuple[str, str] = ("qpos(t)", "qpos(t+0.01s)")) -> None:
    reservoir_size = 2
    input_dimension = 24
    output_dimension = 12
    np.savez(
        path,
        Win=np.zeros((reservoir_size, input_dimension)),
        Wb=np.zeros((reservoir_size, 1)),
        Wr=np.zeros((reservoir_size, reservoir_size)),
        Wout=np.zeros(
            (output_dimension, 1 + input_dimension + reservoir_size)
        ),
        dt=np.asarray(0.1),
        input_dimension=np.asarray(input_dimension),
        output_dimension=np.asarray(output_dimension),
        input_mean=np.zeros(input_dimension),
        input_std=np.ones(input_dimension),
        target_mean=np.arange(output_dimension, dtype=float),
        target_std=np.ones(output_dimension),
        qpos_cols=np.asarray(QPOS_COLUMNS),
        tau_cols=np.asarray(TAU_COLUMNS),
        input_layout=np.asarray(input_layout),
        target_layout=np.asarray("tau_inverse(t)"),
        sample_rate_hz=np.asarray(1000.0),
        future_horizon_seconds=np.asarray(0.01),
        washout=np.asarray(100),
    )


class FuturePoseTorqueControllerTest(unittest.TestCase):
    def test_loads_contract_and_predicts_in_model_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            write_model(path)
            controller = FuturePoseTorqueController(
                path, torque_limit=None, max_input_zscore=20.0
            )
            output = controller.predict(np.zeros(12), np.ones(12))

        self.assertEqual(controller.joint_names, JOINT_NAMES)
        np.testing.assert_allclose(output.raw_torque, np.arange(12))
        np.testing.assert_allclose(output.clipped_torque, np.arange(12))
        self.assertEqual(output.max_abs_input_zscore, 1.0)

    def test_rejects_wrong_input_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad_model.npz"
            write_model(path, input_layout=("current", "goal"))
            with self.assertRaisesRegex(ValueError, "Unexpected input layout"):
                FuturePoseTorqueController(path)

    def test_reference_interpolates_in_model_column_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.csv"
            frame = pd.DataFrame({"sim_time": [10.0, 10.1, 10.2]})
            for index, column in enumerate(QPOS_COLUMNS):
                frame[column] = [index, index + 1.0, index + 2.0]
            frame.to_csv(path, index=False)
            reference = ReferenceTrajectory.load(path, QPOS_COLUMNS)

        np.testing.assert_allclose(
            reference.sample(0.05), np.arange(12, dtype=float) + 0.5
        )
        np.testing.assert_allclose(
            reference.sample(1.0), np.arange(12, dtype=float) + 2.0
        )

    def test_disables_only_the_twelve_controlled_position_actuators(self) -> None:
        try:
            import mujoco
        except ImportError:
            self.skipTest("mujoco is not installed")
        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
        data = mujoco.MjData(model)
        controlled_joint_ids, _, _ = mujoco_addresses(
            mujoco, model, JOINT_NAMES
        )
        disabled, holding = configure_position_actuators(
            mujoco, model, data, controlled_joint_ids, data.qpos
        )

        self.assertEqual(len(disabled), 12)
        self.assertEqual(len(holding), 9)
        self.assertTrue(np.all(model.actuator_gainprm[disabled] == 0.0))
        self.assertTrue(np.all(model.actuator_biasprm[disabled] == 0.0))


if __name__ == "__main__":
    unittest.main()
