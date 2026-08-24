import unittest

import numpy as np

from experiments.reservoir_diagnostics_100ms import (
    effective_rank,
    is_selected_joint_column,
    participation_fraction,
)


class ReservoirDiagnosticsTests(unittest.TestCase):
    def test_joint_filter_excludes_thumb_and_joint0(self) -> None:
        self.assertTrue(is_selected_joint_column("qpos_index_joint1", "qpos_"))
        self.assertTrue(is_selected_joint_column("qpos_little_joint3", "qpos_"))
        self.assertFalse(is_selected_joint_column("qpos_thumb_joint2", "qpos_"))
        self.assertFalse(is_selected_joint_column("qpos_ring_joint0", "qpos_"))
        self.assertFalse(is_selected_joint_column("qvel_index_joint1", "qpos_"))

    def test_effective_rank_detects_repeated_states(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.normal(size=(500, 1))
        repeated = np.repeat(base, 5, axis=1)
        independent = rng.normal(size=(500, 5))
        self.assertAlmostEqual(effective_rank(repeated), 1.0, places=10)
        self.assertGreater(effective_rank(independent), 4.5)

    def test_participation_fraction_is_size_normalized(self) -> None:
        self.assertAlmostEqual(participation_fraction(np.ones(5)), 1.0)
        self.assertAlmostEqual(
            participation_fraction(np.array([1.0, 0.0, 0.0, 0.0])), 0.25
        )
        self.assertEqual(participation_fraction(np.zeros(3)), 0.0)


if __name__ == "__main__":
    unittest.main()
