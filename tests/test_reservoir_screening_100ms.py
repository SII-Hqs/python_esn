from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from experiments.reservoir_screening_100ms import (
    components_for_variance,
    effective_rank,
    is_selected_joint_column,
    pareto_mask,
    participation_fraction,
    robust_motion_threshold,
    settling_index_below,
    validated_sample_time,
)


class ReservoirScreeningTests(unittest.TestCase):
    def test_joint_filter_excludes_thumb_and_joint0(self) -> None:
        self.assertTrue(is_selected_joint_column("qpos_index_joint1", "qpos_"))
        self.assertTrue(is_selected_joint_column("qpos_little_joint3", "qpos_"))
        self.assertFalse(is_selected_joint_column("qpos_thumb_joint2", "qpos_"))
        self.assertFalse(is_selected_joint_column("qpos_ring_joint0", "qpos_"))
        self.assertFalse(is_selected_joint_column("qvel_index_joint1", "qpos_"))

    def test_effective_rank_detects_repeated_and_independent_responses(self) -> None:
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

    def test_motion_threshold_uses_low_motion_noise(self) -> None:
        rng = np.random.default_rng(3)
        hold = np.abs(rng.normal(0.05, 0.01, size=200))
        motion = rng.normal(2.0, 0.2, size=800)
        threshold = robust_motion_threshold(np.concatenate([hold, motion]))
        self.assertGreater(threshold, float(np.median(hold)))
        self.assertLess(threshold, float(np.min(motion)))

    def test_exact_hold_samples_do_not_collapse_motion_threshold(self) -> None:
        exact_hold = np.zeros(250)
        noisy_hold = np.linspace(0.01, 0.2, 250)
        motion = np.linspace(1.0, 2.0, 500)
        threshold = robust_motion_threshold(
            np.concatenate([exact_hold, noisy_hold, motion])
        )
        self.assertGreater(threshold, 0.01)
        self.assertLess(threshold, 1.0)

    def test_components_for_variance(self) -> None:
        explained = np.array([0.7, 0.2, 0.08, 0.02])
        self.assertEqual(components_for_variance(explained, 0.9), 2)
        self.assertEqual(components_for_variance(explained, 0.99), 4)

    def test_settling_requires_remaining_below_threshold(self) -> None:
        values = np.array([1.0, 0.009, 0.02, 0.008, 0.005])
        self.assertEqual(settling_index_below(values, 0.01), 3)
        self.assertIsNone(settling_index_below(values, 0.001))

    def test_pareto_mask_respects_mixed_directions(self) -> None:
        # Maximize participation/rank and minimize saturation.
        values = np.array(
            [
                [0.8, 0.05, 3.0],
                [0.7, 0.10, 2.0],
                [0.6, 0.01, 4.0],
            ]
        )
        result = pareto_mask(values, maximize=(True, False, True))
        np.testing.assert_array_equal(result, np.array([True, False, True]))

    def test_reconstructs_only_constant_timestamp_appended_tail(self) -> None:
        time = np.concatenate([np.arange(20) / 100.0, np.full(5, 0.19)])
        reconstructed, changed = validated_sample_time(time, Path("extended.csv"))
        self.assertTrue(changed)
        np.testing.assert_allclose(np.diff(reconstructed), 0.01)

    def test_rejects_internal_irregular_timestamp(self) -> None:
        time = np.arange(20) / 100.0
        time[10:] += 0.02
        with self.assertRaisesRegex(ValueError, "regular 100 Hz timeline"):
            validated_sample_time(time, Path("irregular.csv"))


if __name__ == "__main__":
    unittest.main()
