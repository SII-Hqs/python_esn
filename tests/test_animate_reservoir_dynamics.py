from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.animate_reservoir_dynamics import (
    frame_indices,
    load_candidate_rows,
    retained_candidate_ids,
    rolling_state_window,
)


class ReservoirDynamicsAnimationTests(unittest.TestCase):
    def test_frame_indices_include_first_and_last_samples(self) -> None:
        indices = frame_indices(sample_count=101, video_fps=20, playback_speed=2.0)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 100)
        self.assertTrue(np.all(np.diff(indices) > 0))

    def test_frame_indices_reject_empty_sequence(self) -> None:
        with self.assertRaisesRegex(ValueError, "Sample count"):
            frame_indices(sample_count=0, video_fps=20, playback_speed=2.0)

    def test_rolling_state_window_pads_sequence_start(self) -> None:
        states = np.arange(12, dtype=float).reshape(4, 3)
        values, start = rolling_state_window(states, end_index=1, window_samples=4)
        self.assertEqual(start, 0)
        self.assertEqual(values.shape, (3, 4))
        self.assertTrue(np.isnan(values[:, :2]).all())
        np.testing.assert_array_equal(values[:, 2:], states[:2].T)

    def test_rolling_state_window_tracks_recent_samples(self) -> None:
        states = np.arange(15, dtype=float).reshape(5, 3)
        values, start = rolling_state_window(states, end_index=4, window_samples=3)
        self.assertEqual(start, 2)
        np.testing.assert_array_equal(values, states[2:5].T)

    def test_candidate_loader_preserves_requested_order_and_reports_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            pd.DataFrame(
                {"candidate_id": [2, 7], "screening_status": ["pass", "review"]}
            ).to_csv(results_dir / "candidate_diagnostics.csv", index=False)
            rows = load_candidate_rows(results_dir, [7, 2])
            self.assertEqual(rows["candidate_id"].tolist(), [7, 2])
            with self.assertRaisesRegex(ValueError, "\[9\]"):
                load_candidate_rows(results_dir, [9])

    def test_retained_candidate_ids_use_exported_retained_list(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            pd.DataFrame({"candidate_id": [7, 2]}).to_csv(
                results_dir / "retained_candidates.csv", index=False
            )
            self.assertEqual(retained_candidate_ids(results_dir), [2, 7])

    def test_retained_candidate_ids_can_derive_screening_rule(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            pd.DataFrame(
                {
                    "candidate_id": [1, 2, 3, 4],
                    "screening_status": ["pass", "pass", "review", "reject"],
                    "pareto_core": [True, False, False, True],
                }
            ).to_csv(results_dir / "candidate_diagnostics.csv", index=False)
            self.assertEqual(retained_candidate_ids(results_dir), [1, 3])


if __name__ == "__main__":
    unittest.main()
