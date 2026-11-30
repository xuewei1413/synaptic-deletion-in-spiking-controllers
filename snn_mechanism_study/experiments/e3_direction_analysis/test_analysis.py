"""Tests for deterministic readout classifications and finite-grid tolerance."""

import unittest
import pandas as pd
from .analyze import ray_summary, classify, first, RAY


def grid(mask):
    rows = []
    for amplitude, passed in zip((0.1, 0.4, 1.0, 2.0), mask):
        rows.append({**dict(zip(RAY, (261022100, 261026002, 20, 5, 1, "common", 1))),
                     "amplitude": amplitude, "fixed_count_changed": False, "closed_action_changed": False,
                     "fixed_voltage_pre_peak": amplitude, "treated_completed100": passed, "relative5": passed,
                     "remaining_not_shortened": passed, "state": "0" if passed else "F"})
    return pd.DataFrame(rows)


class AnalysisTests(unittest.TestCase):
    def test_no_event_is_missing_not_zero(self):
        self.assertIsNone(first([False, False]))
        self.assertEqual(first([False, True]), 2)

    def test_auxiliary_five_step_line_is_not_full_survival(self):
        row = {"lost100": 0, "lost_remaining": 10, "closed_action_changed": True, "fixed_count_changed": True}
        self.assertEqual(classify(row), "L")
        row["lost100"] = 1
        self.assertEqual(classify(row), "F")

    def test_count_action_and_no_readout_change(self):
        row = {"lost100": 0, "lost_remaining": 0, "closed_action_changed": False, "fixed_count_changed": False}
        self.assertEqual(classify(row), "0")
        row["fixed_count_changed"] = True
        self.assertEqual(classify(row), "C")
        row["closed_action_changed"] = True
        self.assertEqual(classify(row), "A")

    def test_no_failure_is_not_a_measured_boundary(self):
        result = ray_summary(grid([True] * 4))
        self.assertIsNone(result["remaining_first_tested_failure_a"])
        self.assertEqual(result["remaining_prefix_pass_points"], 4)
        self.assertFalse(result["remaining_nonmonotonic"])

    def test_nonmonotonic_grid_preserved(self):
        result = ray_summary(grid([True, False, True, False]))
        self.assertEqual(result["remaining_pattern"], "TFTF")
        self.assertEqual(result["remaining_first_tested_failure_a"], 0.4)
        self.assertEqual(result["remaining_largest_tested_pass_a"], 1.0)
        self.assertEqual(result["remaining_prefix_pass_points"], 1)
        self.assertTrue(result["remaining_nonmonotonic"])

    def test_first_nonzero_test_can_fail(self):
        result = ray_summary(grid([False] * 4))
        self.assertEqual(result["remaining_first_tested_failure_a"], 0.1)
        self.assertEqual(result["remaining_prefix_pass_points"], 0)
        self.assertIsNone(result["remaining_largest_tested_pass_a"])

    def test_incomplete_grid_rejected(self):
        with self.assertRaises(ValueError):
            ray_summary(grid([True] * 4).iloc[:3])

    def test_repeated_grid_rejected(self):
        rows = grid([True] * 4)
        rows.loc[3, "amplitude"] = 1.0
        with self.assertRaises(ValueError):
            ray_summary(rows)


if __name__ == "__main__":
    unittest.main()
