"""Synthetic arithmetic checks only; no network or environment rollouts."""

import csv
import io
import unittest
import numpy as np

from .robustness_mechanism_synthesis import (SOURCE_CSV_ENCODING, STAGES, aggregate, boolean, graph_description,
    mixed_groups, outcome, readout_stats, stage)


class SynthesisTests(unittest.TestCase):
    def test_source_csv_bom(self):
        raw = io.BytesIO(b"\xef\xbb\xbfpair_id,mode\na,fixed_input\n")
        with io.TextIOWrapper(raw, encoding=SOURCE_CSV_ENCODING, newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["pair_id"], "a")

    def test_all_stages(self):
        self.assertEqual([stage(False, False, False, False), stage(True, False, False, False),
                          stage(True, True, True, False), stage(True, True, True, True)], list(STAGES))

    def test_no_silent_timing_only_category(self):
        with self.assertRaises(AssertionError):
            stage(True, True, False, False)

    def test_invalid_action_count_combination(self):
        with self.assertRaises(AssertionError):
            stage(True, True, False, True)

    def test_tie_is_action_zero(self):
        s = readout_stats([[17, 18], [18, 18]], [[17, 17], [18, 19]])
        self.assertEqual(s["action_changed_windows"], 2)
        self.assertEqual(s["original_tie_windows"], 1)
        self.assertEqual(s["margin_distance_min"], 1)

    def test_common_mode_and_same_side(self):
        s = readout_stats([[15, 18], [15, 18]], [[14, 17], [16, 18]])
        self.assertEqual(s["count_changed_action_same_windows"], 2)
        self.assertEqual(s["count_changed_margin_same_windows"], 1)

    def test_matrix_is_target_source(self):
        a = np.zeros((128, 128))
        a[126, 9] = a[9, 8] = 1
        d = graph_description(a)
        self.assertEqual(d["hidden_output_reachable"], 2)
        self.assertEqual(d["hidden_max_output_distance"], 2)
        self.assertEqual(d["largest_hidden_strong_component"], 1)

    def test_hidden_strong_component(self):
        a = np.zeros((128, 128))
        a[9, 8] = a[8, 9] = 1
        self.assertEqual(graph_description(a)["largest_hidden_strong_component"], 2)

    def test_background_failure_is_not_new_failure(self):
        self.assertEqual(outcome({"original_failed": True, "deleted_failed": True}), "background_failed")

    def test_state_groups_exclude_background_failures(self):
        rows = [{"id": 0, "original_failed": False, "deleted_failed": False},
                {"id": 0, "original_failed": False, "deleted_failed": True},
                {"id": 1, "original_failed": True, "deleted_failed": True}]
        g = mixed_groups(rows, ("id",))
        self.assertEqual((g["groups"], g["mixed"]), (1, 1))
        self.assertEqual(g["records"][0]["n"], 2)

    def test_boolean_parser_is_strict(self):
        self.assertFalse(boolean("False"))
        with self.assertRaises(AssertionError):
            boolean("0")


if __name__ == "__main__":
    unittest.main()
