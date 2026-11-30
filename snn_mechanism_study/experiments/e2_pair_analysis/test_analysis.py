"""Small descriptive-analysis checks, with no neural or environment simulation."""

import unittest

import numpy as np
import pandas as pd

from .analyze import METRICS, rank_correlation, timing_group, matched_comparisons, json_clean


class AnalysisTests(unittest.TestCase):
    def test_rank_correlation_handles_ties(self):
        self.assertAlmostEqual(rank_correlation(np.array([0, 0, 1, 2.]), np.array([1, 1, 2, 3.])), 1.0)

    def test_rank_correlation_constant_damage_is_unavailable(self):
        self.assertIsNone(rank_correlation(np.arange(5), np.zeros(5)))

    def test_inverse_order_is_negative(self):
        self.assertAlmostEqual(rank_correlation(np.arange(5), np.arange(5)[::-1]), -1.0)

    def test_timing_does_not_replace_censoring_with_zero(self):
        self.assertEqual(timing_group(np.nan), "not_observed_before_endpoint")
        self.assertEqual(timing_group(6), "windows_1_to_6")
        self.assertEqual(timing_group(7), "windows_7_to_100")
        self.assertEqual(timing_group(100), "windows_7_to_100")
        self.assertEqual(timing_group(101), "after_window_100")

    def fixture(self, tied=False):
        return pd.DataFrame([{"network_seed": 1, "nominal_fraction": 0.1, "episode_seed": 2,
            "anchor": 20, "variant_id": f"v{i}", "d100": 0.0 if tied else i / 10,
            **{metric: float(5 - i) for metric in METRICS}} for i in range(5)])

    def test_all_ten_matched_pairs_kept(self):
        table, summary, example = matched_comparisons(self.fixture())
        self.assertEqual(len(table), 10 * len(METRICS))
        self.assertTrue((summary["discordant"] == 10).all())
        self.assertAlmostEqual(example["d100_gap"], 0.4)

    def test_damage_ties_not_converted_to_evidence_for_concordance(self):
        _, summary, example = matched_comparisons(self.fixture(tied=True))
        self.assertTrue((summary["damage_tied"] == 10).all())
        self.assertTrue(summary["discordant_fraction_among_pairs_with_both_untied"].isna().all())
        self.assertIsNone(example)

    def test_incomplete_five_edge_set_stratum_rejected(self):
        with self.assertRaisesRegex(ValueError, "five"):
            matched_comparisons(self.fixture().iloc[:4])

    def test_nonfinite_output_preserves_unavailable_not_zero(self):
        self.assertEqual(json_clean({"rho": np.nan}), {"rho": None})


if __name__ == "__main__":
    unittest.main()
