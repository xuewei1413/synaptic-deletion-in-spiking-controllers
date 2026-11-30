"""The post hoc diagnosis never alters the archived prediction or readout."""

import unittest
from .diagnose_readout import strata, np


class StratumTests(unittest.TestCase):
    def test_tiny_predicted_difference_can_break_true_tie(self):
        data = {"prefix": np.array([[3., 3.], [3., 1.]]),
                "full_counts": np.array([[4., 4.], [4., 2.]]), "actions": np.array([0, 0])}
        prediction = np.array([[1., 1.0001], [1., 1.]])
        before = prediction.copy()
        result = {r["stratum"]: r for r in strata(prediction, data)}
        self.assertEqual(result["true_tie"]["n_action_errors"], 1)
        self.assertEqual(result["true_non_tie"]["n_action_errors"], 0)
        np.testing.assert_array_equal(before, prediction)

    def test_empty_stratum_is_not_zero_error(self):
        data = {"prefix": np.zeros((1, 2)), "full_counts": np.array([[2., 2.]]), "actions": np.array([0])}
        value = next(r for r in strata(np.array([[2., 2.]]), data) if r["stratum"] == "true_non_tie")
        self.assertEqual(value["n_windows"], 0)
        self.assertIsNone(value["action_error"])

    def test_error_partition_exact(self):
        data = {"prefix": np.zeros((3, 2)), "full_counts": np.array([[2., 2.], [1., 2.], [2., 1.]]),
                "actions": np.array([0, 1, 0])}
        result = strata(np.array([[2., 3.], [3., 2.], [2., 1.]]), data)
        self.assertEqual(result[0]["n_action_errors"], result[1]["n_action_errors"] + result[2]["n_action_errors"])


if __name__ == "__main__":
    unittest.main()
