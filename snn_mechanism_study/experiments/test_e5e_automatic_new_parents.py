"""Budget and release checks; do not train a real network."""

from pathlib import Path
import unittest
from uuid import uuid4

from .e5e_automatic_new_parents import configuration, prepare
from .e6_new_networks.training import max_generations


class NewParentTests(unittest.TestCase):
    def test_budget_is_complete_generations_under_cap(self):
        previous = {"pop_size": 30, "episodes_per_candidate": 4, "training_budget_cap": 20000}
        cfg = configuration(previous)
        self.assertEqual(max_generations(cfg), 166)
        self.assertEqual(max_generations(cfg) * cfg["pop_size"] * cfg["episodes_per_candidate"], 19920)
        self.assertEqual(previous["training_budget_cap"], 20000)

    def test_purpose_seed_sets_are_distinct(self):
        cfg = configuration({"pop_size": 30, "episodes_per_candidate": 4})
        names = ("evolution_seeds", "train_seeds", "selection_seeds", "screen_seeds", "record_seeds", "deletion_seeds")
        groups = [set(cfg[n]) for n in names]
        self.assertEqual(len(cfg["evolution_seeds"]), 12)
        self.assertEqual(cfg["target_networks"], 8)
        self.assertTrue(all(not (a & b) for i, a in enumerate(groups) for b in groups[:i]))

    def test_missing_release_cannot_create_training_root(self):
        folder = Path(__file__).resolve().parents[1] / "results" / ("nonexistent_fixture_" + uuid4().hex)
        self.assertFalse(folder.exists())
        root = folder / "new_training"
        with self.assertRaises(AssertionError):
            prepare(folder / "previous", folder / "development", root)
        self.assertFalse(folder.exists())

    def test_screening_and_predictor_remain_fixed(self):
        cfg = configuration({"pop_size": 30, "episodes_per_candidate": 4})
        self.assertEqual(cfg["screen_mean_minimum"], 450.)
        self.assertEqual(cfg["models"], ["original", "automatic", "extra"])
        self.assertFalse(cfg["prediction_refit"])
        self.assertFalse(cfg["normalization_refit"])
        self.assertEqual(cfg["validation_truth_limit"], 24)


if __name__ == "__main__":
    unittest.main()
