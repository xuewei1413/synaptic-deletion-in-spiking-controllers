"""Workflow guards without consuming experimental forecasts or truths."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .storage import PROJECT, MODELS, MODES, validate_inventory, permit, save_unit, collect_seeds, signature, anchor_step, np


def inventory():
    p = {"models": list(MODELS), "primary_model": MODELS[0], "network_seeds": list(range(8)),
         "variants": [], "anchors": [], "originals": [], "cases": []}
    for s in p["network_seeds"]:
        for i in range(9):
            p["variants"].append({"id": f"v{s}_{i}", "network_seed": s})
        for a in range(4):
            aid = f"a{s}_{a}"
            p["anchors"].append({"id": aid, "network_seed": s})
            p["originals"].append({"id": aid})
            for i in range(9):
                for m in MODES:
                    p["cases"].append({"id": f"{aid}_{i}_{m}", "anchor_id": aid, "variant_id": f"v{s}_{i}",
                        "network_seed": s, "mode": m, "deletion_count": i})
    return p


class WorkflowTests(unittest.TestCase):
    def test_exact_budget_inventory(self):
        validate_inventory(inventory())

    def test_duplicate_pair_rejected(self):
        p = inventory()
        p["cases"][-1] = deepcopy(p["cases"][-2])
        with self.assertRaises(AssertionError):
            validate_inventory(p)

    def test_primary_cannot_be_switched(self):
        p = inventory()
        p["primary_model"] = "long36"
        with self.assertRaises(AssertionError):
            validate_inventory(p)

    def test_unseen_requires_independent_regression_delivery(self):
        with TemporaryDirectory(dir=PROJECT) as temp:
            assert Path(temp).resolve().is_relative_to(PROJECT.resolve())
            with self.assertRaises(AssertionError):
                permit(Path(temp), "holdout")

    def test_failed_comparison_cannot_release_test(self):
        with TemporaryDirectory(dir=PROJECT) as temp:
            assert Path(temp).resolve().is_relative_to(PROJECT.resolve())
            r = Path(temp)
            save_unit(r / "regression/delivery", {"verdicts.json": {"primary_status": "not_passed", "long36": "passed"},
                "verification.json": {"passed": True}})
            with self.assertRaises(AssertionError):
                permit(r, "holdout")

    def test_truth_requires_prediction_seal(self):
        with TemporaryDirectory(dir=PROJECT) as temp:
            assert Path(temp).resolve().is_relative_to(PROJECT.resolve())
            r = Path(temp)
            save_unit(r / "regression/delivery", {"verdicts.json": {"primary_status": "passed"}, "verification.json": {"passed": True}})
            permit(r, "holdout")
            with self.assertRaises(AssertionError):
                permit(r, "holdout", truth=True)
            save_unit(r / "holdout/prediction_gate", {"gate.json": {"all_predictions_and_repeats_sealed": True}})
            permit(r, "holdout", truth=True)

    def test_no_new_regression_truth(self):
        with self.assertRaises(ValueError):
            permit(Path("."), "regression", truth=True)

    def test_nested_seed_collection(self):
        p = {"validation_inventory": {"cases": [{"episode_seed": 10}], "edge_seeds": [20, 21]}, "n": 100}
        self.assertEqual(collect_seeds(p), {10, 20, 21})

    def test_combination_order_and_uniqueness(self):
        a = np.array([[8, 9], [10, 11]])
        self.assertEqual(signature(a), signature(a[::-1]))
        with self.assertRaises(AssertionError):
            signature(np.array([[8, 9], [8, 9]]))

    def test_prespecified_short_episode_fallback(self):
        self.assertEqual(anchor_step(320, 150), 130)
        self.assertEqual(anchor_step(40, 10), 0)
        self.assertEqual(anchor_step(40, 500), 40)

    def test_fixed_record_metric_schema(self):
        from .analysis import metric_view
        from ..e6_joint_holdout.analysis import trajectory_metrics
        from ..e6_joint_holdout.review import recount, verify_values
        p = {"actions": np.zeros(2, int), "observations": np.zeros((2, 4)), "counts": np.zeros((2, 128)),
             "dense_spikes": np.zeros((2, 20, 128), bool), "dense_v_pre": np.zeros((2, 20, 128))}
        t = {**p, "terminated": np.asarray([], bool)}
        row = trajectory_metrics(metric_view(p), t, t, "fixed_input")
        independent = recount(metric_view(p), t, t, "fixed_input", 460)
        verify_values(row, independent)
        self.assertTrue(row["whole_action_sequence_exact"])
        self.assertNotIn("terminated", p)


if __name__ == "__main__":
    unittest.main()
