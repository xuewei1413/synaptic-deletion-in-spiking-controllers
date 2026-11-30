"""Control-flow checks without opening reserved response data."""

from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
from .storage import STUDY, validate_inventory, save_unit, complete, sha
from .run import validate_gate, prediction_gate
from .analysis import classify, action_details


@contextmanager
def folder():
    root = (STUDY / "results/_E6_holdout_test_io").resolve()
    root.mkdir(exist_ok=True)
    temporary = Path(tempfile.mkdtemp(dir=root)).resolve()
    if not temporary.is_relative_to(root):
        raise AssertionError("Test path escaped workspace")
    try:
        yield temporary
    finally:
        if temporary == root or not temporary.resolve().is_relative_to(root):
            raise AssertionError("Refusing unsafe cleanup")
        shutil.rmtree(temporary)


def inventory():
    return [{"id": f"n{seed}_a{anchor}_d{dose}_{mode}", "network_seed": seed,
        "anchor_id": f"n{seed}_a{anchor}", "deletion_count": dose,
        "mode": mode} for seed in range(4) for anchor in (20, 200) for dose in range(5)
        for mode in ("fixed_input", "closed_loop")]


class HoldoutTests(unittest.TestCase):
    def test_inventory_80(self):
        validate_inventory(inventory())

    def test_duplicate_inventory_rejected(self):
        cases = inventory()
        cases[-1] = cases[0]
        with self.assertRaises(AssertionError):
            validate_inventory(cases)

    def test_wrong_zero_count_rejected(self):
        cases = inventory()
        cases[0]["deletion_count"] = 1
        with self.assertRaises(AssertionError):
            validate_inventory(cases)

    def test_truth_requires_gate(self):
        with folder() as root:
            with self.assertRaises(AssertionError):
                prediction_gate(root, {"cases": []})

    def gate(self):
        return {"truth_count_at_seal": 0, "plan_sha256": "p", "manifest_sha256": "m",
            "predictions": [{"id": "a"}, {"id": "b"}]}

    def test_gate_complete(self):
        validate_gate(self.gate(), {"a", "b"}, "p", "m")

    def test_truth_before_prediction_rejected(self):
        g = self.gate()
        g["truth_count_at_seal"] = 1
        with self.assertRaises(AssertionError):
            validate_gate(g, {"a", "b"}, "p", "m")

    def test_missing_prediction_rejected(self):
        with self.assertRaises(AssertionError):
            validate_gate(self.gate(), {"a", "b", "c"}, "p", "m")

    def test_duplicate_prediction_rejected(self):
        g = self.gate()
        g["predictions"][-1]["id"] = "a"
        with self.assertRaises(AssertionError):
            validate_gate(g, {"a", "b"}, "p", "m")

    def test_sealed_unit_not_overwritten(self):
        with folder() as root:
            f = save_unit(root / "one", {"data.json": {"value": 1}})
            before = sha(f / "completion.json")
            with self.assertRaises(AssertionError):
                save_unit(root / "one", {"data.json": {"value": 2}})
            self.assertEqual(sha(complete(root / "one") / "completion.json"), before)

    def test_unknown_gate_not_counted_as_pass(self):
        self.assertEqual(classify({"a": True, "b": None}), "inconclusive")
        self.assertEqual(classify({"a": True, "b": False}), "not_passed")
        self.assertEqual(classify({"a": True}), "passed")

    def test_early_end_not_whole_action_match(self):
        p = {"actions": np.array([0, 1])}
        t = {"actions": np.array([0, 1, 1]), "counts": np.zeros((3, 128))}
        value = action_details(p, t)
        self.assertFalse(value["whole_action_sequence_exact"])
        self.assertEqual(value["matching_action_prefix_windows"], 2)

    def test_tie_error_separated(self):
        p = {"actions": np.array([1, 0])}
        counts = np.zeros((2, 128))
        counts[1, 127] = 1
        t = {"actions": np.array([0, 1]), "counts": counts}
        value = action_details(p, t)
        self.assertEqual(value["action_errors_on_true_ties"], 1)
        self.assertEqual(value["action_errors_on_true_non_ties"], 1)
        self.assertEqual(value["first_action_error_window"], 1)


if __name__ == "__main__":
    unittest.main()
