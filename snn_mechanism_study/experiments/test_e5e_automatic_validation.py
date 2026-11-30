"""Prospective numerical gate checks; no new experimental samples."""

import unittest
from copy import deepcopy

from .e5e_automatic_validation_core import evaluate_gate


def sample():
    rows = {}
    for i in range(8):
        for model in ("original", "automatic", "extra"):
            metrics = {"steps": 512, "failed": False, "guards_used": int(i == 0 and model == "automatic")}
            rows[f"h{i:02d}_{model}"] = {"case": f"h{i:02d}", "prediction": deepcopy(metrics), "truth": deepcopy(metrics),
                                           "whole_actions_exact": True, "whole_outputs_exact": True}
    return rows


class GateTests(unittest.TestCase):
    def test_complete_active_gate_passes(self):
        self.assertTrue(evaluate_gate(sample())["passed"])

    def test_no_engagement_does_not_release_training(self):
        rows = sample()
        rows["h00_automatic"]["truth"]["guards_used"] = 0
        self.assertFalse(evaluate_gate(rows)["passed"])

    def test_false_completion_fails(self):
        rows = sample()
        rows["h01_automatic"]["truth"].update(steps=221, failed=True)
        self.assertFalse(evaluate_gate(rows)["passed"])

    def test_process_error_fails_even_with_correct_duration(self):
        rows = sample()
        rows["h01_automatic"]["whole_outputs_exact"] = False
        self.assertFalse(evaluate_gate(rows)["passed"])


if __name__ == "__main__":
    unittest.main()
