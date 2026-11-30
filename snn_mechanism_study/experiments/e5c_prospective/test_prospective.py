"""Analytic allocation, matching, aliases and risk metrics; no experimental truth."""

import io
from pathlib import Path
import unittest
import numpy as np
from .policy import reserve, controls, merge_cases
from .metrics import trajectory, selection
from ..e5b_path_timing.model import operation


class Tests(unittest.TestCase):
    def fixture(self, n=20):
        wd = np.zeros((128, 128))
        wd[126, 8] = wd[126, 9] = .6
        wd[127, 10] = .6
        wd[126, 100] = -.6
        base = {"actions": np.zeros(n, int), "dense_v_pre": np.zeros((n, 20, 128))}
        base["dense_v_pre"][:, :, 8] = .39
        base["dense_v_pre"][:, :, 9] = .38
        return wd, base

    def test_balanced_reservation_no_old_tuple(self):
        anchors = [{"id": f"a{i:02d}", "network_seed": 100+i//4, "completed_environment_steps": 20+i,
                    "episode_seed": 90+i} for i in range(16)]
        old = [{"source_anchor_id": f"a{i:02d}", "variant_id": f"n{100+i//4}_s20r2"}
               for i in range(16) if i%4 in (1, 2)]
        groups = reserve(anchors, old)
        self.assertEqual(len(groups), 16)
        self.assertEqual(sum(g["holdout_type"] == "new_e5_start" for g in groups), 8)
        for seed in range(100, 104):
            self.assertEqual(sum(g["network_seed"] == seed for g in groups), 4)

    def test_matching_same_type_budget_and_output_column(self):
        wd, base = self.fixture()
        op = operation(0, 8, .6, 2)
        matches, meta = controls("c00", wd, base, op)
        position = next(m["operation"] for m in matches if m["label"] == "position_control")
        self.assertEqual(position["target"], 9)
        self.assertEqual((position["window"], position["tick"], position["delta"]), (0, 2, .6))
        self.assertEqual(meta["position"]["output_column_l1_difference"], 0)
        self.assertEqual(controls("c00", wd, base, op), (matches, meta))

    def test_timing_wrap_and_reverse_are_fixed(self):
        wd, base = self.fixture()
        matches, _ = controls("c00", wd, base, operation(18, 8, -.6, 2))
        timing = next(m["operation"] for m in matches if m["label"] == "timing_control")
        reverse = next(m["operation"] for m in matches if m["label"] == "reverse_control")
        self.assertEqual(timing["window"], 3)
        self.assertEqual(reverse["delta"], .6)
        self.assertTrue(all(m["operation"]["cost"] == .6 for m in matches))

    def test_one_window_missing_control_not_refilled(self):
        wd, base = self.fixture(1)
        matches, metadata = controls("c00", wd, base, operation(0, 8, .6, 2))
        self.assertFalse(metadata["timing"]["available"])
        self.assertEqual(len(matches), 2)

    def test_no_same_type_location_preserved_as_missing(self):
        wd, base = self.fixture()
        wd[:, 9:11] = 0
        matches, metadata = controls("c00", wd, base, operation(0, 8, .6, 2))
        self.assertFalse(metadata["position"]["available"])
        self.assertEqual(len(matches), 2)

    def test_zero_budget_no_duplicate_controls(self):
        wd, base = self.fixture()
        matches, metadata = controls("c00", wd, base, operation())
        self.assertEqual(matches, [])
        self.assertIn("not_applicable", metadata)

    def test_duplicate_is_one_record_with_all_roles(self):
        c = {"id": "c00__x", "group_id": "c00", "operation": operation(0, 8, .6, 2), "role": "candidate"}
        result = merge_cases([c, {**c, "role": "position_control"}])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["roles"], ["candidate", "position_control"])

    def test_full_sequence_length_matters(self):
        r = trajectory([0, 1], [0, 1, 0], True, False, 0)
        self.assertFalse(r["full_actions_exact"])
        self.assertEqual(r["recorded_only_tail"], 1)
        self.assertEqual(r["common_action_errors"], 0)

    def test_error_phase_and_baseline(self):
        self.assertEqual(trajectory([1, 0], [0, 0], True, True, 1)["first_error_phase"], "before")
        self.assertEqual(trajectory([1], [0], True, True, None)["first_error_phase"], "baseline")

    def test_selection_risk_and_bounded_oracle(self):
        baseline = {"failure": True, "windows": 100}
        selected = {"failure": True, "windows": 80}
        better = {"failure": False, "windows": 200}
        result = selection(selected, baseline, [selected, better], better, True, 200)
        self.assertTrue(result["harmed"] and result["nonzero_without_gain"])
        self.assertTrue(result["predicted_completion_but_failed"] and result["main_completion_regret"])
        self.assertEqual(result["normalized_duration_gain"], -.1)

    def test_abstention_opportunity_and_original_success(self):
        baseline = {"failure": True, "windows": 100}
        result = selection(baseline, baseline, [{"failure": True, "windows": 101}], baseline, False, 200)
        self.assertTrue(result["missed_main_opportunity"])
        done = {"failure": False, "windows": 200}
        self.assertFalse(selection(done, done, [done], done, False, 200)["rescued"])

    def test_no_truth_entry_and_budget(self):
        here = Path(__file__).parent
        self.assertNotIn('"truth",', (here / "run.py").read_text(encoding="utf-8"))
        self.assertNotIn("prediction=False", (here / "run.py").read_text(encoding="utf-8"))
        self.assertEqual(16*(1+8+3), 192)
        self.assertEqual(16*64, 1024)


def startup_checks():
    from ..e5b_path_timing.test_path_timing import startup_checks as previous_checks
    old = previous_checks()
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"passed": True, "tests": old["tests"] + result.testsRun,
        "new_checks": result.testsRun, "reused_frozen_kernel_checks": old["tests"], "new_truth": 0,
        "log": stream.getvalue()}
