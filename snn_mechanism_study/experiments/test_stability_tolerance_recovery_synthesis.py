import copy
import unittest

from .stability_tolerance_recovery_synthesis import (
    boundary_analysis, e2_analysis, final_analysis, magnitude_relation, outcome,
)


class SynthesisTests(unittest.TestCase):
    def test_background_is_not_new_failure(self):
        self.assertEqual(outcome({"original_failed": True, "deleted_failed": True}), "background_failure")

    def test_fail_at_cap_is_still_failure(self):
        self.assertEqual(outcome({"original_failed": False, "deleted_failed": True}), "new_failure")

    def test_no_change_category_does_not_define_success(self):
        row = dict(original_failed=False, deleted_failed=True, fixed_stage="no_output_current_detected",
                   network_seed=1, closed_action_changed=True, closed_output_count_first6=False, closed_first_action=9)
        result = e2_analysis([row])
        self.assertEqual(result["by_stage"]["no_output_current_detected"]["new_failure"], 1)

    def test_late_effect_is_not_no_effect(self):
        row = dict(original_failed=False, deleted_failed=True, fixed_stage="current_without_output_spike",
                   network_seed=1, closed_action_changed=True, closed_output_count_first6=False, closed_first_action=9)
        self.assertEqual(e2_analysis([row])["new_failure_without_first6_action_change"], 1)

    def test_directional_magnitude_is_not_success(self):
        self.assertEqual(magnitude_relation(0, 3), "smaller")
        self.assertEqual(magnitude_relation(3, 3), "equal")
        self.assertEqual(magnitude_relation(4, 3), "larger")

    @staticmethod
    def row():
        return dict(arm="aligned", baseline_cap=True, duration=3, strict_preserved=False,
                    extra_failure=True, fixed_recovered=True, fixed_recovery_window=4,
                    closed_action_changed=True, remaining_steps=100, D100=0)

    def test_recovery_does_not_define_behavior_success(self):
        result = boundary_analysis({"conditions": [self.row()], "duration_curves": []})
        self.assertEqual(result["recovered_but_closed_new_failure"], 1)

    def test_other_arms_excluded(self):
        row = self.row()
        row["arm"] = "interface"
        self.assertEqual(boundary_analysis({"conditions": [row], "duration_curves": []})["conditions"], 0)

    def test_background_conditions_excluded_from_clean_denominator(self):
        row = self.row()
        row["baseline_cap"] = False
        result = boundary_analysis({"conditions": [row], "duration_curves": []})
        self.assertEqual(result["original_success_conditions"], 0)
        self.assertEqual(result["background_failure_conditions"], 1)

    def test_failure_at_release_not_post_release(self):
        row = self.row()
        row["remaining_steps"] = row["duration"]
        result = boundary_analysis({"conditions": [row], "duration_curves": []})
        self.assertEqual(result["new_failures_after_release"], 0)

    def test_recovery_window_must_be_first_after_operation(self):
        row = self.row()
        row["fixed_recovery_window"] = 5
        self.assertFalse(boundary_analysis({"conditions": [row], "duration_curves": []})["all_recover_first_release_window"])

    def test_inputs_not_mutated(self):
        data = {"conditions": [self.row()], "duration_curves": []}
        saved = copy.deepcopy(data)
        boundary_analysis(data)
        self.assertEqual(saved, data)


if __name__ == "__main__":
    unittest.main()
