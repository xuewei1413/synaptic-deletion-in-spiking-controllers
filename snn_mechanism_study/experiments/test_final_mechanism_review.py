"""Synthetic recorded-array tests only; no rollout, environment, or training."""

from copy import deepcopy
import unittest

import numpy as np

from . import final_mechanism_review as review


class ZeroEncoder:
    def encode(self, observation):
        return np.zeros(8)


class InputEncoder:
    def encode(self, observation):
        return np.r_[5., np.zeros(7)]


def fixture(n=2):
    zero = np.zeros((n, 20, 128))
    data = {name: zero.copy() for name in ("dense_v_pre", "dense_v_post", "dense_synaptic",
                                         "effective_v_post", "edit_current", "compression_injection")}
    data.update({name: np.zeros_like(zero, dtype=bool) for name in
                 ("dense_spikes", "guard_saved", "guard_incoming", "core_mask", "memory_mask")})
    data.update(observations=np.zeros((n, 4), np.float32), start_v=np.zeros((n, 128)),
                window_final_v=np.zeros((n, 128)), actions=np.zeros(n, dtype=int), counts=np.zeros((n, 128)))
    w0 = np.zeros((128, 128))
    w0[9, 8] = -.6
    w0[11, 10] = -.6
    w0[126, 9] = .6
    wd = w0.copy()
    wd[9, 8] = wd[11, 10] = 0.
    spec = {"anchor_window": 0, "tick": 2, "output": 126, "output_tick": 3,
            "target": 9, "restore": [9, 8], "matched": [11, 10], "late_tick": 4}
    return data, w0, wd, spec


def forecast_fields(data):
    for name in ("reference_pre", "reference_post"):
        data[name] = np.zeros_like(data["dense_v_pre"])
    data["reference_spikes"] = np.zeros_like(data["dense_spikes"])
    for alias, field in (("base_correction_mask", "core_mask"), ("guard_saved_mask", "guard_saved"),
                          ("guard_active_mask", "guard_saved"), ("guard_incoming_mask", "guard_incoming")):
        data[alias] = data[field]
    return data


class GateTests(unittest.TestCase):
    def setUp(self):
        self.data, self.w0, self.wd, self.spec = fixture()

    def test_roles_have_only_their_known_edge_ticks(self):
        expected = {"R": [(2, 9, 8, -.6)], "M": [(2, 11, 10, -.6)], "L": [(4, 9, 8, -.6)],
                    "RB": [(2, 9, 8, -.6), (3, 126, 9, 0.)], "K": [(3, 126, 9, 0.)]}
        for role, changes in expected.items():
            self.assertEqual(review.gate_changes(self.w0, self.wd, self.spec, role), changes)
        self.assertEqual(review.gate_changes(self.w0, self.wd, None, "B"), [])
        self.assertEqual(review.gate_changes(self.w0, self.w0, None, "O"), [])

    def test_gate_validation_does_not_mutate_inputs(self):
        w0, wd, spec = self.w0.copy(), self.wd.copy(), deepcopy(self.spec)
        review.gate_changes(self.w0, self.wd, self.spec, "RB")
        np.testing.assert_array_equal(w0, self.w0)
        np.testing.assert_array_equal(wd, self.wd)
        self.assertEqual(spec, self.spec)

    def test_unavailable_controls_are_not_substituted(self):
        for field, role in (("matched", "M"), ("late_tick", "L")):
            spec = {**self.spec, field: None}
            with self.assertRaises(review.ReviewError):
                review.gate_changes(self.w0, self.wd, spec, role)

    def test_baseline_cannot_use_selected_spec(self):
        with self.assertRaises(review.ReviewError):
            review.gate_changes(self.w0, self.wd, self.spec, "B")

    def test_rejects_retained_restoration_and_bool_tick(self):
        for change in ({"restore": [9, 10]}, {"tick": True}, {"output_tick": 4}):
            with self.assertRaises(review.ReviewError):
                review.gate_changes(self.w0, self.wd, {**self.spec, **change}, "R")


class NativeRecordTests(unittest.TestCase):
    def setUp(self):
        self.data, self.w0, self.wd, self.spec = fixture()

    def check(self, data=None, role="B", prediction=False):
        spec = None if role == "B" else self.spec
        return review.record_check(self.data if data is None else data, self.w0, self.wd,
                                   ZeroEncoder(), {}, spec, role, "fixed_input", prediction)

    def test_zero_native_equations_and_tie_to_zero(self):
        result = self.check()
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["neural_max_residual"], 0.)

    def test_spike_and_state_carry_are_separate(self):
        data = deepcopy(self.data)
        data["dense_synaptic"][1, 0, 126] = .6
        with self.assertRaises(review.ReviewError):
            self.check(data)

    def test_native_effective_state_implant_is_rejected(self):
        self.data["effective_v_post"][0, 0, 9] = -.1
        self.data["compression_injection"][0, 0, 9] = -.1
        with self.assertRaises(review.ReviewError):
            self.check()

    def test_forecast_effective_difference_is_not_itself_forbidden(self):
        forecast_fields(self.data)
        self.assertEqual(self.check(prediction=True)["neural_max_residual"], 0.)

    def test_guard_in_native_record_is_rejected(self):
        self.data["guard_saved"][0, 19, 9] = True
        with self.assertRaises(review.ReviewError):
            self.check()

    def test_nonzero_initial_state_is_rejected(self):
        self.data["start_v"][0, 9] = 1.
        with self.assertRaises(review.ReviewError):
            self.check()

    def test_wrong_dtype_is_rejected(self):
        self.data["observations"] = self.data["observations"].astype(float)
        with self.assertRaises(review.ReviewError):
            self.check()

    def test_off_gate_edit_cannot_hide_under_zero_source(self):
        self.data["edit_current"][1, 2, 9] = -.6
        with self.assertRaises(review.ReviewError):
            self.check(role="R")

    def test_reached_gate_with_inactive_own_source_has_zero_current(self):
        self.assertEqual(self.check(role="RB")["edit_current_max_residual"], 0.)
        metrics = review.recompute_metrics(self.data, "fixed_input", self.w0, self.wd, self.spec, "RB")
        self.assertEqual(metrics["physical_operations"], 2)
        self.assertEqual(metrics["physical_operations_with_current"], 0)
        self.assertAlmostEqual(metrics["nominal_current_budget"], 1.2)
        self.assertEqual(metrics["realized_current_budget"], 0.)

    def test_unreached_gate_has_no_realized_operation(self):
        spec = {**self.spec, "anchor_window": 5}
        metrics = review.recompute_metrics(self.data, "fixed_input", self.w0, self.wd, spec, "R")
        self.assertEqual(metrics["physical_operations"], 0)
        self.assertEqual(metrics["physical_operations_nominal"], 1)
        self.assertEqual(metrics["realized_current_budget"], 0.)

    def test_signed_zero_bitwise_check(self):
        with self.assertRaises(review.ReviewError):
            review.equal(np.array([-0.]), np.array([0.]), "bitwise", bitwise=True)

    def test_active_restoration_and_block_use_own_prior_spikes(self):
        data, w0, wd, spec = fixture(1)
        w0[9, 8] = .6
        w0[8, 0] = wd[8, 0] = .6
        data["dense_v_pre"][0, :, 0] = 1.
        data["dense_v_pre"][0, 1:, 8] = .6
        data["dense_v_pre"][0, 2, 9] = .6
        data["dense_spikes"] = data["dense_v_pre"] >= .4
        data["dense_synaptic"][0, 1:, 8] = .6
        data["dense_synaptic"][0, 2, 9] = .6
        data["edit_current"][0, 2, 9] = .6
        data["edit_current"][0, 3, 126] = -.6
        data["counts"] = data["dense_spikes"].sum(axis=1).astype(float)
        spec["matched"] = None
        result = review.record_check(data, w0, wd, InputEncoder(), {}, spec, "RB", "fixed_input", False)
        self.assertEqual(result["edit_current_max_residual"], 0.)
        metrics = review.recompute_metrics(data, "fixed_input", w0, wd, spec, "RB")
        self.assertAlmostEqual(metrics["realized_current_budget"], 1.2)
        self.assertEqual(metrics["physical_operations_with_current"], 2)
        data["edit_current"][0, 3, 126] = 0.
        with self.assertRaises(review.ReviewError):
            review.record_check(data, w0, wd, InputEncoder(), {}, spec, "RB", "fixed_input", False)


class ScientificEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.data, self.w0, self.wd, self.spec = fixture()

    def test_prediction_mismatch_is_reported_not_raised(self):
        actual = deepcopy(self.data)
        actual["actions"][1] = 1
        actual["counts"][1, 127] = 1
        actual["dense_spikes"][1, 3, 127] = True
        result = review.compare_records(self.data, actual, "fixed_input")
        self.assertFalse(result["actions_whole_exact"])
        self.assertFalse(result["output_counts_whole_exact"])
        self.assertFalse(result["output_spikes_whole_exact"])
        self.assertEqual(result["first_action_error_one_based"], 2)

    def test_different_lengths_are_not_exact(self):
        short = {key: value[:1] for key, value in self.data.items()}
        result = review.compare_records(self.data, short, "fixed_input")
        self.assertFalse(result["actions_whole_exact"])
        self.assertEqual(result["first_action_error_one_based"], 2)

    def test_local_raw_current_is_at_next_tick(self):
        self.data["dense_synaptic"][0, 3, 126] = -.6
        self.data["effective_v_post"][0, 3, 126] = 100.
        self.assertEqual(review.local_outcome(self.data, self.spec)["output_current"], -.6)

    def test_early_ended_anchor_remains_unavailable(self):
        outcome = review.local_outcome(self.data, {**self.spec, "anchor_window": 3})
        self.assertEqual(outcome, {"available": False, "reason": "branch_ended_before_frozen_anchor"})

    def test_four_truth_interaction_is_not_assumed_to_cancel(self):
        roles = {r: {"available": True, "output_current": v} for r, v in
                 (("B", 1.2), ("R", .6), ("RB", -.6), ("K", .6))}
        self.assertAlmostEqual(review.interaction(roles), .6)
        roles["R"]["available"] = False
        self.assertIsNone(review.interaction(roles))

    def test_summary_mismatch_is_retained_with_location(self):
        result = review.differences({"exact_counts": {"actions": 3}}, {"exact_counts": {"actions": 4}})
        self.assertEqual(result, [{"field": "exact_counts.actions", "expected": 3, "reported": 4}])

    def test_scientific_false_and_none_are_not_coerced(self):
        self.assertTrue(review.differences({"correct": False}, {"correct": 0}))
        self.assertTrue(review.differences({"correct": None}, {"correct": False}))


class ForecastReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.data, self.w0, self.wd, self.spec = fixture()
        forecast_fields(self.data)

    def test_exact_reference_recurrence_from_zero(self):
        result = review.record_check(self.data, self.w0, self.wd, ZeroEncoder(), {}, None, "B", "fixed_input", True)
        self.assertEqual(result["reference_max_residual"], 0.)

    def test_reference_cannot_import_a_true_state(self):
        self.data["reference_pre"][0, 0, 9] = .1
        self.data["reference_post"][0, 0, 9] = .1
        self.data["effective_v_post"][0, 0, 9] = .1
        self.data["compression_injection"][0, 0, 9] = .1
        with self.assertRaises(review.ReviewError):
            review.record_check(self.data, self.w0, self.wd, ZeroEncoder(), {}, None, "B", "fixed_input", True)

    def test_cache_preserves_additive_roundoff_in_frozen_order(self):
        self.data["reference_post"][0, 0, 9] = .1
        self.data["dense_v_post"][0, 0, 9] = -.3
        self.data["memory_mask"][0, 0, 9] = True
        self.data["effective_v_post"][0, 0, 9] = .1 + (-.3 - .1)
        self.assertNotEqual(self.data["effective_v_post"][0, 0, 9], -.3)
        review.forecast_state_check(self.data)
        self.data["effective_v_post"][0, 0, 9] = -.3
        with self.assertRaises(review.ReviewError):
            review.forecast_state_check(self.data)

    def test_core_then_cache_then_saved_guard(self):
        self.data["reference_post"][0, 19, 9:12] = [-.2, -.1, -.3]
        self.data["dense_v_post"][0, 19, 9:12] = [-.4, -.5, 0.]
        self.data["dense_spikes"][0, 19, 11] = True
        self.data["core_mask"][0, 19, 9] = True
        self.data["memory_mask"][0, 19, 10] = True
        self.data["guard_saved"][0, 19, 11] = True
        self.data["guard_incoming"][1, 0, 11] = True
        self.data["effective_v_post"][0, 19, 9:12] = [-.4, -.1 + (-.5 - -.1), 0.]
        review.forecast_state_check(self.data)
        self.data["guard_incoming"][1, 0, 11] = False
        with self.assertRaises(review.ReviewError):
            review.forecast_state_check(self.data)

    def test_slot_limits_and_disjointness(self):
        for mask, length in (("core_mask", 21), ("memory_mask", 17)):
            data = deepcopy(self.data)
            data[mask][0, 0, 8:8 + length] = True
            with self.assertRaises(review.ReviewError):
                review.forecast_state_check(data)
        self.data["core_mask"][0, 0, 9] = self.data["memory_mask"][0, 0, 9] = True
        with self.assertRaises(review.ReviewError):
            review.forecast_state_check(self.data)

    def test_guard_is_limited_to_last_tick_and_one_hidden_slot(self):
        for at, indices in ((18, [9]), (19, [9, 10])):
            data = deepcopy(self.data)
            data["guard_saved"][0, at, indices] = True
            with self.assertRaises(review.ReviewError):
                review.forecast_state_check(data)


if __name__ == "__main__":
    unittest.main()
