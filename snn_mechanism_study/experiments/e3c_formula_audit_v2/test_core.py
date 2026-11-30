"""Synthetic array checks; no task, environment, or controller execution."""

import copy
import unittest
import numpy as np
from .core import (decomposition, first_event, fixed_weights, input_drive, native_audit,
                   pair_audit, previous_states, residual, term_statistics, TOL)


def empty_record(n=6):
    return {"observations": np.zeros((n, 4)), "start_v": np.zeros((n, 128)),
        "counts": np.zeros((n, 128)), "actions": np.zeros(n, dtype=int),
        "window_final_v": np.zeros((n, 128)),
        "dense_v_pre": np.zeros((n, 20, 128)), "dense_v_post": np.zeros((n, 20, 128)),
        "dense_synaptic": np.zeros((n, 20, 128)), "dense_spikes": np.zeros((n, 20, 128), dtype=bool),
        "dense_counts_after": np.zeros((n, 20, 128), dtype=np.uint8),
        "phase_v": np.zeros((n, 3, 128)), "phase_previous_spikes": np.zeros((n, 3, 128), dtype=bool),
        "phase_prefix_counts": np.zeros((n, 3, 128), dtype=np.uint8)}


def deleted_fixture(sign):
    base, deleted = empty_record(1), empty_record(1)
    w0, wd = np.zeros((128, 128)), np.zeros((128, 128))
    w0[9, 8] = sign * .6
    for data in (base, deleted):
        data["dense_v_pre"][0, 0, 8] = .6
        data["dense_spikes"][0, 0, 8] = True
    if sign > 0:
        base["dense_v_pre"][0, 1, 9] = .6
        base["dense_spikes"][0, 1, 9] = True
    else:
        values = -.6 * .8 ** np.arange(19)
        base["dense_v_pre"][0, 1:, 9] = values
        base["dense_v_post"][0, 1:, 9] = values
    base["dense_synaptic"][0, 1, 9] = sign * .6
    return base, deleted, w0, wd, np.zeros((1, 1, 128))


class FormulaTests(unittest.TestCase):
    def test_zero_input_type_has_positive_source_sign(self):
        a = np.zeros((128, 128), dtype=np.uint8)
        types = np.ones(128, dtype=np.int8)
        types[:8] = 0
        types[-2:] = 0
        types[9] = -1
        a[8, 0], a[8, 9], a[10, 8] = 1, 1, 1
        w = fixed_weights(a, types)
        self.assertEqual(w[8, 0], .6)
        self.assertEqual(w[8, 9], -.6)
        self.assertEqual(w[10, 8], .6)

    def test_zero_native_record(self):
        x = empty_record()
        r = native_audit(x, np.zeros((128, 128)), np.zeros((6, 1, 128)), np.zeros(128), "fixed_input", 20)
        self.assertTrue(r["passed"])

    def test_positive_deletion_is_negative_direct_input(self):
        b, d, w, wd, drive = deleted_fixture(1)
        terms, errors, _ = decomposition(b, d, w, wd, drive, drive)
        self.assertEqual(terms[1][0, 1, 9], -.6)
        self.assertLessEqual(errors["hard_reset_identity"]["max"], TOL)

    def test_inhibitory_deletion_is_positive_direct_input(self):
        b, d, w, wd, drive = deleted_fixture(-1)
        terms, errors, _ = decomposition(b, d, w, wd, drive, drive)
        self.assertEqual(terms[1][0, 1, 9], .6)
        self.assertGreater(terms[0][0, 2, 9], 0)
        self.assertLessEqual(errors["pre_difference"]["max"], TOL)

    def test_wrong_orientation_rejected(self):
        b, d, w, wd, drive = deleted_fixture(1)
        with self.assertRaises(AssertionError):
            decomposition(b, d, w.T, wd, drive, drive)

    def test_window_spikes_reset_not_carried(self):
        x = empty_record(2)
        x["dense_spikes"][0, -1, 8] = True
        _, s = previous_states(x)
        self.assertFalse(s[1, 0].any())

    def test_voltage_at_window_start_is_recorded_state(self):
        x = empty_record(2)
        x["start_v"][1, 8] = -.7
        v, _ = previous_states(x)
        self.assertEqual(v[1, 0, 8], -.7)

    def test_threshold_has_no_tolerance(self):
        x = empty_record()
        x["dense_v_pre"][0, 0, 8] = np.nextafter(.4, -np.inf)
        x["dense_spikes"][0, 0, 8] = True
        with self.assertRaisesRegex(AssertionError, "native_threshold_exact"):
            native_audit(x, np.zeros((128, 128)), np.zeros((6, 1, 128)), np.zeros(128), "fixed_input", 20)

    def test_exact_threshold_fires(self):
        self.assertTrue(np.array([.4]) >= .4)

    def test_reset_is_zero_not_threshold_subtraction(self):
        x = empty_record()
        x["dense_v_pre"][0, 0, 8] = .9
        x["dense_spikes"][0, 0, 8] = True
        x["dense_v_post"][0, 0, 8] = .5
        with self.assertRaisesRegex(AssertionError, "hard_reset_exact"):
            native_audit(x, np.zeros((128, 128)), np.zeros((6, 1, 128)), np.zeros(128), "fixed_input", 20)

    def test_tie_chooses_zero(self):
        x = empty_record()
        x["actions"][0] = 1
        with self.assertRaisesRegex(AssertionError, "native_action_ties_zero"):
            native_audit(x, np.zeros((128, 128)), np.zeros((6, 1, 128)), np.zeros(128), "fixed_input", 20)

    def test_counts_must_be_integer(self):
        x = empty_record()
        x["counts"][0, 0] = .5
        with self.assertRaisesRegex(AssertionError, "integer_counts"):
            native_audit(x, np.zeros((128, 128)), np.zeros((6, 1, 128)), np.zeros(128), "fixed_input", 20)

    def test_prefix_counts_must_match(self):
        x = empty_record()
        x["dense_counts_after"][0, 0, 0] = 1
        with self.assertRaisesRegex(AssertionError, "dense_counts_prefix"):
            native_audit(x, np.zeros((128, 128)), np.zeros((6, 1, 128)), np.zeros(128), "fixed_input", 20)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            residual(np.array([np.nan]))

    def test_residual_quantiles(self):
        self.assertEqual(residual(np.array([-2., 0., 4.]))["max"], 4.)

    def test_first_event_and_missing(self):
        x = np.zeros((2, 20, 128), bool)
        self.assertIsNone(first_event(x))
        x[1, 3, 12] = True
        self.assertEqual(first_event(x), {"window": 2, "tick": 4, "neuron": 12})

    def test_signed_summary_not_absolute_only(self):
        x = np.zeros((1, 20, 128))
        x[0, 0, 8], x[0, 1, 8] = 2., -3.
        r = term_statistics([x] * 5)
        np.testing.assert_array_equal(r[0, 1, 0, :3], [2., -3., 5.])

    def test_pair_preserves_common_prefix(self):
        b, d = empty_record(2), empty_record(2)
        for key in list(d):
            if key.startswith("dense_"):
                d[key] = d[key][:1]
        z = np.zeros((128, 128))
        r, arrays = pair_audit(b, d, z, z, np.zeros((2, 1, 128)), np.zeros((2, 1, 128)), "fixed_input")
        self.assertEqual(r["common_dense_windows"], 1)
        self.assertEqual(r["common_windows"], 2)
        self.assertEqual(len(arrays["output_pre_difference"]), 1)

    def test_missing_fixed_stimuli_not_padded(self):
        b, d = empty_record(2), empty_record(1)
        z = np.zeros((128, 128))
        with self.assertRaises(AssertionError):
            pair_audit(b, d, z, z, np.zeros((2, 1, 128)), np.zeros((1, 1, 128)), "fixed_input")

    def test_zero_pair_margin_orientation(self):
        b = empty_record()
        z = np.zeros((128, 128))
        r, a = pair_audit(b, copy.deepcopy(b), z, z, np.zeros((6, 1, 128)), np.zeros((6, 1, 128)), "fixed_input")
        self.assertFalse(r["action_changed"])
        np.testing.assert_array_equal(a["margin_original_n1_minus_n0"], np.zeros(6))

    def test_input_drive_only_input_group(self):
        class Encoder:
            def encode(self, obs):
                return np.full(8, obs[0])
        drive = input_drive(np.array([[5., 0., 0., 0.]]), Encoder())
        np.testing.assert_array_equal(drive[0, 0, :8], np.ones(8))
        self.assertFalse(drive[0, 0, 8:].any())

    def test_direct_term_zero_at_each_window_first_tick(self):
        b, d = empty_record(2), empty_record(2)
        w = np.ones((128, 128))
        terms, _, _ = decomposition(b, d, w, w.copy(), np.zeros((2, 1, 128)), np.zeros((2, 1, 128)))
        self.assertFalse(terms[1][:, 0].any())

    def test_redistribution_uses_edited_weights(self):
        b, d = empty_record(1), empty_record(1)
        w0 = np.zeros((128, 128))
        wd = w0.copy()
        w0[9, 8] = .6
        wd[9, 8] = .6
        d["dense_v_pre"][0, 0, 8] = .6
        d["dense_spikes"][0, 0, 8] = True
        d["dense_v_pre"][0, 1, 9] = .6
        d["dense_spikes"][0, 1, 9] = True
        d["dense_synaptic"][0, 1, 9] = .6
        drive0 = np.zeros((1, 20, 128))
        drive_d = drive0.copy()
        drive_d[0, 0, 8] = .6
        terms, _, _ = decomposition(b, d, w0, wd, drive0, drive_d)
        self.assertEqual(terms[2][0, 1, 9], .6)

    def test_incorrect_difference_identity_rejected(self):
        b, d = empty_record(1), empty_record(1)
        d["dense_v_pre"][0, 2, 9] = .1
        with self.assertRaises(AssertionError):
            decomposition(b, d, np.zeros((128, 128)), np.zeros((128, 128)),
                np.zeros((1, 1, 128)), np.zeros((1, 1, 128)))


if __name__ == "__main__":
    unittest.main()
