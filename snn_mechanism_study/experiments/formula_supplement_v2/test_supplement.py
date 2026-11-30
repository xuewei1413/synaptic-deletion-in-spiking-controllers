"""Synthetic arithmetic tests; no study truth or new experiment records."""

import unittest
from .maths import (np, ATOL, command, previous_s, events, difference_forms,
    encoded, affine_prefix, scan_equations, membership, full_absolute)
from ..e3d_fine_output.kernel import operation, output_replay, simulate
from ..e3c_output_cross.test_cross import Encoder, environment, weights


class VariableEncoder:
    def encode(self, observation):
        return np.ones(8) * (.3 + .1 * float(observation[0]))


class SupplementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder, cls.env = VariableEncoder(), environment()
        cls.w0 = weights()
        cls.w0[9, 8], cls.w0[126, 9] = .6, .6
        cls.wd = cls.w0.copy()
        cls.wd[9, 8] = 0.
        cls.op = operation(8, 1, 3)
        cls.base, _ = simulate(cls.w0, cls.encoder, np.zeros(128), cls.env, np.zeros((20, 4)), operation(), "fixed_input")
        cls.data, _ = simulate(cls.wd, cls.encoder, np.zeros(128), cls.env, np.ones((20, 4)), cls.op, "fixed_input")

    def difference(self, op=None):
        return difference_forms(self.data, self.base, self.wd, self.w0,
            encoded(self.encoder, self.data["observations"]), encoded(self.encoder, self.base["observations"]),
            command(20, self.op), command(20, operation()))

    def test_two_decompositions_with_input_and_intervention(self):
        q = self.difference()
        self.assertLessEqual(q["S1_residual"], ATOL)
        self.assertLessEqual(q["S2_residual"], ATOL)
        self.assertGreater(q["delta_b_peak"], .001)
        self.assertEqual(q["delta_q_peak"], .2)

    def test_omitted_terms_are_detected(self):
        q = self.difference()
        self.assertGreater(q["residual_if_delta_b_omitted"], .001)
        self.assertGreater(q["residual_if_delta_q_omitted"], .1)

    def test_reset_identity(self):
        self.assertLessEqual(self.difference()["S3_reset_residual"], ATOL)

    def test_zero_delta_returns_original(self):
        d = self.base
        drive = encoded(self.encoder, d["observations"])
        q = difference_forms(d, d, self.w0, self.w0, drive, drive, command(20, operation()), command(20, operation()))
        self.assertEqual(q["S1_residual"], 0.)
        self.assertEqual(q["S2_residual"], 0.)

    def test_command_sign_and_release(self):
        q = command(20, operation(7, 1, 3))
        np.testing.assert_array_equal(q[:3, :3, 1], np.full((3, 3), .175))
        self.assertFalse(q[3:].any())
        self.assertFalse(q[:, 3:].any())

    def test_command_rejects_changed_constants(self):
        op = operation(7, 1, 3)
        op["increment"] = .2
        with self.assertRaises(AssertionError):
            command(20, op)

    def test_spikes_clear_at_every_window_boundary(self):
        data = {"actions": np.zeros(2), "dense_spikes": np.ones((2, 20, 128), bool)}
        p = previous_s(data)
        self.assertFalse(p[:, 0].any())
        self.assertTrue(p[:, 1:].all())

    def test_readout_tie_and_wrong_action(self):
        d = output_replay(np.zeros(2), np.zeros((20, 20, 2)), operation())
        events(d)
        self.assertFalse(d["actions"].any())
        d["actions"][0] = 1
        with self.assertRaises(AssertionError):
            events(d)

    def test_two_step_affine_gain(self):
        incoming = np.zeros((20, 20, 2))
        zero = output_replay(np.zeros(2), incoming, operation())
        d = output_replay(np.zeros(2), incoming, operation(9, 1, 1))
        q = affine_prefix(d, zero, incoming, operation(9, 1, 1))
        self.assertAlmostEqual(q["first_event_candidate"]["B"], 1.8)
        self.assertAlmostEqual(q["first_event_candidate"]["conditional_root"], .4 / 1.8)

    def test_affine_reset_erases_previous_gain(self):
        incoming = np.zeros((20, 20, 2))
        incoming[0, 0, 1] = 1.
        zero = output_replay(np.zeros(2), incoming, operation())
        d = output_replay(np.zeros(2), incoming, operation(16, 1, 1))
        q = affine_prefix(d, zero, incoming, operation(16, 1, 1))
        self.assertEqual(q["first_event_candidate"]["tick"], 2)
        self.assertEqual(q["first_event_candidate"]["B"], 1.)

    def test_threshold_side_disagreement_is_reported(self):
        incoming = np.zeros((20, 20, 2))
        zero = output_replay(np.zeros(2), incoming, operation())
        d = output_replay(np.zeros(2), incoming, operation(16, 1, 1))
        incoming[0, 0, 1] = -np.finfo(float).eps / 4
        q = affine_prefix(d, zero, incoming, operation(16, 1, 1))
        self.assertEqual(q["floating_threshold_side_disagreements"], 1)
        self.assertLessEqual(q["affine_residual"], ATOL)

    def test_zero_operation_has_no_division_by_zero(self):
        incoming = np.zeros((20, 20, 2))
        zero = output_replay(np.zeros(2), incoming, operation())
        self.assertFalse(affine_prefix(zero, zero, incoming, operation())["tested"])

    def test_scan_absolute_delta_and_reset(self):
        incoming = np.ones((20, 20, 2)) * .6
        zero = output_replay(np.zeros(2), incoming, operation())
        zero["incoming"] = incoming
        d = output_replay(np.zeros(2), incoming, operation(7, 1, 3))
        self.assertTrue(scan_equations(d, zero, operation(7, 1, 3))["passed"])

    def test_physical_end_at_time_limit_is_not_success(self):
        env = {"parameters": {"x_threshold": 2.4, "theta_threshold_radians": .2}, "wrappers": [{"fields": {"_elapsed_steps": 497}}]}
        baseline = {"actions": np.zeros(3), "terminated": np.zeros(3, bool)}
        d = {**baseline, "environment_state_after": np.zeros((3, 4))}
        self.assertTrue(membership(d, baseline, env, operation())["in_measured_tolerance_set"])
        d["terminated"] = np.asarray([False, False, True])
        d["environment_state_after"][-1, 0] = 2.5
        q = membership(d, baseline, env, operation())
        self.assertFalse(q["in_measured_tolerance_set"])
        self.assertTrue(q["new_failure"])
        self.assertTrue(q["physical_end_at_time_limit"])

    def test_background_failure_is_not_new_failure(self):
        env = {"parameters": {"x_threshold": 2.4, "theta_threshold_radians": .2}, "wrappers": [{"fields": {"_elapsed_steps": 497}}]}
        baseline = {"actions": np.zeros(2), "terminated": np.asarray([False, True])}
        d = {**baseline, "environment_state_after": np.zeros((2, 4))}
        d["environment_state_after"][-1, 0] = 2.5
        self.assertFalse(membership(d, baseline, env, operation())["new_failure"])

    def test_full_absolute_equations_and_environment(self):
        data, _ = simulate(self.wd, self.encoder, np.zeros(128), self.env, None, self.op, "closed_loop")
        q, _ = full_absolute(data, self.wd, self.encoder, np.zeros(128), self.env, self.op)
        self.assertLessEqual(q["voltage_residual"], ATOL)
        self.assertLessEqual(q["environment"]["max_residual"], ATOL)


if __name__ == "__main__":
    unittest.main()
