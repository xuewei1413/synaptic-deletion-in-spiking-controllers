"""Small analytic boundary and comparison checks, no simulator calls."""

import io
import unittest
import numpy as np
from .run import failure_type, outcome_compare, fingerprint, first


class Tests(unittest.TestCase):
    def test_failure_modes(self):
        p = {"x_threshold": 2.4, "theta_threshold_radians": .2}
        self.assertEqual(failure_type([2.41, 0, .01, 0], p, True), "cart")
        self.assertEqual(failure_type([0, 0, .21, 0], p, True), "angle")
        self.assertEqual(failure_type([2.41, 0, .21, 0], p, True), "both")

    def test_failure_flag_requires_crossing(self):
        with self.assertRaises(AssertionError):
            failure_type([0, 0, 0, 0], {"x_threshold": 2.4, "theta_threshold_radians": .2}, True)

    def test_cap_success_is_not_failure(self):
        self.assertEqual(failure_type([0, 0, .1, 0], {"x_threshold": 2.4, "theta_threshold_radians": .2}, False), "completed")
        self.assertEqual(outcome_compare(100, False, 100, True), "better")

    def test_duration_direction(self):
        self.assertEqual(outcome_compare(61, True, 48, True), "better")
        self.assertEqual(outcome_compare(20, True, 22, True), "worse")
        self.assertEqual(outcome_compare(22, True, 22, True), "equal")

    def test_behavior_identity_is_not_just_lifetime(self):
        d = {"actions": np.array([0, 1]), "environment_state_after": np.zeros((2, 4)),
             "terminated": np.array([False, True]), "truncated": np.array([False, False])}
        b = {k: v.copy() for k, v in d.items()}
        self.assertEqual(fingerprint(d), fingerprint(b))
        b["actions"][0] = 1
        self.assertNotEqual(fingerprint(d), fingerprint(b))

    def test_first_difference_one_based(self):
        self.assertEqual(first([False, False, True]), 3)
        self.assertIsNone(first([False, False]))


def startup_checks():
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"passed": True, "tests": result.testsRun, "new_simulation": 0}
