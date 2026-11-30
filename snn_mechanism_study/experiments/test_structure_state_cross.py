"""Synthetic and source-compatibility checks without a new scientific rollout."""

from pathlib import Path
import unittest
from uuid import uuid4
import numpy as np

from .e1_m1.dynamics import window as native_window
from .e5e_automatic_protection_model import AutomaticMemory
from .structure_state_cross_core import arm_values, factorial, exact_comparison, trajectory_metrics, snapshot_at
from .structure_state_cross import require_prediction_gate


class Encoder:
    def encode(self, obs):
        return np.asarray([obs[0]] * 8)


class CrossTests(unittest.TestCase):
    def raw(self):
        return {"w0": np.ones((128, 128)), "wd": np.zeros((128, 128)),
                "v0": np.ones(128), "vd": np.full(128, 2.)}

    def test_mapping(self):
        raw = self.raw()
        for arm in ("OO", "OD", "DO", "DD"):
            w, v = arm_values(raw, arm)
            self.assertEqual(w[0, 0], 1 if arm[0] == "O" else 0)
            self.assertEqual(v[0], 1 if arm[1] == "O" else 2)

    def test_mapping_is_copy(self):
        raw = self.raw()
        w, v = arm_values(raw, "DD")
        w[:] = 99
        v[:] = 99
        self.assertEqual(raw["vd"][0], 2)
        self.assertEqual(raw["wd"][0, 0], 0)

    def test_unknown_arm(self):
        with self.assertRaises(ValueError): arm_values(self.raw(), "XX")

    def test_factorial_additive(self):
        f = factorial({"OO": [1, 2], "OD": [3, 4], "DO": [4, 5], "DD": [6, 7]})
        np.testing.assert_array_equal(f["interaction"], [0, 0])
        np.testing.assert_array_equal(f["state_at_deleted_structure"], [2, 2])

    def test_factorial_nonadditive(self):
        self.assertEqual(float(factorial({"OO": 1, "OD": 3, "DO": 4, "DD": 9})["interaction"]), 3)

    def test_factorial_rejects_missing(self):
        with self.assertRaises(ValueError): factorial({"OO": 1})

    def test_factorial_rejects_unmatched_time_axes(self):
        with self.assertRaises(ValueError): factorial({"OO": [1], "OD": [1, 2], "DO": [1], "DD": [1]})

    def test_forecast_gate_required(self):
        path = Path(__file__).parent / ("nonexistent_fixture_" + uuid4().hex)
        with self.assertRaises(ValueError): require_prediction_gate(path)
        self.assertFalse(path.exists())

    def test_native_zero_structure_preserves_boundary(self):
        initial = np.zeros(128)
        initial[8] = .5
        action, counts, final, trace = native_window(np.zeros((128, 128)), Encoder(), initial, np.zeros(4), True)
        self.assertTrue(trace["spikes"][0, 8])
        self.assertEqual(trace["v_post"][0, 8], 0)
        self.assertEqual(counts[8], 1)
        self.assertEqual(action, 0)
        self.assertEqual(initial[8], .5)

    def test_frozen_prediction_zero_deletion_matches_native(self):
        # Valid M1 interface: no edges into inputs, no output-origin edges.
        w = np.zeros((128, 128))
        w[8, 0] = .6
        w[126, 8] = -.6
        v = np.zeros(128)
        encoder, obs = Encoder(), np.asarray([1., 0, 0, 0])
        actor = AutomaticMemory(w, w, v, "automatic")
        na, nc, nv, nt = native_window(w, encoder, v, obs, True)
        pa, pc, pt = actor.forward(encoder.encode(obs) / 5.)
        self.assertEqual(na, pa)
        np.testing.assert_array_equal(nc, pc)
        np.testing.assert_array_equal(nv, actor.state())
        np.testing.assert_array_equal(nt["spikes"], pt["dense_spikes"])

    def test_failed_at_cap_is_not_complete(self):
        d = {"actions": np.zeros(1), "guard_saved": np.zeros((1, 20, 128)), "guard_incoming": np.zeros((1, 20, 128)),
             "terminated": np.asarray([True]), "truncated": np.asarray([True]), "environment_state_after": np.asarray([[2.5, 0, 0, 0]])}
        m = trajectory_metrics(d, "closed_loop")
        self.assertTrue(m["failed"])
        self.assertFalse(m["completed"])

    def test_exact_comparison_includes_missing_tail(self):
        a = {"actions": np.zeros(2), "counts": np.zeros((2, 128)), "dense_spikes": np.zeros((2, 20, 128))}
        b = {k: v[:1] for k, v in a.items()}
        result = exact_comparison(a, b, "fixed_input")
        self.assertFalse(result["actions_whole_exact"])
        self.assertEqual(result["first_action_error_one_based"], 2)

    def test_snapshot_checks_common_prefix(self):
        cp = {"environment_rng": {"state": {}}, "wrappers": [{"fields": {"_elapsed_steps": 20, "_max_episode_steps": 500}}]}
        a = {"actions": np.zeros(2), "observations": np.zeros((2, 4), np.float32),
             "environment_states": np.zeros((2, 4)), "elapsed_steps": np.asarray([20, 21])}
        b = {k: v.copy() for k, v in a.items()}
        result = snapshot_at(cp, a, b, 1, {"state": 42})
        self.assertEqual(result["wrappers"][0]["fields"]["_elapsed_steps"], 21)
        self.assertEqual(cp["wrappers"][0]["fields"]["_elapsed_steps"], 20)
        b["actions"][0] = 1
        with self.assertRaises(AssertionError): snapshot_at(cp, a, b, 1, {})


if __name__ == "__main__":
    unittest.main()
