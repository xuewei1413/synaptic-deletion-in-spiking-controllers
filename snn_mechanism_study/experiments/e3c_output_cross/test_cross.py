"""Small arithmetic and workflow tests; no experimental branches are added."""

from pathlib import Path
import unittest
from unittest.mock import patch
from .storage import np, SEEDS, operation, operations, make_plan, validate_plan, permit
from .kernel import delta, simulate
from .checks import check, cross_matched
from ..e1_m1.common import gym
from ..e2_m1.environment import capture
from ..e1_m1.dynamics import window


class Encoder:
    def encode(self, observation):
        return np.ones(8) * .3


def environment():
    env = gym.make("CartPole-v1")
    try:
        obs, _ = env.reset(seed=123)
        return capture(env, obs)
    finally:
        env.close()


def weights():
    w = np.zeros((128, 128))
    w[8, 0] = .6
    w[126, 8] = .6
    w[127, 8] = .6
    return w


class CrossTests(unittest.TestCase):
    def test_voltage_budget_is_equal_and_opposite(self):
        for direction in (0, 1):
            _, d = delta(np.asarray([-8., 9.]), operation("voltage", direction, 3), 0, 0)
            self.assertEqual(d[direction], .8)
            self.assertEqual(d[1 - direction], -.8)
            self.assertAlmostEqual(float(np.linalg.norm(d)), .8 * 2 ** .5)

    def test_voltage_active_slots_and_stop(self):
        op = operation("voltage", 0, 3)
        for wi, tick in ((0, 3), (3, 0), (20, 0)):
            np.testing.assert_array_equal(delta(np.zeros(2), op, wi, tick)[1], np.zeros(2))

    def test_matched_preserves_firing_but_zeroes_silent_state(self):
        q, d = delta(np.asarray([4., -.2]), operation("matched", 0, 3), 0, 5)
        np.testing.assert_array_equal(q, [0., .2])
        np.testing.assert_array_equal(np.asarray([4., -.2]) + d, [4., 0.])

    def test_clipping_is_not_hidden(self):
        requested, actual = delta(np.asarray([-30., 20.]), operation("matched", 0, 1), 0, 0)
        self.assertTrue(np.any(requested != actual))
        self.assertEqual(actual.tolist(), [12.8, -12.8])

    def test_zero_native_arithmetic(self):
        enc, w, env = Encoder(), weights(), environment()
        inputs = np.zeros((20, 4), dtype=np.float32)
        v = np.zeros(128)
        p, _ = simulate(w, enc, v, env, inputs, operation(), "fixed_input")
        for i in range(20):
            a, c, v, t = window(w, enc, v, inputs[i], True)
            self.assertEqual(a, p["actions"][i])
            np.testing.assert_array_equal(c, p["counts"][i])
            for old, new in (("v_pre", "dense_v_pre"), ("v_post", "dense_v_post"), ("spikes", "dense_spikes")):
                np.testing.assert_array_equal(t[old], p[new][i])

    def test_matched_output_and_release_state(self):
        enc, w, env = Encoder(), weights(), environment()
        inputs, initial = np.zeros((20, 4), np.float32), np.zeros(128)
        for direction in (0, 1):
            op = operation("matched", direction, 3)
            p, _ = simulate(w, enc, initial, env, inputs, op, "fixed_input")
            q = check(p, w, enc, initial, env, op, "fixed_input")
            self.assertEqual(q["unmatched_slots"], 0)
            self.assertEqual(q["matched_output_post_max_error"], 0.)
            np.testing.assert_array_equal(p["counts"][:3, 126 + direction], [20, 20, 20])
            np.testing.assert_array_equal(p["counts"][:3, 127 - direction], [0, 0, 0])

    def test_fixed_hidden_independent_of_output_operation(self):
        enc, w, env = Encoder(), weights(), environment()
        inputs, initial = np.zeros((20, 4), np.float32), np.zeros(128)
        a, _ = simulate(w, enc, initial, env, inputs, operation(), "fixed_input")
        b, _ = simulate(w, enc, initial, env, inputs, operation("voltage", 0, 10), "fixed_input")
        for k in ("dense_v_pre", "dense_v_post", "dense_spikes"):
            np.testing.assert_array_equal(a[k][:, :, :126], b[k][:, :, :126])

    def test_output_feedback_rejected(self):
        w = weights()
        w[8, 126] = .6
        with self.assertRaises(ValueError):
            simulate(w, Encoder(), np.zeros(128), environment(), np.zeros((20, 4)), operation(), "fixed_input")

    def test_closed_loop_rejects_future_replay(self):
        with self.assertRaises(ValueError):
            simulate(weights(), Encoder(), np.zeros(128), environment(), np.zeros((20, 4)), operation(), "closed_loop")

    def test_budget_and_no_duplicate_cases(self):
        variants = [{"id": f"n{s}_{k}", "key": k, "network_seed": s, "dose": d, "replicate": r}
            for s in SEEDS for k, d, r in (("s00", 0., 0), ("s05r1", .05, 1), ("s05r2", .05, 2), ("s20r1", .2, 1), ("s20r2", .2, 2))]
        a = [{"id": f"a{i:02d}", "network_seed": s} for i, s in enumerate(s for s in SEEDS for _ in range(4))]
        self.assertEqual(len(make_plan("measurement", a, variants)["cases"]), 2080)
        c = [{"id": f"c{i:02d}", "network_seed": s} for i, s in enumerate(SEEDS)]
        self.assertEqual(len(make_plan("calibration", c, variants)["cases"]), 80)

    def test_calibration_required(self):
        with patch("snn_mechanism_study.experiments.e3c_output_cross.storage.complete", return_value=None):
            with self.assertRaises(AssertionError):
                permit(Path("."), "measurement")

    def test_background_and_operation_losses_are_separate(self):
        from .analysis import paired
        def record(n):
            return {"actions": np.zeros(n, int), "counts": np.zeros((n, 128)), "dense_spikes": np.zeros((n, 20, 128), bool),
                    "terminated": np.asarray([False] * (n - 1) + [True])}
        x = paired(record(5), record(7), record(10), 100, "closed_loop")
        self.assertAlmostEqual(x["background_loss"], .03)
        self.assertAlmostEqual(x["operation_loss"], .02)
        self.assertAlmostEqual(x["total_loss_relative_original"], .05)
        self.assertFalse(x["new_operation_failure"])


if __name__ == "__main__":
    unittest.main()
